"""Independent Hardware-Aware HTTP GPU Worker for AssetLoom (SPEC_V3 D1).

Replaces hardcoded single-GPU scripts with a standalone HTTP service that:
- Probes real host hardware via backend.hardware_advisor.
- Automatically selects safe model, precision, resolution, and memory flags.
- Exposes /health, /recommend, /generate/concept, and /generate/inpaint.
- Strictly follows Zero Mock Data Policy: if torch/diffusers or required GPU
  runtime is unavailable, returns HTTP 503 with the real reason instead of
  fabricating images.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import asdict
import gc
import hashlib
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageFilter

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.image_ops import (  # noqa: E402
    build_mask,
    composite_with_mask,
    cutout_solid_background,
    infill_masked_region,
    render_openpose_skeleton,
)
from backend.hardware_advisor import (  # noqa: E402
    HardwareProfile,
    SUPPORTED_STYLES,
    probe_hardware,
    recommend_models,
)
from backend.prompt_policy import (  # noqa: E402
    ACTION_POSE_DESCRIPTORS,
    POSE_PROMPT_IDENTITY_MARKER,
    POSE_PROMPT_MARGIN_MARKER,
    is_pose_negative_wrapped,
    is_pose_prompt_wrapped,
    pose_action_descriptors,
    validate_model_prompts,
)
from backend.prompt_translator import (  # noqa: E402
    LocalHttpPromptTranslator,
    PromptTranslator,
    translate_model_prompts,
)

DEFAULT_WORKER_PORT = 18770
LOOPBACK_HOSTNAMES = {"127.0.0.1", "localhost", "::1"}

def build_action_pose_prompt(
    action: str,
    prompt: str,
    negative_prompt: str = "",
    *,
    apply_pose_prompt: bool = True,
    apply_pose_negative: bool = True,
) -> Tuple[str, str]:
    """Build action-accurate positive and negative prompts without hardcoding sword lunges onto non-attack poses.

    Idempotent: avoids duplicating the pose action text if already present or
    when `apply_pose_prompt` / `apply_pose_negative` is False.
    """
    valid_prompt, valid_neg = validate_model_prompts(
        prompt=prompt,
        negative_prompt=negative_prompt,
        context="pose",
    )
    pos_desc, neg_desc = pose_action_descriptors(action)
    if not apply_pose_prompt or is_pose_prompt_wrapped(action, valid_prompt):
        pos = valid_prompt
    else:
        pos = (
            f"{pos_desc}, {POSE_PROMPT_MARGIN_MARKER}, "
            f"{valid_prompt}, {POSE_PROMPT_IDENTITY_MARKER}"
        )
    if not apply_pose_negative or is_pose_negative_wrapped(action, valid_neg):
        neg = valid_neg
    else:
        neg = f"{neg_desc}, {valid_neg}".strip(", ")
    return validate_model_prompts(prompt=pos, negative_prompt=neg, context="pose")


def check_ai_runtime() -> Dict[str, Any]:
    """Inspect real availability of torch and diffusers without raising."""
    info: Dict[str, Any] = {
        "torch_installed": False,
        "torch_version": None,
        "diffusers_installed": False,
        "diffusers_version": None,
        "cuda_available": False,
        "mps_available": False,
        "runtime_ready": False,
        "missing": [],
    }
    try:
        import torch  # type: ignore

        info["torch_installed"] = True
        info["torch_version"] = getattr(torch, "__version__", "unknown")
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["mps_available"] = bool(
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        )
    except Exception:
        info["missing"].append("torch")

    try:
        import diffusers  # type: ignore

        info["diffusers_installed"] = True
        info["diffusers_version"] = getattr(diffusers, "__version__", "unknown")
    except Exception:
        info["missing"].append("diffusers")

    info["runtime_ready"] = info["torch_installed"] and info["diffusers_installed"]
    return info


def apply_mask_composite(
    original_png: bytes,
    generated_png: bytes,
    mask_box: Optional[Tuple[int, int, int, int]] = None,
    feather_px: int = 0,
    mask_png: Optional[bytes] = None,
) -> bytes:
    """Composite generated pixels strictly inside mask + feather_px."""
    return composite_with_mask(
        original_png,
        generated_png,
        mask_box=mask_box,
        mask_png=mask_png,
        feather_px=feather_px,
    )


def is_flux_model(model_id: str) -> bool:
    """Return True if model_id refers to a FLUX diffusion family checkpoint."""
    return "flux" in model_id.lower()


def build_concept_kwargs(
    *,
    model_id: str,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    guidance_scale: Optional[float],
    generator: Any,
) -> Dict[str, Any]:
    """Build model-family-safe inference kwargs (handles FLUX schnell vs SDXL/SD1.5)."""
    kwargs: Dict[str, Any] = {
        "prompt": prompt,
        "width": width,
        "height": height,
        "num_inference_steps": steps,
        "generator": generator,
    }
    if is_flux_model(model_id):
        # FLUX.1-schnell is timestep-distilled (guidance_scale=0.0, no negative_prompt)
        default_cfg = 0.0 if "schnell" in model_id.lower() else 3.5
        kwargs["guidance_scale"] = default_cfg if guidance_scale is None else float(guidance_scale)
    else:
        kwargs["guidance_scale"] = 5.5 if guidance_scale is None else float(guidance_scale)
        if negative_prompt:
            kwargs["negative_prompt"] = negative_prompt
    return kwargs


def allow_model_downloads() -> bool:
    """Return True only when ASSETLOOM_ALLOW_MODEL_DOWNLOADS explicitly opts in."""
    raw = os.environ.get("ASSETLOOM_ALLOW_MODEL_DOWNLOADS", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _format_missing_local_weights_error(kind: str, model_id: str, exc: Exception) -> RuntimeError:
    return RuntimeError(
        f"Local-only mode is enabled by default and no {kind} weights were found locally for "
        f"{model_id!r}. No download was attempted. Place the weights in your local cache/path "
        f"or opt in explicitly with ASSETLOOM_ALLOW_MODEL_DOWNLOADS=1. Underlying error: {exc}"
    )


class DiffusersEngine:
    """Lazy pipeline loader driven by prototype.hardware_advisor recommendations."""

    def __init__(
        self,
        hw: HardwareProfile,
        prompt_translator: Optional[PromptTranslator] = None,
        allow_downloads: Optional[bool] = None,
    ) -> None:
        self.hw = hw
        self.prompt_translator: Optional[PromptTranslator] = (
            prompt_translator if prompt_translator is not None else LocalHttpPromptTranslator.from_env()
        )
        self._allow_downloads = allow_downloads
        self._lock = threading.Lock()
        self._loaded_key: Optional[Tuple[str, str, str]] = None
        self._pipeline: Any = None

    def _local_files_only(self) -> bool:
        if self._allow_downloads is not None:
            return not self._allow_downloads
        return not allow_model_downloads()

    def resolve_plan(
        self,
        style: str,
        model_id: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        report = recommend_models(self.hw, style=style)
        chosen = report["recommendations"][0]
        if model_id:
            for rec in report["recommendations"]:
                if rec["model_id"] == model_id:
                    chosen = rec
                    break
            else:
                chosen = dict(chosen)
                chosen["model_id"] = model_id
                chosen["display_name"] = model_id
        return {
            "model_id": chosen["model_id"],
            "precision": chosen["precision"],
            "width": int(width or chosen["resolution"][0]),
            "height": int(height or chosen["resolution"][1]),
            "steps": int(steps or chosen["steps"]),
            "memory_flags": list(chosen["memory_flags"]),
            "backend": self.hw.backend,
            "tier_id": report["tier"]["id"],
        }

    def _apply_memory_flags(self, pipe: Any, flags: List[str], backend: str) -> None:
        is_gpu_cuda = backend in {"cuda", "rocm"}
        if "enable_sequential_cpu_offload" in flags and is_gpu_cuda and hasattr(pipe, "enable_sequential_cpu_offload"):
            pipe.enable_sequential_cpu_offload()
        elif "enable_model_cpu_offload" in flags and is_gpu_cuda and hasattr(pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload()
        else:
            device = "cuda" if is_gpu_cuda else "mps" if backend == "mps" else "cpu"
            pipe.to(device)
        if "enable_vae_tiling" in flags and hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()
        if "enable_vae_slicing" in flags and hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()
        if "enable_attention_slicing" in flags and hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()
        if "lcm_scheduler" in flags and hasattr(pipe, "scheduler"):
            try:
                from diffusers import LCMScheduler  # type: ignore

                pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
            except Exception:
                pass

    def _release_pipeline(self) -> None:
        """Unload cached pipeline and release GPU/MPS memory before loading another."""
        if self._pipeline is None:
            return
        self._pipeline = None
        self._loaded_key = None
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        except Exception:
            pass

    def _load_pipeline(
        self,
        task: str,
        plan: Dict[str, Any],
        controlnet_model: Optional[str] = None,
    ) -> Tuple[Any, float]:
        rt = check_ai_runtime()
        if not rt["runtime_ready"]:
            missing = ", ".join(rt["missing"])
            raise RuntimeError(
                f"AI runtime unavailable on this host (missing: {missing}). "
                "Install torch & diffusers or point ASSETLOOM_GPU_WORKER_URL to a CUDA PC worker."
            )

        import torch  # type: ignore
        from diffusers import (  # type: ignore
            AutoPipelineForImage2Image,
            AutoPipelineForInpainting,
            AutoPipelineForText2Image,
        )

        key = (task, plan["model_id"], plan["precision"], controlnet_model or "")
        if self._pipeline is not None and self._loaded_key == key:
            return self._pipeline, 0.0
        # Free previous pipeline before loading a different task/model to avoid OOM on 8-12GB GPUs
        self._release_pipeline()

        local_only = self._local_files_only()
        dtype = torch.float32
        kwargs: Dict[str, Any] = {"use_safetensors": True, "local_files_only": local_only}
        if plan["precision"] == "nf4_4bit" or "quantize_nf4" in plan["memory_flags"]:
            try:
                from diffusers import BitsAndBytesConfig  # type: ignore
            except Exception as exc:
                raise RuntimeError(
                    "Selected plan requires 4-bit NF4 quantization (bitsandbytes + diffusers BitsAndBytesConfig), "
                    "which is not installed. Install bitsandbytes or select an FP16 SDXL/SD1.5 model."
                ) from exc
            dtype = torch.bfloat16 if plan["backend"] in {"cuda", "rocm"} else torch.float16
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
            )
            kwargs["torch_dtype"] = dtype
        else:
            if plan["precision"] == "fp16" and plan["backend"] in {"cuda", "mps", "rocm"}:
                dtype = torch.float16
            elif plan["precision"] == "bf16" and plan["backend"] in {"cuda", "mps", "rocm"}:
                dtype = torch.bfloat16
            kwargs["torch_dtype"] = dtype
            if dtype == torch.float16:
                kwargs["variant"] = "fp16"

        if controlnet_model and task == "pose":
            from diffusers import ControlNetModel  # type: ignore

            cn_kwargs = {
                "torch_dtype": dtype,
                "use_safetensors": True,
                "local_files_only": local_only,
            }
            try:
                kwargs["controlnet"] = ControlNetModel.from_pretrained(controlnet_model, **cn_kwargs)
            except Exception as exc:
                if local_only:
                    raise _format_missing_local_weights_error("ControlNet", controlnet_model, exc) from exc
                raise

        if task == "inpaint":
            cls = AutoPipelineForInpainting
        elif task == "pose":
            cls = AutoPipelineForImage2Image
        else:
            cls = AutoPipelineForText2Image
        t0 = time.perf_counter()
        local_file = Path(plan["model_id"])
        if local_file.is_file() and hasattr(cls, "from_single_file"):
            single_kwargs = {
                k: v for k, v in kwargs.items() if k in {"torch_dtype", "use_safetensors", "local_files_only"}
            }
            try:
                pipe = cls.from_single_file(str(local_file), **single_kwargs)
            except Exception as exc:
                if local_only:
                    raise _format_missing_local_weights_error(
                        "Diffusers single-file checkpoint", str(local_file), exc
                    ) from exc
                raise
        else:
            try:
                pipe = cls.from_pretrained(plan["model_id"], **kwargs)
            except Exception as exc:
                if "variant" in kwargs:
                    kwargs.pop("variant", None)
                    try:
                        pipe = cls.from_pretrained(plan["model_id"], **kwargs)
                    except Exception as retry_exc:
                        if local_only:
                            raise _format_missing_local_weights_error(
                                "Diffusers model", plan["model_id"], retry_exc
                            ) from retry_exc
                        raise
                elif local_only:
                    raise _format_missing_local_weights_error("Diffusers model", plan["model_id"], exc) from exc
                else:
                    raise
        self._apply_memory_flags(pipe, plan["memory_flags"], plan["backend"])
        load_s = round(time.perf_counter() - t0, 2)
        self._pipeline = pipe
        self._loaded_key = key
        return pipe, load_s

    def generate_concept(
        self,
        *,
        prompt: str,
        negative_prompt: str = "",
        style: str = "cel_shading",
        seed: int = 42,
        model_id: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        skip_translation: bool = False,
    ) -> Dict[str, Any]:
        prompt_raw = prompt
        neg_raw = negative_prompt
        prompt, negative_prompt, translation_meta = translate_model_prompts(
            prompt=prompt,
            negative_prompt=negative_prompt,
            translator=self.prompt_translator,
            skip_prompt_translation=skip_translation,
            skip_negative_translation=skip_translation,
            context="diffusers_concept",
        )
        with self._lock:
            plan = self.resolve_plan(style, model_id=model_id, width=width, height=height, steps=steps)
            pipe, load_s = self._load_pipeline("concept", plan)
            import torch  # type: ignore

            if plan["backend"] in {"cuda", "rocm"} and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            call_kwargs = build_concept_kwargs(
                model_id=plan["model_id"],
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=plan["width"],
                height=plan["height"],
                steps=plan["steps"],
                guidance_scale=guidance_scale,
                generator=gen,
            )
            t0 = time.perf_counter()
            with torch.inference_mode():
                img = pipe(**call_kwargs).images[0].convert("RGBA")
            if plan["backend"] in {"cuda", "rocm"} and torch.cuda.is_available():
                torch.cuda.synchronize()
                peak_mib = round(torch.cuda.max_memory_allocated() / 1048576, 1)
            else:
                peak_mib = None
            gen_s = round(time.perf_counter() - t0, 2)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            png_bytes = buf.getvalue()
            return {
                "provider": f"diffusers_{plan['backend']}",
                "model": plan["model_id"],
                "precision": plan["precision"],
                "device": self.hw.gpu_name or self.hw.cpu_name,
                "width": img.width,
                "height": img.height,
                "steps": plan["steps"],
                "cfg": call_kwargs.get("guidance_scale"),
                "sampler": "diffusers_default",
                "scheduler": type(getattr(pipe, "scheduler", None)).__name__ if hasattr(pipe, "scheduler") else None,
                "negative_prompt": call_kwargs.get("negative_prompt", ""),
                "negative_prompt_raw": neg_raw,
                "prompt_raw": prompt_raw,
                "prompt_effective": prompt,
                "prompt_translation": translation_meta,
                "workflow_version": "diffusers_concept_v1",
                "seed": int(seed),
                "load_s": load_s,
                "generation_s": gen_s,
                "peak_vram_mib": peak_mib,
                "sha256": hashlib.sha256(png_bytes).hexdigest(),
                "image_b64": base64.b64encode(png_bytes).decode("ascii"),
            }

    def generate_inpaint(
        self,
        *,
        original_png: bytes,
        mask_box: Optional[Tuple[int, int, int, int]] = None,
        mask_png: Optional[bytes] = None,
        feather_px: int = 0,
        prompt: str,
        negative_prompt: str = "",
        style: str = "cel_shading",
        seed: int = 42,
        model_id: Optional[str] = None,
        steps: Optional[int] = None,
        skip_translation: bool = False,
    ) -> Dict[str, Any]:
        prompt_raw = prompt
        neg_raw = negative_prompt
        prompt, negative_prompt, translation_meta = translate_model_prompts(
            prompt=prompt,
            negative_prompt=negative_prompt,
            translator=self.prompt_translator,
            skip_prompt_translation=skip_translation,
            skip_negative_translation=skip_translation,
            context="diffusers_inpaint",
        )
        with self._lock:
            seeded_png = infill_masked_region(
                original_png, mask_box=mask_box, mask_png=mask_png, feather_px=feather_px
            )
            orig = Image.open(io.BytesIO(seeded_png)).convert("RGB")
            plan = self.resolve_plan(style, model_id=model_id, width=orig.width, height=orig.height, steps=steps)
            pipe, load_s = self._load_pipeline("inpaint", plan)
            import torch  # type: ignore

            mask, _ = build_mask(orig.size, mask_box=mask_box, mask_png=mask_png, feather_px=feather_px)
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            inpaint_kwargs: Dict[str, Any] = {
                "prompt": prompt,
                "image": orig,
                "mask_image": mask,
                "num_inference_steps": plan["steps"],
                "generator": gen,
            }
            if not is_flux_model(plan["model_id"]) and negative_prompt:
                inpaint_kwargs["negative_prompt"] = negative_prompt
            t0 = time.perf_counter()
            with torch.inference_mode():
                edited = pipe(**inpaint_kwargs).images[0]
            gen_s = round(time.perf_counter() - t0, 2)
            raw_buf = io.BytesIO()
            edited.save(raw_buf, format="PNG")
            final_png = apply_mask_composite(
                original_png,
                raw_buf.getvalue(),
                mask_box=mask_box,
                feather_px=feather_px,
                mask_png=mask_png,
            )
            return {
                "provider": f"diffusers_{plan['backend']}",
                "model": plan["model_id"],
                "precision": plan["precision"],
                "device": self.hw.gpu_name or self.hw.cpu_name,
                "width": orig.width,
                "height": orig.height,
                "steps": plan["steps"],
                "cfg": inpaint_kwargs.get("guidance_scale", 7.5),
                "sampler": "diffusers_default",
                "scheduler": type(getattr(pipe, "scheduler", None)).__name__ if hasattr(pipe, "scheduler") else None,
                "negative_prompt": inpaint_kwargs.get("negative_prompt", ""),
                "negative_prompt_raw": neg_raw,
                "prompt_raw": prompt_raw,
                "prompt_effective": prompt,
                "prompt_translation": translation_meta,
                "workflow_version": "diffusers_inpaint_v1",
                "seed": int(seed),
                "load_s": load_s,
                "generation_s": gen_s,
                "sha256": hashlib.sha256(final_png).hexdigest(),
                "image_b64": base64.b64encode(final_png).decode("ascii"),
            }

    def generate_pose(
        self,
        *,
        master_png: bytes,
        action: str,
        prompt: str,
        negative_prompt: str = "",
        style: str = "cel_shading",
        seed: int = 42,
        strength: float = 0.55,
        model_id: Optional[str] = None,
        steps: Optional[int] = None,
        reference_frame_png: Optional[bytes] = None,
        pose_skeleton_png: Optional[bytes] = None,
        controlnet_model: Optional[str] = None,
        controlnet_scale: float = 0.75,
        ip_adapter_repo: Optional[str] = None,
        ip_adapter_weight: Optional[str] = None,
        ip_adapter_scale: float = 0.6,
        skip_translation: bool = False,
        apply_pose_prompt: bool = True,
        apply_pose_negative: bool = True,
    ) -> Dict[str, Any]:
        prompt_raw = prompt
        neg_raw = negative_prompt
        prompt, negative_prompt, translation_meta = translate_model_prompts(
            prompt=prompt,
            negative_prompt=negative_prompt,
            translator=self.prompt_translator,
            skip_prompt_translation=skip_translation,
            skip_negative_translation=skip_translation,
            context="diffusers_pose",
        )
        pose_pos, pose_neg = build_action_pose_prompt(
            action,
            prompt,
            negative_prompt,
            apply_pose_prompt=apply_pose_prompt,
            apply_pose_negative=apply_pose_negative,
        )
        with self._lock:
            master = Image.open(io.BytesIO(master_png)).convert("RGB")
            init_img = master
            if reference_frame_png is not None:
                # Per SPEC_V3 2.3: master remains source of truth; previous frame is a light 25% motion cue
                ref_im = Image.open(io.BytesIO(reference_frame_png)).convert("RGB")
                if ref_im.size != master.size:
                    ref_im = ref_im.resize(master.size, Image.Resampling.LANCZOS)
                init_img = Image.blend(master, ref_im, alpha=0.25)
            resolved_cn = controlnet_model or os.environ.get("ASSETLOOM_CONTROLNET_MODEL")
            resolved_ipa_repo = ip_adapter_repo or os.environ.get("ASSETLOOM_IP_ADAPTER_REPO")
            resolved_ipa_weight = ip_adapter_weight or os.environ.get("ASSETLOOM_IP_ADAPTER_WEIGHT")
            plan = self.resolve_plan(style, model_id=model_id, width=master.width, height=master.height, steps=steps)
            pipe, load_s = self._load_pipeline("pose", plan, controlnet_model=resolved_cn)
            import torch  # type: ignore

            pose_conditioning = "img2img_only"
            identity_adapter = "img2img_only"
            pose_kwargs: Dict[str, Any] = {
                "prompt": pose_pos,
                "image": init_img,
                "strength": float(strength),
                "num_inference_steps": plan["steps"],
                "generator": torch.Generator(device="cpu").manual_seed(int(seed)),
            }
            if resolved_cn:
                skel_bytes = pose_skeleton_png or render_openpose_skeleton(master.size, action=action)
                skel_img = Image.open(io.BytesIO(skel_bytes)).convert("RGB")
                if skel_img.size != master.size:
                    skel_img = skel_img.resize(master.size, Image.Resampling.NEAREST)
                pose_kwargs["control_image"] = skel_img
                pose_kwargs["controlnet_conditioning_scale"] = float(controlnet_scale)
                pose_conditioning = f"controlnet_openpose:{resolved_cn}@{controlnet_scale}"
            if resolved_ipa_repo and hasattr(pipe, "load_ip_adapter"):
                local_only = self._local_files_only()
                try:
                    pipe.load_ip_adapter(
                        resolved_ipa_repo,
                        subfolder="sdxl_models" if "xl" in plan["model_id"].lower() else "models",
                        weight_name=resolved_ipa_weight or "ip-adapter_sdxl.bin",
                        local_files_only=local_only,
                    )
                except Exception as exc:
                    if local_only:
                        raise _format_missing_local_weights_error("IP-Adapter", resolved_ipa_repo, exc) from exc
                    raise
                if hasattr(pipe, "set_ip_adapter_scale"):
                    pipe.set_ip_adapter_scale(float(ip_adapter_scale))
                pose_kwargs["ip_adapter_image"] = master
                identity_adapter = f"ip_adapter:{resolved_ipa_repo}@{ip_adapter_scale}"
            if not is_flux_model(plan["model_id"]) and pose_neg:
                pose_kwargs["negative_prompt"] = pose_neg
            t0 = time.perf_counter()
            with torch.inference_mode():
                img = pipe(**pose_kwargs).images[0].convert("RGBA")
            gen_s = round(time.perf_counter() - t0, 2)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            png_bytes = buf.getvalue()
            return {
                "provider": f"diffusers_{plan['backend']}",
                "model": plan["model_id"],
                "precision": plan["precision"],
                "device": self.hw.gpu_name or self.hw.cpu_name,
                "action": action,
                "pose_prompt_used": pose_pos,
                "used_reference_frame": reference_frame_png is not None,
                "pose_conditioning": pose_conditioning,
                "identity_adapter": identity_adapter,
                "width": img.width,
                "height": img.height,
                "steps": plan["steps"],
                "cfg": pose_kwargs.get("guidance_scale", 7.5),
                "sampler": "diffusers_default",
                "scheduler": type(getattr(pipe, "scheduler", None)).__name__ if hasattr(pipe, "scheduler") else None,
                "negative_prompt": pose_kwargs.get("negative_prompt", ""),
                "negative_prompt_raw": neg_raw,
                "prompt_raw": prompt_raw,
                "prompt_effective": pose_pos,
                "prompt_translation": translation_meta,
                "workflow_version": "diffusers_pose_v2",
                "seed": int(seed),
                "load_s": load_s,
                "generation_s": gen_s,
                "sha256": hashlib.sha256(png_bytes).hexdigest(),
                "image_b64": base64.b64encode(png_bytes).decode("ascii"),
            }


def _read_nvidia_vram_used_mib() -> Optional[float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip()
        first = out.splitlines()[0].strip()
        return round(float(first), 1)
    except Exception:
        return None


class ComfyUILocalEngine:
    """Local SDXL GPU inference engine backed by a running local ComfyUI HTTP server.

    Uses only already-installed local checkpoints (never downloads models) and
    enforces AssetLoom's strict outside-mask pixel preservation via image_ops.
    """

    def __init__(
        self,
        hw: HardwareProfile,
        comfyui_url: str,
        checkpoint_name: Optional[str] = None,
        prompt_translator: Optional[PromptTranslator] = None,
    ) -> None:
        self.hw = hw
        self.comfyui_url = comfyui_url.rstrip("/")
        self.checkpoint_name = checkpoint_name
        self.prompt_translator: Optional[PromptTranslator] = (
            prompt_translator if prompt_translator is not None else LocalHttpPromptTranslator.from_env()
        )
        self._lock = threading.Lock()
        self._loaded_checkpoint: Optional[str] = None

    def _http_json(
        self,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout: float = 120.0,
    ) -> Dict[str, Any]:
        url = f"{self.comfyui_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
        try:
            with urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Local ComfyUI HTTP {exc.code} at {url}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"Cannot reach local ComfyUI at {url}: {exc.reason}") from exc

    def list_installed_checkpoints(self) -> List[str]:
        info = self._http_json("/object_info/CheckpointLoaderSimple", timeout=10.0)
        raw = info.get("CheckpointLoaderSimple", {}).get("input", {}).get("required", {}).get("ckpt_name", [[]])
        if isinstance(raw, list) and raw and isinstance(raw[0], list):
            return [str(x) for x in raw[0]]
        return []

    def list_installed_controlnets(self) -> List[str]:
        try:
            info = self._http_json("/object_info/ControlNetLoader", timeout=5.0)
        except RuntimeError:
            return []
        raw = info.get("ControlNetLoader", {}).get("input", {}).get("required", {}).get("control_net_name", [[]])
        if isinstance(raw, list) and raw and isinstance(raw[0], list):
            return [str(x) for x in raw[0]]
        return []

    def has_ipadapter_nodes(self) -> bool:
        try:
            info = self._http_json("/object_info/IPAdapterUnifiedLoader", timeout=5.0)
        except RuntimeError:
            return False
        return "IPAdapterUnifiedLoader" in info

    def resolve_controlnet(self, requested_controlnet: Optional[str] = None) -> Optional[str]:
        installed = self.list_installed_controlnets()
        if not installed:
            if requested_controlnet:
                raise RuntimeError(
                    f"Requested ControlNet {requested_controlnet!r}, but no ControlNet checkpoints are installed in local ComfyUI"
                )
            return None
        if requested_controlnet:
            if requested_controlnet in installed:
                return requested_controlnet
            for cn in installed:
                if requested_controlnet.lower() in cn.lower():
                    return cn
            raise RuntimeError(
                f"Requested ControlNet {requested_controlnet!r} not found in installed ControlNets: {installed}"
            )
        for cn in installed:
            low = cn.lower()
            if "openpose" in low or "pose" in low:
                return cn
        return None

    def check_runtime(self) -> Dict[str, Any]:
        try:
            stats = self._http_json("/system_stats", timeout=5.0)
            ckpts = self.list_installed_checkpoints()
            controlnets = self.list_installed_controlnets()
            ipa_ready = self.has_ipadapter_nodes()
            sys_info = stats.get("system", {})
            devices = stats.get("devices", [])
            has_cuda = any(str(d.get("type", "")).lower() == "cuda" for d in devices)
            return {
                "backend_engine": "comfyui_local",
                "comfyui_url": self.comfyui_url,
                "comfyui_version": sys_info.get("comfyui_version"),
                "torch_installed": bool(sys_info.get("pytorch_version")),
                "torch_version": sys_info.get("pytorch_version"),
                "diffusers_installed": False,
                "diffusers_version": None,
                "cuda_available": has_cuda,
                "mps_available": False,
                "installed_checkpoints": ckpts,
                "installed_controlnets": controlnets,
                "ipadapter_available": ipa_ready,
                "runtime_ready": bool(ckpts),
                "missing": [] if ckpts else ["local_sdxl_checkpoint"],
            }
        except RuntimeError as exc:
            return {
                "backend_engine": "comfyui_local",
                "comfyui_url": self.comfyui_url,
                "torch_installed": False,
                "diffusers_installed": False,
                "cuda_available": False,
                "mps_available": False,
                "installed_checkpoints": [],
                "runtime_ready": False,
                "missing": [str(exc)],
            }

    def resolve_checkpoint(self, requested_model: Optional[str] = None) -> str:
        installed = self.list_installed_checkpoints()
        if not installed:
            raise RuntimeError(
                f"No installed checkpoints found in local ComfyUI at {self.comfyui_url}"
            )
        if requested_model and requested_model in installed:
            return requested_model
        if self.checkpoint_name and self.checkpoint_name in installed:
            return self.checkpoint_name
        # Prefer installed SDXL base checkpoint
        for ckpt in installed:
            if "sd_xl" in ckpt.lower() or "sdxl" in ckpt.lower():
                return ckpt
        return installed[0]

    def resolve_plan(
        self,
        style: str,
        model_id: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        report = recommend_models(self.hw, style=style)
        chosen = report["recommendations"][0]
        resolved_ckpt = model_id or self.checkpoint_name or "sd_xl_base_1.0.safetensors"
        try:
            resolved_ckpt = self.resolve_checkpoint(model_id)
        except RuntimeError:
            pass
        return {
            "model_id": resolved_ckpt,
            "precision": chosen["precision"],
            "width": int(width or chosen["resolution"][0]),
            "height": int(height or chosen["resolution"][1]),
            "steps": int(steps or chosen["steps"]),
            "memory_flags": ["comfyui_local_vram_manager"],
            "backend": self.hw.backend,
            "tier_id": report["tier"]["id"],
        }

    def _upload_image(self, png_bytes: bytes, filename: str) -> str:
        boundary = "----AssetLoomWorkerBoundary8F3A9C"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
            f"Content-Type: image/png\r\n\r\n"
        ).encode("utf-8") + png_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
        req = Request(
            f"{self.comfyui_url}/upload/image",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        try:
            with urlopen(req, timeout=30.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data["name"])
        except Exception as exc:
            raise RuntimeError(f"Failed to upload image to local ComfyUI: {exc}") from exc

    def _fetch_output_image(self, filename: str, subfolder: str, img_type: str) -> bytes:
        qs = urlencode({"filename": filename, "subfolder": subfolder, "type": img_type})
        with urlopen(f"{self.comfyui_url}/view?{qs}", timeout=30.0) as resp:
            return resp.read()

    def _execute_workflow(self, workflow: Dict[str, Any], timeout: float = 300.0) -> Tuple[bytes, float, Optional[float]]:
        t0 = time.perf_counter()
        queued = self._http_json("/prompt", {"prompt": workflow}, timeout=30.0)
        prompt_id = queued.get("prompt_id")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI rejected workflow: {queued}")
        peak_vram = _read_nvidia_vram_used_mib()
        deadline = time.time() + timeout
        while time.time() < deadline:
            cur_vram = _read_nvidia_vram_used_mib()
            if cur_vram is not None and (peak_vram is None or cur_vram > peak_vram):
                peak_vram = cur_vram
            hist = self._http_json(f"/history/{prompt_id}", timeout=15.0)
            if prompt_id in hist:
                entry = hist[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI workflow error: {status}")
                for node_out in entry.get("outputs", {}).values():
                    imgs = node_out.get("images")
                    if imgs:
                        info = imgs[0]
                        raw = self._fetch_output_image(
                            str(info["filename"]),
                            str(info.get("subfolder", "")),
                            str(info.get("type", "output")),
                        )
                        return raw, round(time.perf_counter() - t0, 2), peak_vram
            time.sleep(0.25)
        raise RuntimeError(f"Timed out waiting for ComfyUI prompt {prompt_id}")

    def generate_concept(
        self,
        *,
        prompt: str,
        negative_prompt: str = "",
        style: str = "cel_shading",
        seed: int = 42,
        model_id: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        skip_translation: bool = False,
    ) -> Dict[str, Any]:
        prompt_raw = prompt
        neg_raw = negative_prompt
        prompt, negative_prompt, translation_meta = translate_model_prompts(
            prompt=prompt,
            negative_prompt=negative_prompt,
            translator=self.prompt_translator,
            skip_prompt_translation=skip_translation,
            skip_negative_translation=skip_translation,
            context="comfyui_concept",
        )
        with self._lock:
            ckpt = self.resolve_checkpoint(model_id)
            plan = self.resolve_plan(style, model_id=ckpt, width=width, height=height, steps=steps)
            cfg = 5.5 if guidance_scale is None else float(guidance_scale)
            workflow = {
                "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
                "2": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 1]}},
                "3": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt, "clip": ["1", 1]}},
                "4": {
                    "class_type": "EmptyLatentImage",
                    "inputs": {"width": plan["width"], "height": plan["height"], "batch_size": 1},
                },
                "5": {
                    "class_type": "KSampler",
                    "inputs": {
                        "seed": int(seed),
                        "steps": plan["steps"],
                        "cfg": cfg,
                        "sampler_name": "euler",
                        "scheduler": "normal",
                        "denoise": 1.0,
                        "model": ["1", 0],
                        "positive": ["2", 0],
                        "negative": ["3", 0],
                        "latent_image": ["4", 0],
                    },
                },
                "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
                "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": "assetloom_concept"}},
            }
            is_cold = self._loaded_checkpoint != ckpt
            raw_png, elapsed_s, peak_mib = self._execute_workflow(workflow)
            self._loaded_checkpoint = ckpt
            im = Image.open(io.BytesIO(raw_png)).convert("RGBA")
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            png_bytes = buf.getvalue()
            return {
                "provider": f"comfyui_{plan['backend']}",
                "model": ckpt,
                "precision": plan["precision"],
                "device": self.hw.gpu_name or self.hw.cpu_name,
                "width": im.width,
                "height": im.height,
                "steps": plan["steps"],
                "cfg": cfg,
                "sampler": "euler",
                "scheduler": "normal",
                "negative_prompt": negative_prompt,
                "negative_prompt_raw": neg_raw,
                "prompt_raw": prompt_raw,
                "prompt_effective": prompt,
                "prompt_translation": translation_meta,
                "workflow_version": "comfyui_concept_v1",
                "seed": int(seed),
                "load_s": elapsed_s if is_cold else 0.0,
                "generation_s": elapsed_s,
                "peak_vram_mib": peak_mib,
                "sha256": hashlib.sha256(png_bytes).hexdigest(),
                "image_b64": base64.b64encode(png_bytes).decode("ascii"),
            }

    def generate_inpaint(
        self,
        *,
        original_png: bytes,
        mask_box: Optional[Tuple[int, int, int, int]] = None,
        mask_png: Optional[bytes] = None,
        feather_px: int = 0,
        prompt: str,
        negative_prompt: str = "",
        style: str = "cel_shading",
        seed: int = 42,
        model_id: Optional[str] = None,
        steps: Optional[int] = None,
        skip_translation: bool = False,
    ) -> Dict[str, Any]:
        prompt_raw = prompt
        neg_raw = negative_prompt
        prompt, negative_prompt, translation_meta = translate_model_prompts(
            prompt=prompt,
            negative_prompt=negative_prompt,
            translator=self.prompt_translator,
            skip_prompt_translation=skip_translation,
            skip_negative_translation=skip_translation,
            context="comfyui_inpaint",
        )
        with self._lock:
            ckpt = self.resolve_checkpoint(model_id)
            seeded_png = infill_masked_region(
                original_png, mask_box=mask_box, mask_png=mask_png, feather_px=feather_px
            )
            orig = Image.open(io.BytesIO(seeded_png)).convert("RGB")
            orig_buf = io.BytesIO()
            orig.save(orig_buf, format="PNG")
            soft_mask, _ = build_mask(
                orig.size, mask_box=mask_box, mask_png=mask_png, feather_px=feather_px
            )
            mask_rgb_buf = io.BytesIO()
            soft_mask.convert("RGB").save(mask_rgb_buf, format="PNG")
            plan = self.resolve_plan(style, model_id=ckpt, width=orig.width, height=orig.height, steps=steps)
            uploaded = self._upload_image(orig_buf.getvalue(), f"inpaint_{seed}.png")
            uploaded_mask = self._upload_image(mask_rgb_buf.getvalue(), f"inpaint_mask_{seed}.png")
            workflow = {
                "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
                "2": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 1]}},
                "3": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt, "clip": ["1", 1]}},
                "4": {"class_type": "LoadImage", "inputs": {"image": uploaded}},
                "5": {"class_type": "LoadImage", "inputs": {"image": uploaded_mask}},
                "6": {"class_type": "ImageToMask", "inputs": {"image": ["5", 0], "channel": "red"}},
                "7": {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["1", 2]}},
                "8": {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["7", 0], "mask": ["6", 0]}},
                "9": {
                    "class_type": "KSampler",
                    "inputs": {
                        "seed": int(seed),
                        "steps": plan["steps"],
                        "cfg": 5.5,
                        "sampler_name": "euler",
                        "scheduler": "normal",
                        "denoise": 0.88,
                        "model": ["1", 0],
                        "positive": ["2", 0],
                        "negative": ["3", 0],
                        "latent_image": ["8", 0],
                    },
                },
                "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["1", 2]}},
                "11": {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": "assetloom_inpaint"}},
            }
            is_cold = self._loaded_checkpoint != ckpt
            gen_raw, elapsed_s, peak_mib = self._execute_workflow(workflow)
            self._loaded_checkpoint = ckpt
            final_png = apply_mask_composite(
                original_png,
                gen_raw,
                mask_box=mask_box,
                feather_px=feather_px,
                mask_png=mask_png,
            )
            return {
                "provider": f"comfyui_{plan['backend']}",
                "model": ckpt,
                "precision": plan["precision"],
                "device": self.hw.gpu_name or self.hw.cpu_name,
                "inpaint_mode": "latent_noise_mask_infill",
                "width": orig.width,
                "height": orig.height,
                "steps": plan["steps"],
                "cfg": 5.5,
                "sampler": "euler",
                "scheduler": "normal",
                "negative_prompt": negative_prompt,
                "negative_prompt_raw": neg_raw,
                "prompt_raw": prompt_raw,
                "prompt_effective": prompt,
                "prompt_translation": translation_meta,
                "workflow_version": "comfyui_inpaint_latent_mask_v2",
                "seed": int(seed),
                "load_s": elapsed_s if is_cold else 0.0,
                "generation_s": elapsed_s,
                "peak_vram_mib": peak_mib,
                "sha256": hashlib.sha256(final_png).hexdigest(),
                "image_b64": base64.b64encode(final_png).decode("ascii"),
            }

    def _build_pose_prior_init(
        self,
        master_png: bytes,
        action: str,
        reference_frame_png: Optional[bytes] = None,
    ) -> Image.Image:
        """Build a clean, centered, action-tilted init image to break static standing latents."""
        master_rgb = Image.open(io.BytesIO(master_png)).convert("RGB")
        w, h = master_rgb.size
        if reference_frame_png is not None:
            ref_im = Image.open(io.BytesIO(reference_frame_png)).convert("RGB")
            if ref_im.size != (w, h):
                ref_im = ref_im.resize((w, h), Image.Resampling.LANCZOS)
            return Image.blend(master_rgb, ref_im, alpha=0.25)

        try:
            cut_bytes = cutout_solid_background(master_png, tolerance=42.0, despill_green=False)
            cut_im = Image.open(io.BytesIO(cut_bytes)).convert("RGBA")
            bbox = cut_im.getbbox()
        except Exception:
            bbox = None

        if not bbox:
            return master_rgb

        # Estimate border background color from master image
        border_samples = [
            master_rgb.getpixel((0, 0)),
            master_rgb.getpixel((w - 1, 0)),
            master_rgb.getpixel((0, h - 1)),
            master_rgb.getpixel((w - 1, h - 1)),
        ]
        bg_rgb = tuple(int(round(sum(p[c] for p in border_samples) / 4.0)) for c in range(3))

        fg = cut_im.crop(bbox)
        act = action.lower().strip()
        if act == "idle":
            angle, shift_x_frac, shift_y_frac = -2.0, 0.01, 0.0
        elif act == "death":
            angle, shift_x_frac, shift_y_frac = 22.0, -0.05, 0.05
        elif act in {"hit", "hurt", "stagger"}:
            angle, shift_x_frac, shift_y_frac = 13.0, -0.04, 0.02
        elif act in {"jump", "victory", "cast", "skill"}:
            angle, shift_x_frac, shift_y_frac = -7.0, 0.02, -0.03
        else:
            # attack / slash / custom dynamic motion: forward lunge tilt
            angle, shift_x_frac, shift_y_frac = -14.0, 0.04, 0.01

        tilted = fg.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
        tb = tilted.getbbox()
        if tb:
            tilted = tilted.crop(tb)

        # Preserve character scale while keeping safe margin away from canvas edges
        max_w = max(16, int(w * 0.84))
        max_h = max(16, int(h * 0.84))
        scale = min(max_w / max(1, tilted.width), max_h / max(1, tilted.height), 1.0)
        new_w = max(1, int(round(tilted.width * scale)))
        new_h = max(1, int(round(tilted.height * scale)))
        if (new_w, new_h) != tilted.size:
            tilted = tilted.resize((new_w, new_h), Image.Resampling.LANCZOS)

        canvas = Image.new("RGBA", (w, h), (*bg_rgb, 255))
        margin_x = max(2, int(w * 0.06))
        margin_y = max(2, int(h * 0.06))
        paste_x = int(round((w - new_w) / 2.0 + w * shift_x_frac))
        paste_y = int(round((h - new_h) / 2.0 + h * shift_y_frac))
        paste_x = max(margin_x, min(w - new_w - margin_x, paste_x))
        paste_y = max(margin_y, min(h - new_h - margin_y, paste_y))
        canvas.alpha_composite(tilted, (paste_x, paste_y))
        return canvas.convert("RGB")

    def generate_pose(
        self,
        *,
        master_png: bytes,
        action: str,
        prompt: str,
        negative_prompt: str = "",
        style: str = "cel_shading",
        seed: int = 42,
        strength: float = 0.76,
        model_id: Optional[str] = None,
        steps: Optional[int] = None,
        reference_frame_png: Optional[bytes] = None,
        pose_skeleton_png: Optional[bytes] = None,
        controlnet_model: Optional[str] = None,
        controlnet_scale: float = 0.75,
        ip_adapter_repo: Optional[str] = None,
        ip_adapter_weight: Optional[str] = None,
        ip_adapter_scale: float = 0.6,
        skip_translation: bool = False,
        apply_pose_prompt: bool = True,
        apply_pose_negative: bool = True,
    ) -> Dict[str, Any]:
        prompt_raw = prompt
        neg_raw = negative_prompt
        prompt, negative_prompt, translation_meta = translate_model_prompts(
            prompt=prompt,
            negative_prompt=negative_prompt,
            translator=self.prompt_translator,
            skip_prompt_translation=skip_translation,
            skip_negative_translation=skip_translation,
            context="comfyui_pose",
        )
        pose_prompt, pose_negative = build_action_pose_prompt(
            action,
            prompt,
            negative_prompt,
            apply_pose_prompt=apply_pose_prompt,
            apply_pose_negative=apply_pose_negative,
        )
        with self._lock:
            ckpt = self.resolve_checkpoint(model_id)
            requested_cn = controlnet_model or os.environ.get("ASSETLOOM_CONTROLNET_MODEL")
            resolved_cn = self.resolve_controlnet(requested_cn)
            ipa_requested = bool(ip_adapter_repo or ip_adapter_weight or os.environ.get("ASSETLOOM_IP_ADAPTER_WEIGHT"))
            ipa_available = self.has_ipadapter_nodes()
            if ipa_requested and not ipa_available:
                raise RuntimeError(
                    "IP-Adapter was requested, but IPAdapterUnifiedLoader nodes are not installed in local ComfyUI"
                )

            init_img = self._build_pose_prior_init(
                master_png, action=action, reference_frame_png=reference_frame_png
            )
            init_buf = io.BytesIO()
            init_img.save(init_buf, format="PNG")
            uploaded = self._upload_image(init_buf.getvalue(), f"pose_master_{seed}.png")
            plan = self.resolve_plan(style, model_id=ckpt, width=init_img.width, height=init_img.height, steps=steps)
            workflow: Dict[str, Any] = {
                "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
                "2": {"class_type": "CLIPTextEncode", "inputs": {"text": pose_prompt, "clip": ["1", 1]}},
                "3": {"class_type": "CLIPTextEncode", "inputs": {"text": pose_negative, "clip": ["1", 1]}},
                "4": {"class_type": "LoadImage", "inputs": {"image": uploaded}},
                "5": {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["1", 2]}},
            }
            model_ref: List[Any] = ["1", 0]
            pos_ref: List[Any] = ["2", 0]
            neg_ref: List[Any] = ["3", 0]
            pose_conditioning = "pose_prior_img2img"
            identity_adapter = "comfyui_img2img_local_sdxl"

            if resolved_cn:
                skel_bytes = pose_skeleton_png or render_openpose_skeleton(init_img.size, action=action)
                uploaded_skel = self._upload_image(skel_bytes, f"pose_skel_{action}_{seed}.png")
                workflow["20"] = {"class_type": "ControlNetLoader", "inputs": {"control_net_name": resolved_cn}}
                workflow["21"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_skel}}
                workflow["22"] = {
                    "class_type": "ControlNetApplyAdvanced",
                    "inputs": {
                        "positive": pos_ref,
                        "negative": neg_ref,
                        "control_net": ["20", 0],
                        "image": ["21", 0],
                        "strength": float(controlnet_scale),
                        "start_percent": 0.0,
                        "end_percent": 0.85,
                        "vae": ["1", 2],
                    },
                }
                pos_ref = ["22", 0]
                neg_ref = ["22", 1]
                pose_conditioning = f"controlnet_openpose:{resolved_cn}@{controlnet_scale}"

            if ipa_available and float(ip_adapter_scale) > 0.0:
                master_rgb_buf = io.BytesIO()
                Image.open(io.BytesIO(master_png)).convert("RGB").save(master_rgb_buf, format="PNG")
                uploaded_raw_master = self._upload_image(master_rgb_buf.getvalue(), f"pose_identity_{seed}.png")
                preset = ip_adapter_weight or os.environ.get("ASSETLOOM_IP_ADAPTER_WEIGHT") or "PLUS (high strength)"
                workflow["30"] = {
                    "class_type": "IPAdapterUnifiedLoader",
                    "inputs": {"model": model_ref, "preset": preset},
                }
                workflow["31"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_raw_master}}
                workflow["32"] = {
                    "class_type": "IPAdapter",
                    "inputs": {
                        "model": ["30", 0],
                        "ipadapter": ["30", 1],
                        "image": ["31", 0],
                        "weight": float(ip_adapter_scale),
                        "start_at": 0.0,
                        "end_at": 1.0,
                        "weight_type": "standard",
                    },
                }
                model_ref = ["32", 0]
                identity_adapter = f"ip_adapter:{preset}@{ip_adapter_scale}"

            workflow["6"] = {
                "class_type": "KSampler",
                "inputs": {
                    "seed": int(seed),
                    "steps": plan["steps"],
                    "cfg": 6.5,
                    "sampler_name": "euler",
                    "scheduler": "normal",
                    "denoise": float(strength),
                    "model": model_ref,
                    "positive": pos_ref,
                    "negative": neg_ref,
                    "latent_image": ["5", 0],
                },
            }
            workflow["7"] = {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}}
            workflow["8"] = {
                "class_type": "SaveImage",
                "inputs": {"images": ["7", 0], "filename_prefix": "assetloom_pose"},
            }
            is_cold = self._loaded_checkpoint != ckpt
            raw_png, elapsed_s, peak_mib = self._execute_workflow(workflow)
            self._loaded_checkpoint = ckpt
            im = Image.open(io.BytesIO(raw_png)).convert("RGBA")
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            png_bytes = buf.getvalue()
            return {
                "provider": f"comfyui_{plan['backend']}",
                "model": ckpt,
                "precision": plan["precision"],
                "device": self.hw.gpu_name or self.hw.cpu_name,
                "action": action,
                "pose_prompt_used": pose_prompt,
                "used_reference_frame": reference_frame_png is not None,
                "pose_conditioning": pose_conditioning,
                "identity_adapter": identity_adapter,
                "width": im.width,
                "height": im.height,
                "steps": plan["steps"],
                "cfg": 6.5,
                "sampler": "euler",
                "scheduler": "normal",
                "negative_prompt": pose_negative,
                "negative_prompt_raw": neg_raw,
                "prompt_raw": prompt_raw,
                "prompt_effective": pose_prompt,
                "prompt_translation": translation_meta,
                "workflow_version": "comfyui_pose_v2",
                "seed": int(seed),
                "load_s": elapsed_s if is_cold else 0.0,
                "generation_s": elapsed_s,
                "peak_vram_mib": peak_mib,
                "sha256": hashlib.sha256(png_bytes).hexdigest(),
                "image_b64": base64.b64encode(png_bytes).decode("ascii"),
            }


class GPUWorkerHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = sys.platform != "win32"

    def __init__(
        self,
        server_address: Tuple[str, int],
        hw: Optional[HardwareProfile] = None,
        comfyui_url: Optional[str] = None,
        local_checkpoint: Optional[str] = None,
        auth_token: Optional[str] = None,
    ) -> None:
        self.hw = hw or probe_hardware()
        raw_tok = auth_token if auth_token is not None else os.environ.get("ASSETLOOM_WORKER_TOKEN")
        self.auth_token: Optional[str] = raw_tok.strip() if raw_tok and raw_tok.strip() else None
        resolved_comfy = comfyui_url or os.environ.get("ASSETLOOM_COMFYUI_URL")
        resolved_ckpt = local_checkpoint or os.environ.get("ASSETLOOM_LOCAL_CHECKPOINT")
        if resolved_comfy:
            self.engine: Any = ComfyUILocalEngine(
                self.hw,
                comfyui_url=resolved_comfy,
                checkpoint_name=resolved_ckpt,
            )
        else:
            self.engine = DiffusersEngine(self.hw)
        super().__init__(server_address, GPUWorkerHandler)


class GPUWorkerHandler(BaseHTTPRequestHandler):
    server: GPUWorkerHTTPServer

    def log_message(self, format: str, *args: object) -> None:
        return

    def _check_auth(self) -> bool:
        expected = self.server.auth_token
        if not expected:
            return True
        header = self.headers.get("Authorization", "")
        if header.startswith("Bearer "):
            provided = header[len("Bearer ") :].strip()
            if hmac.compare_digest(provided, expected):
                return True
        self._send_json(
            HTTPStatus.UNAUTHORIZED,
            {"error": "Unauthorized: valid Bearer token required"},
        )
        return False

    def _send_json(self, status: HTTPStatus, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 32 * 1024 * 1024:
            raise ValueError("Invalid Content-Length")
        data = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_GET(self) -> None:
        if not self._check_auth():
            return
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            rt = (
                self.server.engine.check_runtime()
                if hasattr(self.server.engine, "check_runtime")
                else check_ai_runtime()
            )
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "hardware": asdict(self.server.hw),
                    "runtime": rt,
                    "default_plan": self.server.engine.resolve_plan("cel_shading"),
                },
            )
            return

        if parsed.path == "/recommend":
            qs = parse_qs(parsed.query)
            style = qs.get("style", ["cel_shading"])[0]
            if style not in SUPPORTED_STYLES:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Unsupported style: {style}"})
                return
            self._send_json(HTTPStatus.OK, recommend_models(self.server.hw, style=style))
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:
        if not self._check_auth():
            return
        parsed = urlparse(self.path)
        try:
            body = self._read_json()
            if parsed.path == "/generate/concept":
                prompt = str(body.get("prompt", "")).strip()
                if not prompt:
                    raise ValueError("prompt is required")
                res = self.server.engine.generate_concept(
                    prompt=prompt,
                    negative_prompt=str(body.get("negative_prompt", "")),
                    style=str(body.get("style", "cel_shading")),
                    seed=int(body.get("seed", 42)),
                    model_id=body.get("model_id"),
                    width=body.get("width"),
                    height=body.get("height"),
                    steps=body.get("steps"),
                    guidance_scale=float(body["guidance_scale"]) if body.get("guidance_scale") is not None else None,
                    skip_translation=bool(body.get("skip_translation", False)),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if parsed.path == "/generate/inpaint":
                prompt = str(body.get("prompt", "")).strip()
                if not prompt:
                    raise ValueError("prompt is required")
                raw_b64 = body.get("image_b64")
                if not isinstance(raw_b64, str) or not raw_b64:
                    raise ValueError("image_b64 is required")
                mask_raw = body.get("mask_box")
                mask_b64 = body.get("mask_b64")
                box: Optional[Tuple[int, int, int, int]] = None
                mask_png: Optional[bytes] = None
                if isinstance(mask_b64, str) and mask_b64:
                    mask_png = base64.b64decode(mask_b64)
                elif isinstance(mask_raw, list) and len(mask_raw) == 4:
                    box = (int(mask_raw[0]), int(mask_raw[1]), int(mask_raw[2]), int(mask_raw[3]))
                else:
                    raise ValueError("Either mask_box [x0,y0,x1,y1] or mask_b64 is required")
                res = self.server.engine.generate_inpaint(
                    original_png=base64.b64decode(raw_b64),
                    mask_box=box,
                    mask_png=mask_png,
                    feather_px=int(body.get("feather_px", 0)),
                    prompt=prompt,
                    negative_prompt=str(body.get("negative_prompt", "")),
                    style=str(body.get("style", "cel_shading")),
                    seed=int(body.get("seed", 42)),
                    model_id=body.get("model_id"),
                    steps=body.get("steps"),
                    skip_translation=bool(body.get("skip_translation", False)),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if parsed.path == "/generate/pose":
                prompt = str(body.get("prompt", "")).strip()
                action = str(body.get("action", "")).strip()
                master_b64 = body.get("master_image_b64")
                if not prompt or not action or not isinstance(master_b64, str) or not master_b64:
                    raise ValueError("prompt, action, and master_image_b64 are required")
                ref_b64 = body.get("reference_frame_b64")
                ref_png = base64.b64decode(ref_b64) if isinstance(ref_b64, str) and ref_b64 else None
                skel_b64 = body.get("pose_skeleton_b64")
                skel_png = base64.b64decode(skel_b64) if isinstance(skel_b64, str) and skel_b64 else None
                res = self.server.engine.generate_pose(
                    master_png=base64.b64decode(master_b64),
                    action=action,
                    prompt=prompt,
                    negative_prompt=str(body.get("negative_prompt", "")),
                    style=str(body.get("style", "cel_shading")),
                    seed=int(body.get("seed", 42)),
                    strength=float(body.get("strength", 0.55)),
                    model_id=body.get("model_id"),
                    steps=body.get("steps"),
                    reference_frame_png=ref_png,
                    pose_skeleton_png=skel_png,
                    controlnet_model=body.get("controlnet_model"),
                    controlnet_scale=float(body.get("controlnet_scale", 0.75)),
                    ip_adapter_repo=body.get("ip_adapter_repo"),
                    ip_adapter_weight=body.get("ip_adapter_weight"),
                    ip_adapter_scale=float(body.get("ip_adapter_scale", 0.6)),
                    skip_translation=bool(body.get("skip_translation", False)),
                    apply_pose_prompt=bool(body.get("apply_pose_prompt", True)),
                    apply_pose_negative=bool(body.get("apply_pose_negative", True)),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except RuntimeError as exc:
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="AssetLoom Hardware-Aware GPU Worker HTTP Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_WORKER_PORT)
    parser.add_argument(
        "--comfyui-url",
        default=os.environ.get("ASSETLOOM_COMFYUI_URL"),
        help="Optional local ComfyUI HTTP URL (e.g. http://127.0.0.1:8188) to run installed local SDXL checkpoints.",
    )
    parser.add_argument(
        "--local-checkpoint",
        default=os.environ.get("ASSETLOOM_LOCAL_CHECKPOINT"),
        help="Optional installed local checkpoint filename (e.g. sd_xl_base_1.0.safetensors).",
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Explicitly allow binding a non-loopback address (for trusted LAN GPU workers).",
    )
    parser.add_argument(
        "--auth-token",
        default=os.environ.get("ASSETLOOM_WORKER_TOKEN"),
        help="Optional shared Bearer token required on all HTTP requests (recommended with --allow-remote).",
    )
    args = parser.parse_args(argv)
    if args.host not in LOOPBACK_HOSTNAMES and not args.allow_remote:
        raise SystemExit(
            f"Refusing to bind non-loopback host {args.host!r} without --allow-remote"
        )
    server = GPUWorkerHTTPServer(
        (args.host, args.port),
        comfyui_url=args.comfyui_url,
        local_checkpoint=args.local_checkpoint,
        auth_token=args.auth_token,
    )
    print(
        f"AssetLoom GPU Worker listening on http://{args.host}:{args.port} "
        f"({server.hw.gpu_name or server.hw.cpu_name} [{server.hw.backend.upper()}])",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Independent Hardware-Aware HTTP GPU Worker for AssetLoom (SPEC_V3 D1).

Replaces hardcoded single-GPU scripts with a standalone HTTP service that:
- Probes real host hardware via prototype.hardware_advisor.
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
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageDraw, ImageFilter

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.image_ops import (  # noqa: E402
    build_mask,
    composite_with_mask,
    infill_masked_region,
)
from prototype.hardware_advisor import (  # noqa: E402
    HardwareProfile,
    SUPPORTED_STYLES,
    probe_hardware,
    recommend_models,
)

DEFAULT_WORKER_PORT = 18770
LOOPBACK_HOSTNAMES = {"127.0.0.1", "localhost", "::1"}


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


class DiffusersEngine:
    """Lazy pipeline loader driven by prototype.hardware_advisor recommendations."""

    def __init__(self, hw: HardwareProfile) -> None:
        self.hw = hw
        self._lock = threading.Lock()
        self._loaded_key: Optional[Tuple[str, str, str]] = None
        self._pipeline: Any = None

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

    def _load_pipeline(self, task: str, plan: Dict[str, Any]) -> Tuple[Any, float]:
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

        key = (task, plan["model_id"], plan["precision"])
        if self._pipeline is not None and self._loaded_key == key:
            return self._pipeline, 0.0
        # Free previous pipeline before loading a different task/model to avoid OOM on 8-12GB GPUs
        self._release_pipeline()

        dtype = torch.float32
        kwargs: Dict[str, Any] = {"use_safetensors": True}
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

        if task == "inpaint":
            cls = AutoPipelineForInpainting
        elif task == "pose":
            cls = AutoPipelineForImage2Image
        else:
            cls = AutoPipelineForText2Image
        t0 = time.perf_counter()
        try:
            pipe = cls.from_pretrained(plan["model_id"], **kwargs)
        except Exception:
            if "variant" in kwargs:
                kwargs.pop("variant", None)
                pipe = cls.from_pretrained(plan["model_id"], **kwargs)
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
    ) -> Dict[str, Any]:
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
    ) -> Dict[str, Any]:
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
        ip_adapter_repo: Optional[str] = None,
        ip_adapter_weight: Optional[str] = None,
        ip_adapter_scale: float = 0.6,
    ) -> Dict[str, Any]:
        with self._lock:
            master = Image.open(io.BytesIO(master_png)).convert("RGB")
            init_img = master
            if reference_frame_png is not None:
                # Per SPEC_V3 2.3: master remains source of truth; previous frame is a light 25% motion cue
                ref_im = Image.open(io.BytesIO(reference_frame_png)).convert("RGB")
                if ref_im.size != master.size:
                    ref_im = ref_im.resize(master.size, Image.Resampling.LANCZOS)
                init_img = Image.blend(master, ref_im, alpha=0.25)
            plan = self.resolve_plan(style, model_id=model_id, width=master.width, height=master.height, steps=steps)
            pipe, load_s = self._load_pipeline("pose", plan)
            import torch  # type: ignore

            identity_adapter = "img2img_only"
            pose_kwargs: Dict[str, Any] = {
                "prompt": f"{prompt}, action pose: {action}, keep exact character identity and outfit",
                "image": init_img,
                "strength": float(strength),
                "num_inference_steps": plan["steps"],
                "generator": torch.Generator(device="cpu").manual_seed(int(seed)),
            }
            if ip_adapter_repo and hasattr(pipe, "load_ip_adapter"):
                pipe.load_ip_adapter(
                    ip_adapter_repo,
                    subfolder="sdxl_models" if "xl" in plan["model_id"].lower() else "models",
                    weight_name=ip_adapter_weight or "ip-adapter_sdxl.bin",
                )
                if hasattr(pipe, "set_ip_adapter_scale"):
                    pipe.set_ip_adapter_scale(float(ip_adapter_scale))
                pose_kwargs["ip_adapter_image"] = master
                identity_adapter = f"ip_adapter:{ip_adapter_repo}@{ip_adapter_scale}"
            if not is_flux_model(plan["model_id"]) and negative_prompt:
                pose_kwargs["negative_prompt"] = negative_prompt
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
                "used_reference_frame": reference_frame_png is not None,
                "identity_adapter": identity_adapter,
                "width": img.width,
                "height": img.height,
                "steps": plan["steps"],
                "seed": int(seed),
                "load_s": load_s,
                "generation_s": gen_s,
                "sha256": hashlib.sha256(png_bytes).hexdigest(),
                "image_b64": base64.b64encode(png_bytes).decode("ascii"),
            }


class GPUWorkerHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address: Tuple[str, int], hw: Optional[HardwareProfile] = None) -> None:
        self.hw = hw or probe_hardware()
        self.engine = DiffusersEngine(self.hw)
        super().__init__(server_address, GPUWorkerHandler)


class GPUWorkerHandler(BaseHTTPRequestHandler):
    server: GPUWorkerHTTPServer

    def log_message(self, format: str, *args: object) -> None:
        return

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
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            rt = check_ai_runtime()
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
                    ip_adapter_repo=body.get("ip_adapter_repo"),
                    ip_adapter_weight=body.get("ip_adapter_weight"),
                    ip_adapter_scale=float(body.get("ip_adapter_scale", 0.6)),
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
        "--allow-remote",
        action="store_true",
        help="Explicitly allow binding a non-loopback address (for trusted LAN GPU workers).",
    )
    args = parser.parse_args(argv)
    if args.host not in LOOPBACK_HOSTNAMES and not args.allow_remote:
        raise SystemExit(
            f"Refusing to bind non-loopback host {args.host!r} without --allow-remote"
        )
    server = GPUWorkerHTTPServer((args.host, args.port))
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

"""Tests enforcing English-only image-model prompts across all AssetLoom entry points.

Covers:
- Shared boundary (backend.prompt_policy): allows proper names with diacritics
  (not ASCII-only), rejects known non-English prose and negative prompts without
  silently dropping text.
- Built-in templates audit (gpu_worker, benchmark_d4_pilot, prompt_policy).
- Outgoing provider payload inspection using fake ComfyUI and fake Diffusers
  providers for create, regenerate, inpaint, pose, batch, and replay.
- Preservation of original legacy PNG and JSON metadata containing non-English text.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from backend.app import create_app
from backend.hardware_advisor import HardwareProfile
from backend.image_ops import read_png_provenance
from backend.prompt_policy import (
    ENGLISH_DEFAULT_NEGATIVE_PROMPT,
    ENGLISH_STYLE_TEMPLATES,
    PromptLanguageError,
    enforce_english_model_prompts,
)
from workers.benchmark_d4_pilot import (
    D4_BENCHMARK_CASES,
    D4_NEGATIVE_PROMPT,
    run_d4_benchmark,
)
from workers.gpu_worker import (
    ACTION_POSE_DESCRIPTORS,
    ComfyUILocalEngine,
    DiffusersEngine,
    build_action_pose_prompt,
)


def _make_rgba_png(size: tuple[int, int] = (64, 64), color: tuple[int, int, int, int] = (40, 120, 200, 255)) -> bytes:
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    for y in range(8, size[1] - 8):
        for x in range(16, size[0] - 16):
            im.putpixel((x, y), color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _make_legacy_v1_png(prompt_raw: str, prompt_sent: str) -> bytes:
    im = Image.new("RGBA", (64, 64), (30, 90, 140, 255))
    pnginfo = PngImagePlugin.PngInfo()
    legacy_payload = {
        "asset_id": "legacy_vn_01",
        "project_id": "svhk",
        "kind": "concept",
        "provenance": {
            "prompt_raw": prompt_raw,
            "prompt_sent": prompt_sent,
            "seed": 777,
            "provider": "comfyui_cuda",
            "model": "sdxl_legacy.safetensors",
        },
    }
    pnginfo.add_itxt("assetloom_provenance", json.dumps(legacy_payload, ensure_ascii=False))
    buf = io.BytesIO()
    im.save(buf, format="PNG", pnginfo=pnginfo)
    return buf.getvalue()


def _fake_hw() -> HardwareProfile:
    return HardwareProfile(
        os_name="Windows",
        os_version="11",
        arch="AMD64",
        cpu_name="Test CPU",
        cpu_cores=8,
        ram_gb=32.0,
        free_disk_gb=500.0,
        backend="cuda",
        gpu_name="Test RTX 4060",
        vram_gb=8.0,
    )


class _FakeComfyServer:
    """In-process fake ComfyUI HTTP server recording outgoing CLIPTextEncode payloads."""

    def __init__(self, output_png: bytes) -> None:
        self.output_png = output_png
        self.prompt_payloads: list[dict] = []
        self._counter = 0

        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:
                return

            def _send_json(self, obj: dict, status: int = 200) -> None:
                data = json.dumps(obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path.startswith("/object_info/CheckpointLoaderSimple"):
                    self._send_json(
                        {
                            "CheckpointLoaderSimple": {
                                "input": {"required": {"ckpt_name": [["test_sdxl.safetensors"]]}}
                            }
                        }
                    )
                    return
                if self.path.startswith("/history/"):
                    pid = self.path.split("/history/", 1)[1]
                    self._send_json(
                        {
                            pid: {
                                "outputs": {
                                    "7": {
                                        "images": [
                                            {"filename": "out.png", "subfolder": "", "type": "output"}
                                        ]
                                    }
                                }
                            }
                        }
                    )
                    return
                if self.path.startswith("/view"):
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(outer.output_png)))
                    self.end_headers()
                    self.wfile.write(outer.output_png)
                    return
                self._send_json({"error": "not found"}, status=404)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                if self.path == "/upload/image":
                    self._send_json({"name": "uploaded.png"})
                    return
                if self.path == "/prompt":
                    body = json.loads(raw.decode("utf-8"))
                    workflow = body.get("prompt", {})
                    clip_texts = {
                        node_id: node["inputs"]["text"]
                        for node_id, node in workflow.items()
                        if node.get("class_type") == "CLIPTextEncode"
                    }
                    outer.prompt_payloads.append({"workflow": workflow, "clip_texts": clip_texts})
                    outer._counter += 1
                    self._send_json({"prompt_id": f"pid-{outer._counter}"})
                    return
                self._send_json({"error": "not found"}, status=404)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_FakeComfyServer":
        self._thread.start()
        return self

    def __exit__(self, *args) -> None:
        self._server.shutdown()
        self._server.server_close()


class _FakeWorkerServer:
    """In-process fake GPU Worker HTTP server recording all /generate/* payloads."""

    def __init__(self, output_png: bytes) -> None:
        self.output_png = output_png
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:
                return

            def _send_json(self, obj: dict, status: int = 200) -> None:
                data = json.dumps(obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send_json({"status": "ok", "backend": "fake_worker"})
                    return
                self._send_json({"error": "not found"}, status=404)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                outer.requests.append({"path": self.path, "body": body})
                im = Image.open(io.BytesIO(outer.output_png)).convert("RGBA")
                self._send_json(
                    {
                        "provider": "fake_comfyui",
                        "model": "test_sdxl.safetensors",
                        "precision": "fp16",
                        "device": "Test GPU",
                        "width": im.width,
                        "height": im.height,
                        "steps": int(body.get("steps") or 12),
                        "cfg": 5.5,
                        "sampler": "euler",
                        "scheduler": "normal",
                        "negative_prompt": body.get("negative_prompt", ""),
                        "workflow_version": f"fake_{self.path.strip('/').replace('/', '_')}_v1",
                        "seed": int(body.get("seed") or 42),
                        "load_s": 0.0,
                        "generation_s": 0.05,
                        "peak_vram_mib": 512.0,
                        "sha256": hashlib.sha256(outer.output_png).hexdigest(),
                        "image_b64": base64.b64encode(outer.output_png).decode("ascii"),
                    }
                )

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_FakeWorkerServer":
        self._thread.start()
        return self

    def __exit__(self, *args) -> None:
        self._server.shutdown()
        self._server.server_close()


class _FakeTorchGenerator:
    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.seed = 0

    def manual_seed(self, seed: int) -> "_FakeTorchGenerator":
        self.seed = int(seed)
        return self


def _build_fake_torch_module() -> types.ModuleType:
    mod = types.ModuleType("torch")
    mod.float16 = "float16"
    mod.bfloat16 = "bfloat16"
    mod.float32 = "float32"
    mod.Generator = _FakeTorchGenerator
    mod.inference_mode = contextlib.nullcontext
    mod.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 0,
    )
    return mod


class PromptPolicyUnitTests(unittest.TestCase):
    def test_allows_english_with_non_ascii_proper_names_and_loanwords(self) -> None:
        cases = [
            "full-body 2D game sprite of General Lý Thường Kiệt in bronze armor holding a curved sword",
            "heroine Trưng Trắc riding into battle, bold black ink outline, flat cel-shaded colors",
            "scholar Nguyễn Trãi in emerald silk robe, soft painterly lighting",
            "knight Jeanne d'Arc holding an épée outside a rustic café, clean silhouette",
            "archer José aiming a wooden bow, full body sprite on pure white background",
            "Lý Thường Kiệt, full-body 2D sprite in bronze armor",
        ]
        for text in cases:
            p, neg = enforce_english_model_prompts(
                prompt=text,
                negative_prompt=ENGLISH_DEFAULT_NEGATIVE_PROMPT,
            )
            self.assertEqual(p, text)
            self.assertEqual(neg, ENGLISH_DEFAULT_NEGATIVE_PROMPT)

    def test_allows_valid_short_english_tags_in_both_fields(self) -> None:
        short_prompts = [
            "hero",
            "hero idle",
            "knight hero",
            "gold emblem",
            "flat cel-shaded",
            "pixel art, 2d sprite",
            "wide shot, clean silhouette",
        ]
        short_negatives = [
            "blurry",
            "blurry, lowres",
            "cropped feet, extra limbs",
            "no shadow",
            "text, watermark",
        ]
        for p in short_prompts:
            for neg in short_negatives:
                got_p, got_neg = enforce_english_model_prompts(prompt=p, negative_prompt=neg)
                self.assertEqual(got_p, p)
                self.assertEqual(got_neg, neg)

    def test_rejects_non_english_italian_dutch_mixed_and_uncertain_on_both_fields(self) -> None:
        bad_prompts = [
            # Vietnamese (accented & unaccented)
            "Tướng quân Lý Thường Kiệt cầm kiếm mặc giáp đồng trên nền trắng",
            "tuong linh cam kiem mac giap do nen trang",
            # Non-Latin scripts
            "手持长剑的将军角色立绘",
            "рыцарь в доспехах с мечом",
            # Spanish & French
            "guerrero con armadura dorada y espada sobre fondo blanco",
            "chevalier avec armure et épée sur fond blanc",
            # Italian & Dutch
            "cavaliere con armatura d'oro e spada su sfondo bianco",
            "guerriero medievale con scudo luminoso",
            "ridder in gouden harnas met zwaard op witte achtergrond",
            "volledige figuur zonder schaduw op witte achtergrond",
            # Mixed English + non-English clauses
            "full-body 2D sprite of knight, sfocato e piedi tagliati",
            "knight hero in silver armor, op witte achtergrond zonder schaduw",
            "hero sprite op witte achtergrond",
            "full-body warrior, cavaliere con spada",
            # Uncertain / unrecognized Latin text (not in any blocklist) & bare name without English
            "blorptax flibber wuzzle",
            "hero sprite, zqxv plorm",
            "Lý Thường Kiệt",
        ]
        for bad in bad_prompts:
            with self.assertRaises(PromptLanguageError, msg=f"Expected prompt rejection for: {bad!r}") as ctx:
                enforce_english_model_prompts(prompt=bad, negative_prompt="blurry, lowres")
            self.assertEqual(ctx.exception.field_name, "prompt")
            msg = str(ctx.exception).lower()
            self.assertIn("english", msg)
            self.assertIn("rewrite", msg)

        bad_negatives = [
            "mờ nhòe, mất chân, thừa ngón tay, có chữ",
            "模糊, 水印, 文字",
            "fondo borroso, sin pies",
            # Italian & Dutch negative prompts
            "sfocato, piedi tagliati, sfondo complesso",
            "wazig, slechte kwaliteit, afgesneden voeten",
            # Mixed English + Italian/Dutch/uncertain negative prompts
            "blurry, lowres, achtergrond wazig",
            "blurry, sfocato",
            "watermark, zonder schaduw",
            "blurry, blorptax flibber",
        ]
        for bad_neg in bad_negatives:
            with self.assertRaises(PromptLanguageError, msg=f"Expected negative_prompt rejection for: {bad_neg!r}") as ctx:
                enforce_english_model_prompts(
                    prompt="full-body 2D game knight sprite on pure white background",
                    negative_prompt=bad_neg,
                )
            self.assertEqual(ctx.exception.field_name, "negative_prompt")
            self.assertIn("rewrite", str(ctx.exception).lower())

    def test_all_builtin_templates_are_valid_english(self) -> None:
        enforce_english_model_prompts(
            prompt="full-body hero sprite",
            negative_prompt=ENGLISH_DEFAULT_NEGATIVE_PROMPT,
        )
        for style, tpl in ENGLISH_STYLE_TEMPLATES.items():
            enforce_english_model_prompts(prompt=tpl, negative_prompt=D4_NEGATIVE_PROMPT, context=style)
        for action in ACTION_POSE_DESCRIPTORS:
            built_prompt, built_neg = build_action_pose_prompt(
                prompt="hero Lý Thường Kiệt in bronze armor",
                action=action,
                negative_prompt=D4_NEGATIVE_PROMPT,
            )
            enforce_english_model_prompts(prompt=built_prompt, negative_prompt=built_neg, context=action)
        for case in D4_BENCHMARK_CASES:
            enforce_english_model_prompts(prompt=case["prompt"], negative_prompt=D4_NEGATIVE_PROMPT)
            enforce_english_model_prompts(prompt=case["inpaint_prompt"], negative_prompt=D4_NEGATIVE_PROMPT)


class FakeComfyUIProviderPayloadTests(unittest.TestCase):
    def test_comfyui_create_regenerate_inpaint_pose_payloads_and_rejections(self) -> None:
        sample_png = _make_rgba_png()
        with _FakeComfyServer(sample_png) as fake_comfy:
            engine = ComfyUILocalEngine(_fake_hw(), comfyui_url=fake_comfy.url)

            # 1. Create
            concept_prompt = "full-body 2D sprite of Lý Thường Kiệt in teal and bronze armor"
            neg_prompt = "blurry, lowres, cropped feet, text, watermark"
            engine.generate_concept(
                prompt=concept_prompt,
                negative_prompt=neg_prompt,
                style="painterly",
                seed=101,
                steps=8,
            )
            # 2. Regenerate (new seed)
            engine.generate_concept(
                prompt=concept_prompt,
                negative_prompt=neg_prompt,
                style="painterly",
                seed=202,
                steps=8,
            )
            # 3. Inpaint
            inpaint_prompt = "ornate golden dragon crest on chest armor for Trưng Trắc"
            engine.generate_inpaint(
                original_png=sample_png,
                mask_box=(20, 20, 44, 44),
                feather_px=2,
                prompt=inpaint_prompt,
                negative_prompt=neg_prompt,
                style="painterly",
                seed=303,
                steps=8,
            )
            # 4. Pose
            pose_prompt = "full-body warrior José in steel armor"
            engine.generate_pose(
                master_png=sample_png,
                prompt=pose_prompt,
                action="attack",
                negative_prompt=neg_prompt,
                style="painterly",
                seed=404,
                steps=8,
            )

            self.assertEqual(len(fake_comfy.prompt_payloads), 4)
            # Inspect exact outgoing ComfyUI CLIPTextEncode texts
            for idx, record in enumerate(fake_comfy.prompt_payloads):
                pos_text = record["clip_texts"]["2"]
                neg_text = record["clip_texts"]["3"]
                enforce_english_model_prompts(prompt=pos_text, negative_prompt=neg_text, context=f"comfy_{idx}")
                self.assertIn(neg_prompt, neg_text)

            self.assertIn("Lý Thường Kiệt", fake_comfy.prompt_payloads[0]["clip_texts"]["2"])
            self.assertIn("Lý Thường Kiệt", fake_comfy.prompt_payloads[1]["clip_texts"]["2"])
            self.assertIn("Trưng Trắc", fake_comfy.prompt_payloads[2]["clip_texts"]["2"])
            self.assertIn("José", fake_comfy.prompt_payloads[3]["clip_texts"]["2"])
            self.assertIn("attack action pose", fake_comfy.prompt_payloads[3]["clip_texts"]["2"])

            # Rejections MUST NOT send any request to ComfyUI
            sent_before = len(fake_comfy.prompt_payloads)
            with self.assertRaises(PromptLanguageError):
                engine.generate_concept(
                    prompt="Tướng quân cầm kiếm mặc giáp đỏ",
                    negative_prompt=neg_prompt,
                )
            with self.assertRaises(PromptLanguageError):
                engine.generate_inpaint(
                    original_png=sample_png,
                    mask_box=(20, 20, 44, 44),
                    prompt="golden emblem on chest",
                    negative_prompt="mờ nhòe, mất chân",
                )
            with self.assertRaises(PromptLanguageError):
                engine.generate_pose(
                    master_png=sample_png,
                    prompt="手持长剑的武将",
                    action="idle",
                    negative_prompt=neg_prompt,
                )
            self.assertEqual(len(fake_comfy.prompt_payloads), sent_before)


class FakeDiffusersProviderPayloadTests(unittest.TestCase):
    def test_diffusers_create_regenerate_inpaint_pose_payloads_and_rejections(self) -> None:
        sample_png = _make_rgba_png()
        fake_calls: list[dict] = []
        load_calls: list[tuple] = []

        class _FakePipeline:
            def __call__(self, **kwargs):
                fake_calls.append(kwargs)
                return types.SimpleNamespace(images=[Image.new("RGB", (64, 64), (80, 120, 160))])

        engine = DiffusersEngine(_fake_hw())

        def _fake_load(task: str, plan: dict, **kwargs):
            load_calls.append((task, plan["model_id"], plan["precision"]))
            return _FakePipeline(), 0.01

        fake_torch = _build_fake_torch_module()
        with patch.dict(sys.modules, {"torch": fake_torch}), patch.object(
            engine, "_load_pipeline", side_effect=_fake_load
        ):
            neg_prompt = "blurry, watermark, cropped feet"
            # 1. Create
            engine.generate_concept(
                prompt="full-body 2D sprite of Nguyễn Trãi in green scholar robe",
                negative_prompt=neg_prompt,
                style="cel_shading",
                seed=11,
                width=64,
                height=64,
                steps=4,
            )
            # 2. Regenerate
            engine.generate_concept(
                prompt="full-body 2D sprite of Nguyễn Trãi in green scholar robe",
                negative_prompt=neg_prompt,
                style="cel_shading",
                seed=22,
                width=64,
                height=64,
                steps=4,
            )
            # 3. Inpaint
            engine.generate_inpaint(
                original_png=sample_png,
                mask_box=(16, 16, 48, 48),
                feather_px=2,
                prompt="bright silver phoenix clasp for Trưng Trắc",
                negative_prompt=neg_prompt,
                style="cel_shading",
                seed=33,
                steps=4,
            )
            # 4. Pose
            engine.generate_pose(
                master_png=sample_png,
                prompt="heroine Jeanne d'Arc in silver armor",
                action="victory",
                negative_prompt=neg_prompt,
                style="cel_shading",
                seed=44,
                steps=4,
            )

            self.assertEqual(len(fake_calls), 4)
            for idx, call in enumerate(fake_calls):
                enforce_english_model_prompts(
                    prompt=call["prompt"],
                    negative_prompt=call["negative_prompt"],
                    context=f"diffusers_{idx}",
                )
                self.assertIn(neg_prompt, call["negative_prompt"])

            self.assertIn("Nguyễn Trãi", fake_calls[0]["prompt"])
            self.assertIn("Trưng Trắc", fake_calls[2]["prompt"])
            self.assertIn("Jeanne d'Arc", fake_calls[3]["prompt"])
            self.assertIn("victory celebration pose", fake_calls[3]["prompt"])

            # Non-English rejections happen BEFORE loading pipeline or invoking provider
            calls_before = len(fake_calls)
            loads_before = len(load_calls)
            with self.assertRaises(PromptLanguageError):
                engine.generate_concept(
                    prompt="nhân vật cầm kiếm đứng trên nền trắng",
                    negative_prompt=neg_prompt,
                )
            with self.assertRaises(PromptLanguageError):
                engine.generate_inpaint(
                    original_png=sample_png,
                    mask_box=(16, 16, 48, 48),
                    prompt="golden belt buckle",
                    negative_prompt="mờ nhòe, cắt chân",
                )
            with self.assertRaises(PromptLanguageError):
                engine.generate_pose(
                    master_png=sample_png,
                    prompt="guerrero con espada",
                    action="attack",
                    negative_prompt=neg_prompt,
                )
            self.assertEqual(len(fake_calls), calls_before)
            self.assertEqual(len(load_calls), loads_before)


class BackendAndBatchFlowTests(unittest.TestCase):
    def _wait_job(self, client: TestClient, job_id: str, timeout_s: float = 5.0) -> dict:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            r = client.get(f"/api/jobs/{job_id}")
            self.assertEqual(r.status_code, 200)
            data = r.json()
            if data["status"] in {"succeeded", "failed", "cancelled"}:
                return data
            time.sleep(0.05)
        self.fail(f"Job {job_id} did not finish within {timeout_s}s")

    def test_backend_create_regenerate_inpaint_pose_and_replay_preserves_legacy_metadata(self) -> None:
        sample_png = _make_rgba_png()
        with tempfile.TemporaryDirectory() as tmp, _FakeWorkerServer(sample_png) as fake_worker:
            app = create_app(data_dir=Path(tmp) / "data", gpu_worker_url=fake_worker.url)
            client = TestClient(app)
            proj_resp = client.post(
                "/api/projects",
                json={
                    "project_id": "p_en",
                    "name": "English Prompt Gate",
                    "style_guide_id": "cel_shading_v1",
                    "style_keywords": "flat cel-shaded 2D mobile game sprite",
                    "cell_size": 256,
                },
            )
            self.assertEqual(proj_resp.status_code, 201)

            # 1. Reject non-English prompt & negative prompt BEFORE queuing or calling worker
            bad_job = client.post(
                "/api/projects/p_en/jobs",
                json={
                    "job_type": "concept",
                    "prompt": "Tướng quân Lý Thường Kiệt cầm kiếm trên nền trắng",
                    "negative_prompt": "blurry, lowres",
                },
            )
            self.assertEqual(bad_job.status_code, 400)
            self.assertIn("English", bad_job.json()["detail"])
            self.assertEqual(len(fake_worker.requests), 0)

            bad_neg = client.post(
                "/api/projects/p_en/jobs",
                json={
                    "job_type": "concept",
                    "prompt": "full-body 2D sprite of Lý Thường Kiệt in bronze armor",
                    "negative_prompt": "mờ nhòe, mất chân, chữ ký",
                },
            )
            self.assertEqual(bad_neg.status_code, 400)
            self.assertIn("negative_prompt", bad_neg.json()["detail"])
            self.assertEqual(len(fake_worker.requests), 0)

            # 2. Valid create (with Vietnamese proper name allowed)
            r_create = client.post(
                "/api/projects/p_en/jobs",
                json={
                    "job_type": "concept",
                    "prompt": "full-body 2D sprite of Lý Thường Kiệt in bronze armor",
                    "negative_prompt": "blurry, watermark, cropped feet",
                    "seed": 100,
                },
            )
            self.assertEqual(r_create.status_code, 202)
            done_create = self._wait_job(client, r_create.json()["job_id"])
            self.assertEqual(done_create["status"], "succeeded")
            master_draft_id = done_create["result_asset_id"]
            approve_resp = client.post(f"/api/assets/{master_draft_id}/approve")
            self.assertEqual(approve_resp.status_code, 200)
            master_id = approve_resp.json()["asset_id"]

            # 3. Valid inpaint
            r_inpaint = client.post(
                "/api/projects/p_en/jobs",
                json={
                    "job_type": "inpaint",
                    "source_asset_id": master_id,
                    "mask_box": [16, 16, 48, 48],
                    "prompt": "ornate golden belt buckle for Lý Thường Kiệt",
                    "negative_prompt": "blurry, watermark",
                    "seed": 101,
                },
            )
            self.assertEqual(r_inpaint.status_code, 202)
            self.assertEqual(self._wait_job(client, r_inpaint.json()["job_id"])["status"], "succeeded")

            # 4. Valid pose
            r_pose = client.post(
                "/api/projects/p_en/jobs",
                json={
                    "job_type": "pose",
                    "master_asset_id": master_id,
                    "action": "attack",
                    "prompt": "General Lý Thường Kiệt in bronze armor",
                    "negative_prompt": "blurry, watermark",
                    "seed": 102,
                },
            )
            self.assertEqual(r_pose.status_code, 202)
            done_pose = self._wait_job(client, r_pose.json()["job_id"])
            self.assertEqual(done_pose["status"], "succeeded", done_pose.get("error_message"))

            # Verify every outgoing payload sent to the fake worker is valid English with proper name intact
            self.assertEqual(len(fake_worker.requests), 3)
            for req in fake_worker.requests:
                enforce_english_model_prompts(
                    prompt=req["body"]["prompt"],
                    negative_prompt=req["body"].get("negative_prompt", ""),
                )
                self.assertIn("Lý Thường Kiệt", req["body"]["prompt"])

            # 5. Preserve original legacy PNG & JSON metadata containing Vietnamese prompts
            legacy_vn_prompt = "Tướng quân Lý Thường Kiệt cầm kiếm mặc giáp đồng"
            legacy_png = _make_legacy_v1_png(legacy_vn_prompt, legacy_vn_prompt)
            legacy_sha = hashlib.sha256(legacy_png).hexdigest()

            r_import = client.post(
                "/api/projects/p_en/assets/import",
                json={
                    "kind": "concept",
                    "prompt_raw": legacy_vn_prompt,
                    "prompt_sent": legacy_vn_prompt,
                    "seed": 777,
                    "provider": "legacy_import",
                    "model": "sdxl_legacy",
                    "image_b64": base64.b64encode(legacy_png).decode("ascii"),
                },
            )
            self.assertEqual(r_import.status_code, 201)
            legacy_asset = r_import.json()
            legacy_id = legacy_asset["asset_id"]

            # Approve and export the legacy asset BEFORE replay so we can verify
            # the old export manifest JSON and exported PNG hashes remain unchanged.
            legacy_approve = client.post(f"/api/assets/{legacy_id}/approve")
            self.assertEqual(legacy_approve.status_code, 200)
            legacy_approved_id = legacy_approve.json()["asset_id"]
            legacy_export = client.post(f"/api/assets/{legacy_approved_id}/export", json={})
            self.assertEqual(legacy_export.status_code, 201)
            export_info = legacy_export.json()
            legacy_export_id = export_info["export_id"]
            manifest_before = client.get(f"/api/exports/{legacy_export_id}/manifest").content
            png_export_before = client.get(f"/api/exports/{legacy_export_id}/png").content
            manifest_sha_before = hashlib.sha256(manifest_before).hexdigest()
            png_export_sha_before = hashlib.sha256(png_export_before).hexdigest()
            self.assertEqual(manifest_sha_before, export_info["manifest_sha256"])
            self.assertEqual(png_export_sha_before, export_info["png_sha256"])

            # Original PNG blob and legacy metadata are preserved verbatim
            blob_resp = client.get(f"/api/assets/{legacy_id}/blob")
            self.assertEqual(blob_resp.status_code, 200)
            self.assertEqual(hashlib.sha256(blob_resp.content).hexdigest(), legacy_sha)
            parsed_legacy = read_png_provenance(blob_resp.content)
            self.assertIsNotNone(parsed_legacy)
            self.assertEqual(parsed_legacy["effective_prompts"]["prompt_sent"], legacy_vn_prompt)
            self.assertEqual(legacy_asset["prompt_raw"], legacy_vn_prompt)

            # Replay WITHOUT English override -> HTTP 400 asking for English rewrite, 0 worker calls
            calls_before_replay = len(fake_worker.requests)
            r_replay_blocked = client.post(f"/api/assets/{legacy_id}/replay", json={})
            self.assertEqual(r_replay_blocked.status_code, 400)
            self.assertIn("rewrite", r_replay_blocked.json()["detail"].lower())
            self.assertEqual(len(fake_worker.requests), calls_before_replay)

            # Replay WITH English override (keeping proper name) -> succeeds!
            r_replay_ok = client.post(
                f"/api/assets/{legacy_id}/replay",
                json={
                    "prompt_override": "full-body 2D sprite of General Lý Thường Kiệt holding a sword in bronze armor",
                    "negative_prompt_override": "blurry, cropped feet, watermark",
                },
            )
            self.assertEqual(r_replay_ok.status_code, 202)
            done_replay = self._wait_job(client, r_replay_ok.json()["job_id"])
            self.assertEqual(done_replay["status"], "succeeded")
            self.assertEqual(len(fake_worker.requests), calls_before_replay + 1)
            replay_payload = fake_worker.requests[-1]["body"]
            enforce_english_model_prompts(
                prompt=replay_payload["prompt"],
                negative_prompt=replay_payload.get("negative_prompt", ""),
            )
            self.assertIn("Lý Thường Kiệt", replay_payload["prompt"])
            self.assertEqual(replay_payload["negative_prompt"], "blurry, cropped feet, watermark")

            # Original legacy PNG blob, DB metadata, AND old export manifest JSON + PNG hashes STILL untouched after replay
            blob_after = client.get(f"/api/assets/{legacy_id}/blob").content
            self.assertEqual(hashlib.sha256(blob_after).hexdigest(), legacy_sha)
            assets_list = client.get("/api/projects/p_en/assets").json()["assets"]
            orig_row = next(a for a in assets_list if a["asset_id"] == legacy_id)
            self.assertEqual(orig_row["prompt_raw"], legacy_vn_prompt)
            manifest_after = client.get(f"/api/exports/{legacy_export_id}/manifest").content
            png_export_after = client.get(f"/api/exports/{legacy_export_id}/png").content
            self.assertEqual(hashlib.sha256(manifest_after).hexdigest(), manifest_sha_before)
            self.assertEqual(hashlib.sha256(png_export_after).hexdigest(), png_export_sha_before)
            manifest_json_after = json.loads(manifest_after.decode("utf-8"))
            self.assertEqual(manifest_json_after["provenance"]["prompt_raw"], legacy_vn_prompt)

    def test_batch_d4_benchmark_enforces_english_before_worker_dispatch(self) -> None:
        sample_png = _make_rgba_png((128, 128))
        with tempfile.TemporaryDirectory() as tmp, _FakeWorkerServer(sample_png) as fake_worker:
            # Built-in English cases dispatch cleanly and every outgoing payload is English
            with patch("workers.benchmark_d4_pilot.D4_BENCHMARK_CASES", D4_BENCHMARK_CASES[:1]):
                run_d4_benchmark(
                    worker_url=fake_worker.url,
                    out_dir=Path(tmp) / "ok",
                    seed=42,
                    target_cell_px=64,
                )
            self.assertEqual(len(fake_worker.requests), 3)  # concept + inpaint + pose
            for req in fake_worker.requests:
                enforce_english_model_prompts(
                    prompt=req["body"]["prompt"],
                    negative_prompt=req["body"].get("negative_prompt", ""),
                )

            # Non-English batch case fails BEFORE any HTTP /generate/* call to worker
            calls_before = len(fake_worker.requests)
            bad_cases = [
                {
                    "style": "cel_shading",
                    "label": "Bad non-English case",
                    "prompt": "Chiến binh cầm kiếm đứng trên nền trắng",
                    "inpaint_prompt": "golden emblem on chest",
                    "pose_action": "attack",
                }
            ]
            with patch("workers.benchmark_d4_pilot.D4_BENCHMARK_CASES", bad_cases):
                with self.assertRaises(PromptLanguageError):
                    run_d4_benchmark(
                        worker_url=fake_worker.url,
                        out_dir=Path(tmp) / "bad",
                        seed=42,
                        target_cell_px=64,
                    )
            self.assertEqual(len(fake_worker.requests), calls_before)


if __name__ == "__main__":
    unittest.main()

"""Tests for English built-in templates/defaults and verbatim multilingual user prompt passthrough.

Covers:
- Built-in templates and default positive/negative prompts are English.
- Ordinary type, size, and safety checks (empty prompt, non-string, NUL byte,
  max length) are enforced without any language detection, blocking, or translation.
- Exact Unicode payload passthrough on BOTH fake ComfyUI and fake Diffusers
  providers across create, regenerate, inpaint, and pose.
- Backend create/inpaint/pose/batch and legacy PNG/JSON replay with NO English
  override, preserving original PNG blob, DB metadata, and old export manifest
  JSON + PNG SHA-256 hashes bit-identical.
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
    ENGLISH_DEFAULT_POSITIVE_PROMPT,
    ENGLISH_STYLE_TEMPLATES,
    MAX_PROMPT_CHARS,
    validate_model_prompts,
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
    def test_builtin_templates_and_defaults_are_english_ascii(self) -> None:
        # Built-in defaults and templates are authored in English
        for text in [
            ENGLISH_DEFAULT_POSITIVE_PROMPT,
            ENGLISH_DEFAULT_NEGATIVE_PROMPT,
            D4_NEGATIVE_PROMPT,
            *ENGLISH_STYLE_TEMPLATES.values(),
        ]:
            self.assertTrue(text.strip())
            self.assertTrue(text.isascii(), f"Built-in template should be English ASCII: {text!r}")

        for action, (pos_tpl, neg_tpl) in ACTION_POSE_DESCRIPTORS.items():
            self.assertTrue(pos_tpl.isascii(), f"Action {action} pos template not English ASCII")
            self.assertTrue(neg_tpl.isascii(), f"Action {action} neg template not English ASCII")
            built_pos, built_neg = build_action_pose_prompt(
                prompt="hero in bronze armor",
                action=action,
                negative_prompt=D4_NEGATIVE_PROMPT,
            )
            self.assertTrue(built_pos.isascii())
            self.assertTrue(built_neg.isascii())

        for case in D4_BENCHMARK_CASES:
            self.assertTrue(case["prompt"].isascii())
            self.assertTrue(case["inpaint_prompt"].isascii())

    def test_user_prompts_in_any_language_pass_through_verbatim(self) -> None:
        multilingual_pairs = [
            ("Tướng quân Lý Thường Kiệt cầm kiếm mặc giáp đồng", "mờ nhòe, mất chân, chữ ký"),
            ("手持长剑的将军角色立绘", "模糊, 水印, 文字"),
            ("рыцарь в доспехах с мечом", "размытый фон, обрезанные ноги"),
            ("cavaliere con armatura d'oro e spada su sfondo bianco", "sfocato, piedi tagliati"),
            ("ridder in gouden harnas met zwaard op witte achtergrond", "wazig, afgesneden voeten"),
            ("full-body 2D sprite of knight, sfocato e piedi tagliati", "blurry, achtergrond wazig"),
            ("blorptax flibber wuzzle", "zqxv plorm"),
        ]
        for prompt, neg in multilingual_pairs:
            got_p, got_n = validate_model_prompts(prompt=prompt, negative_prompt=neg)
            self.assertEqual(got_p, prompt)
            self.assertEqual(got_n, neg)

    def test_ordinary_type_size_and_safety_checks_remain_enforced(self) -> None:
        with self.assertRaises(ValueError):
            validate_model_prompts(prompt="   ", negative_prompt="")
        with self.assertRaises(ValueError):
            validate_model_prompts(prompt=None, negative_prompt="")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            validate_model_prompts(prompt=123, negative_prompt="")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            validate_model_prompts(prompt="hero\x00injected", negative_prompt="")
        with self.assertRaises(ValueError):
            validate_model_prompts(prompt="hero", negative_prompt="blurry\x00bad")
        with self.assertRaises(ValueError):
            validate_model_prompts(prompt="a" * (MAX_PROMPT_CHARS + 1), negative_prompt="")
        with self.assertRaises(ValueError):
            validate_model_prompts(prompt="hero", negative_prompt="b" * (MAX_PROMPT_CHARS + 1))


class FakeComfyUIProviderPayloadTests(unittest.TestCase):
    def test_comfyui_passes_exact_unicode_payloads_verbatim_and_enforces_safety_bounds(self) -> None:
        sample_png = _make_rgba_png()
        with _FakeComfyServer(sample_png) as fake_comfy:
            engine = ComfyUILocalEngine(_fake_hw(), comfyui_url=fake_comfy.url)

            vn_prompt = "Tướng quân Lý Thường Kiệt cầm kiếm mặc giáp đồng trên nền trắng"
            vn_neg = "mờ nhòe, mất chân, chữ ký, nền phức tạp"
            cjk_prompt = "手持长剑的将军角色立绘 — 全身立绘"
            cjk_neg = "模糊, 水印, 截断脚部"
            it_prompt = "cresta d'oro sul petto di Trưng Trắc"
            nl_neg = "wazig, afgesneden voeten, zonder schaduw"
            pose_prompt = "рыцарь José в броне"

            # 1. Create (Vietnamese)
            engine.generate_concept(
                prompt=vn_prompt,
                negative_prompt=vn_neg,
                style="painterly",
                seed=101,
                steps=8,
            )
            # 2. Regenerate (CJK)
            engine.generate_concept(
                prompt=cjk_prompt,
                negative_prompt=cjk_neg,
                style="painterly",
                seed=202,
                steps=8,
            )
            # 3. Inpaint (Italian + Vietnamese name + Dutch negative)
            engine.generate_inpaint(
                original_png=sample_png,
                mask_box=(20, 20, 44, 44),
                feather_px=2,
                prompt=it_prompt,
                negative_prompt=nl_neg,
                style="painterly",
                seed=303,
                steps=8,
            )
            # 4. Pose (Cyrillic + accented name)
            engine.generate_pose(
                master_png=sample_png,
                prompt=pose_prompt,
                action="attack",
                negative_prompt=vn_neg,
                style="painterly",
                seed=404,
                steps=8,
            )

            self.assertEqual(len(fake_comfy.prompt_payloads), 4)
            self.assertEqual(fake_comfy.prompt_payloads[0]["clip_texts"]["2"], vn_prompt)
            self.assertEqual(fake_comfy.prompt_payloads[0]["clip_texts"]["3"], vn_neg)
            self.assertEqual(fake_comfy.prompt_payloads[1]["clip_texts"]["2"], cjk_prompt)
            self.assertEqual(fake_comfy.prompt_payloads[1]["clip_texts"]["3"], cjk_neg)
            self.assertEqual(fake_comfy.prompt_payloads[2]["clip_texts"]["2"], it_prompt)
            self.assertEqual(fake_comfy.prompt_payloads[2]["clip_texts"]["3"], nl_neg)
            self.assertIn(pose_prompt, fake_comfy.prompt_payloads[3]["clip_texts"]["2"])
            self.assertIn(vn_neg, fake_comfy.prompt_payloads[3]["clip_texts"]["3"])

            # Ordinary safety bounds still block BEFORE calling ComfyUI
            sent_before = len(fake_comfy.prompt_payloads)
            with self.assertRaises(ValueError):
                engine.generate_concept(prompt="bad\x00prompt", negative_prompt="")
            with self.assertRaises(ValueError):
                engine.generate_inpaint(
                    original_png=sample_png,
                    mask_box=(20, 20, 44, 44),
                    prompt="   ",
                    negative_prompt="",
                )
            with self.assertRaises(ValueError):
                engine.generate_pose(
                    master_png=sample_png,
                    prompt="x" * (MAX_PROMPT_CHARS + 1),
                    action="idle",
                )
            self.assertEqual(len(fake_comfy.prompt_payloads), sent_before)


class FakeDiffusersProviderPayloadTests(unittest.TestCase):
    def test_diffusers_passes_exact_unicode_payloads_verbatim_and_enforces_safety_bounds(self) -> None:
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
            vn_prompt = "Nhân vật Nguyễn Trãi mặc áo dài lụa xanh lục"
            vn_neg = "mờ nhòe, mất chân, chữ ký"
            cjk_prompt = "青铜铠甲武将全身立绘"
            cjk_neg = "模糊, 水印"
            nl_prompt = "gouden drakenembleem voor Trưng Trắc"
            it_neg = "sfocato, piedi tagliati"
            pose_prompt = "Jeanne d'Arc cầm kiếm"

            # 1. Create (Vietnamese)
            engine.generate_concept(
                prompt=vn_prompt,
                negative_prompt=vn_neg,
                style="cel_shading",
                seed=11,
                width=64,
                height=64,
                steps=4,
            )
            # 2. Regenerate (CJK)
            engine.generate_concept(
                prompt=cjk_prompt,
                negative_prompt=cjk_neg,
                style="cel_shading",
                seed=22,
                width=64,
                height=64,
                steps=4,
            )
            # 3. Inpaint (Dutch + Vietnamese name + Italian negative)
            engine.generate_inpaint(
                original_png=sample_png,
                mask_box=(16, 16, 48, 48),
                feather_px=2,
                prompt=nl_prompt,
                negative_prompt=it_neg,
                style="cel_shading",
                seed=33,
                steps=4,
            )
            # 4. Pose (mixed Unicode)
            engine.generate_pose(
                master_png=sample_png,
                prompt=pose_prompt,
                action="victory",
                negative_prompt=vn_neg,
                style="cel_shading",
                seed=44,
                steps=4,
            )

            self.assertEqual(len(fake_calls), 4)
            self.assertEqual(fake_calls[0]["prompt"], vn_prompt)
            self.assertEqual(fake_calls[0]["negative_prompt"], vn_neg)
            self.assertEqual(fake_calls[1]["prompt"], cjk_prompt)
            self.assertEqual(fake_calls[1]["negative_prompt"], cjk_neg)
            self.assertEqual(fake_calls[2]["prompt"], nl_prompt)
            self.assertEqual(fake_calls[2]["negative_prompt"], it_neg)
            self.assertIn(pose_prompt, fake_calls[3]["prompt"])
            self.assertIn(vn_neg, fake_calls[3]["negative_prompt"])

            # Ordinary safety bounds still block BEFORE loading pipeline
            calls_before = len(fake_calls)
            loads_before = len(load_calls)
            with self.assertRaises(ValueError):
                engine.generate_concept(prompt="bad\x00prompt", negative_prompt="")
            with self.assertRaises(ValueError):
                engine.generate_inpaint(
                    original_png=sample_png,
                    mask_box=(16, 16, 48, 48),
                    prompt="golden belt",
                    negative_prompt="x" * (MAX_PROMPT_CHARS + 1),
                )
            with self.assertRaises(ValueError):
                engine.generate_pose(
                    master_png=sample_png,
                    prompt="   ",
                    action="attack",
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

    def test_backend_unicode_passthrough_safety_checks_and_legacy_replay_without_override(self) -> None:
        sample_png = _make_rgba_png()
        with tempfile.TemporaryDirectory() as tmp, _FakeWorkerServer(sample_png) as fake_worker:
            app = create_app(data_dir=Path(tmp) / "data", gpu_worker_url=fake_worker.url)
            client = TestClient(app)
            proj_resp = client.post(
                "/api/projects",
                json={
                    "project_id": "p_uni",
                    "name": "Multilingual Verbatim Gate",
                    "style_guide_id": "cel_shading_v1",
                    "style_keywords": "",
                    "cell_size": 256,
                },
            )
            self.assertEqual(proj_resp.status_code, 201)

            # 1. Ordinary safety checks still return HTTP 400 with 0 worker calls
            bad_nul = client.post(
                "/api/projects/p_uni/jobs",
                json={"job_type": "concept", "prompt": "hero\x00bad", "negative_prompt": ""},
            )
            self.assertEqual(bad_nul.status_code, 400)
            bad_len = client.post(
                "/api/projects/p_uni/jobs",
                json={"job_type": "concept", "prompt": "a" * (MAX_PROMPT_CHARS + 1), "negative_prompt": ""},
            )
            self.assertEqual(bad_len.status_code, 400)
            self.assertEqual(len(fake_worker.requests), 0)

            # 2. Vietnamese prompt & negative_prompt pass verbatim on create
            vn_prompt = "Tướng quân Lý Thường Kiệt cầm kiếm mặc giáp đồng"
            vn_neg = "mờ nhòe, mất chân, chữ ký"
            r_create = client.post(
                "/api/projects/p_uni/jobs",
                json={
                    "job_type": "concept",
                    "prompt": vn_prompt,
                    "negative_prompt": vn_neg,
                    "seed": 100,
                },
            )
            self.assertEqual(r_create.status_code, 202)
            done_create = self._wait_job(client, r_create.json()["job_id"])
            self.assertEqual(done_create["status"], "succeeded", done_create.get("error_message"))
            self.assertEqual(fake_worker.requests[-1]["body"]["prompt"], vn_prompt)
            self.assertEqual(fake_worker.requests[-1]["body"]["negative_prompt"], vn_neg)

            master_draft_id = done_create["result_asset_id"]
            approve_resp = client.post(f"/api/assets/{master_draft_id}/approve")
            self.assertEqual(approve_resp.status_code, 200)
            master_id = approve_resp.json()["asset_id"]

            # 3. Italian/Dutch inpaint passes verbatim
            it_prompt = "emblema dorato sul petto"
            nl_neg = "wazig, afgesneden voeten"
            r_inpaint = client.post(
                "/api/projects/p_uni/jobs",
                json={
                    "job_type": "inpaint",
                    "source_asset_id": master_id,
                    "mask_box": [16, 16, 48, 48],
                    "prompt": it_prompt,
                    "negative_prompt": nl_neg,
                    "seed": 101,
                },
            )
            self.assertEqual(r_inpaint.status_code, 202)
            self.assertEqual(self._wait_job(client, r_inpaint.json()["job_id"])["status"], "succeeded")
            self.assertEqual(fake_worker.requests[-1]["body"]["prompt"], it_prompt)
            self.assertEqual(fake_worker.requests[-1]["body"]["negative_prompt"], nl_neg)

            # 4. CJK pose passes verbatim
            cjk_prompt = "手持长剑的将军角色立绘"
            cjk_neg = "模糊, 水印"
            r_pose = client.post(
                "/api/projects/p_uni/jobs",
                json={
                    "job_type": "pose",
                    "master_asset_id": master_id,
                    "action": "attack",
                    "prompt": cjk_prompt,
                    "negative_prompt": cjk_neg,
                    "seed": 102,
                },
            )
            self.assertEqual(r_pose.status_code, 202)
            done_pose = self._wait_job(client, r_pose.json()["job_id"])
            self.assertEqual(done_pose["status"], "succeeded", done_pose.get("error_message"))
            self.assertEqual(fake_worker.requests[-1]["body"]["prompt"], cjk_prompt)
            self.assertEqual(fake_worker.requests[-1]["body"]["negative_prompt"], cjk_neg)

            # 5. Legacy Vietnamese PNG + exported manifest JSON: replay with NO English override
            legacy_vn_prompt = "Tướng quân Lý Thường Kiệt cưỡi ngựa cầm trường kiếm"
            legacy_png = _make_legacy_v1_png(legacy_vn_prompt, legacy_vn_prompt)
            legacy_sha = hashlib.sha256(legacy_png).hexdigest()

            r_import = client.post(
                "/api/projects/p_uni/assets/import",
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

            # Approve & export legacy asset BEFORE replay to verify old manifest & PNG hashes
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

            # Replay with NO English override ({}) MUST SUCCEED and dispatch exact Vietnamese prompt verbatim!
            calls_before_replay = len(fake_worker.requests)
            r_replay = client.post(f"/api/assets/{legacy_id}/replay", json={})
            self.assertEqual(r_replay.status_code, 202)
            done_replay = self._wait_job(client, r_replay.json()["job_id"])
            self.assertEqual(done_replay["status"], "succeeded", done_replay.get("error_message"))
            self.assertEqual(len(fake_worker.requests), calls_before_replay + 1)
            self.assertEqual(fake_worker.requests[-1]["body"]["prompt"], legacy_vn_prompt)

            # Original legacy PNG blob, parsed provenance, DB metadata, AND old export manifest JSON + PNG hashes remain untouched
            blob_after = client.get(f"/api/assets/{legacy_id}/blob").content
            self.assertEqual(hashlib.sha256(blob_after).hexdigest(), legacy_sha)
            parsed_legacy = read_png_provenance(blob_after)
            self.assertIsNotNone(parsed_legacy)
            self.assertEqual(parsed_legacy["effective_prompts"]["prompt_sent"], legacy_vn_prompt)
            assets_list = client.get("/api/projects/p_uni/assets").json()["assets"]
            orig_row = next(a for a in assets_list if a["asset_id"] == legacy_id)
            self.assertEqual(orig_row["prompt_raw"], legacy_vn_prompt)
            manifest_after = client.get(f"/api/exports/{legacy_export_id}/manifest").content
            png_export_after = client.get(f"/api/exports/{legacy_export_id}/png").content
            self.assertEqual(hashlib.sha256(manifest_after).hexdigest(), manifest_sha_before)
            self.assertEqual(hashlib.sha256(png_export_after).hexdigest(), png_export_sha_before)
            manifest_json_after = json.loads(manifest_after.decode("utf-8"))
            self.assertEqual(manifest_json_after["provenance"]["prompt_raw"], legacy_vn_prompt)

    def test_batch_d4_benchmark_dispatches_english_defaults_and_enforces_safety_bounds(self) -> None:
        sample_png = _make_rgba_png((128, 128))
        with tempfile.TemporaryDirectory() as tmp, _FakeWorkerServer(sample_png) as fake_worker:
            with patch("workers.benchmark_d4_pilot.D4_BENCHMARK_CASES", D4_BENCHMARK_CASES[:1]):
                run_d4_benchmark(
                    worker_url=fake_worker.url,
                    out_dir=Path(tmp) / "ok",
                    seed=42,
                    target_cell_px=64,
                )
            self.assertEqual(len(fake_worker.requests), 3)
            for req in fake_worker.requests:
                self.assertTrue(req["body"]["prompt"].isascii())
                self.assertTrue(req["body"].get("negative_prompt", "").isascii())

            # Ordinary safety check (NUL byte) blocks BEFORE worker dispatch
            calls_before = len(fake_worker.requests)
            bad_cases = [
                {
                    "style": "cel_shading",
                    "label": "NUL safety case",
                    "prompt": "hero\x00bad",
                    "inpaint_prompt": "golden emblem",
                    "pose_action": "attack",
                }
            ]
            with patch("workers.benchmark_d4_pilot.D4_BENCHMARK_CASES", bad_cases):
                with self.assertRaises(ValueError):
                    run_d4_benchmark(
                        worker_url=fake_worker.url,
                        out_dir=Path(tmp) / "bad",
                        seed=42,
                        target_cell_px=64,
                    )
            self.assertEqual(len(fake_worker.requests), calls_before)


if __name__ == "__main__":
    unittest.main()

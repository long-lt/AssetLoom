"""Tests for configurable local automatic English prompt translation, fail-open fallback,
syntax/name protection, provider payload inspection, and replay double-translation avoidance.

All translation tests use fake local loopback HTTP servers or fake adapters;
no live external or local LLM translation is invoked or claimed.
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
from PIL import Image

from backend.app import create_app
from backend.hardware_advisor import HardwareProfile
from backend.image_ops import read_png_provenance
from backend.prompt_translator import (
    LocalHttpPromptTranslator,
    translate_model_prompts,
)
from workers.gpu_worker import ComfyUILocalEngine, DiffusersEngine


def _make_rgba_png(size: tuple[int, int] = (64, 64)) -> bytes:
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    for y in range(8, size[1] - 8):
        for x in range(16, size[0] - 16):
            im.putpixel((x, y), (40, 120, 200, 255))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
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


class _FakeLocalTranslatorServer:
    """In-process fake loopback HTTP translator supporting /translate, /v1/chat/completions, /api/generate."""

    def __init__(self, *, delay_s: float = 0.0, drop_placeholders: bool = False) -> None:
        self.delay_s = delay_s
        self.drop_placeholders = drop_placeholders
        self.calls: list[dict] = []
        outer = self

        def _translate(text: str) -> str:
            if outer.drop_placeholders:
                return "translated without tokens"
            out = text
            replacements = [
                ("Tướng quân", "General"),
                ("cầm kiếm", "holding a sword"),
                ("mặc giáp đồng", "wearing bronze armor"),
                ("giáp đồng", "bronze armor"),
                ("trên nền trắng", "on pure white background"),
                ("mờ nhòe", "blurry"),
                ("mất chân", "cropped feet"),
                ("chữ ký", "signature"),
                ("手持长剑的将军", "general holding a long sword"),
                ("模糊", "blurry"),
                ("水印", "watermark"),
            ]
            for src, dst in replacements:
                out = out.replace(src, dst)
            return out

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                outer.calls.append({"path": self.path, "body": body})
                if outer.delay_s > 0:
                    time.sleep(outer.delay_s)

                if self.path == "/v1/chat/completions":
                    user_msg = body["messages"][-1]["content"]
                    resp = {"choices": [{"message": {"content": _translate(user_msg)}}]}
                elif self.path == "/api/generate":
                    raw_prompt = body["prompt"].split("\n", 1)[-1]
                    resp = {"response": _translate(raw_prompt)}
                else:
                    resp = {"translated_text": _translate(body.get("text", ""))}

                data = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                    return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_FakeLocalTranslatorServer":
        self._thread.start()
        return self

    def __exit__(self, *args) -> None:
        self._server.shutdown()
        self._server.server_close()


class _FakeComfyServer:
    def __init__(self, output_png: bytes) -> None:
        self.output_png = output_png
        self.clip_payloads: list[dict] = []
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
                        {"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["test_sdxl.safetensors"]]}}}}
                    )
                    return
                if self.path.startswith("/history/"):
                    pid = self.path.split("/history/", 1)[1]
                    self._send_json(
                        {pid: {"outputs": {"7": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}}}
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
                    wf = json.loads(raw.decode("utf-8")).get("prompt", {})
                    clips = {
                        nid: node["inputs"]["text"]
                        for nid, node in wf.items()
                        if node.get("class_type") == "CLIPTextEncode"
                    }
                    outer.clip_payloads.append(clips)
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
                        "workflow_version": "fake_concept_v1",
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
        self.seed = 0

    def manual_seed(self, seed: int) -> "_FakeTorchGenerator":
        self.seed = int(seed)
        return self


def _build_fake_torch() -> types.ModuleType:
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


class PromptTranslatorUnitTests(unittest.TestCase):
    def test_refuses_non_loopback_translator_url(self) -> None:
        with self.assertRaises(ValueError):
            LocalHttpPromptTranslator("https://api.external-vendor.example/v1/chat/completions")

    def test_english_prompts_left_unchanged_with_zero_translator_calls(self) -> None:
        with _FakeLocalTranslatorServer() as srv:
            adapter = LocalHttpPromptTranslator(f"{srv.base_url}/translate")
            p = "full-body 2D sprite of General Lý Thường Kiệt in bronze armor <lora:svhk:0.8>"
            neg = "blurry, lowres, cropped feet, watermark"
            eff_p, eff_n, meta = translate_model_prompts(
                prompt=p,
                negative_prompt=neg,
                translator=adapter,
            )
            self.assertEqual(eff_p, p)
            self.assertEqual(eff_n, neg)
            self.assertFalse(meta["applied"])
            self.assertEqual(meta["prompt_status"], "unchanged_english")
            self.assertEqual(meta["negative_prompt_status"], "unchanged_english")
            self.assertEqual(len(srv.calls), 0)

    def test_translates_and_protects_names_and_prompt_syntax_across_protocols(self) -> None:
        raw_p = (
            "Tướng quân Lý Thường Kiệt cầm kiếm (giáp đồng:1.25) "
            "<lora:svhk_v2:0.8> #d97706 BREAK embedding:clean_outline"
        )
        raw_n = "mờ nhòe, mất chân, embedding:bad_hands"
        with _FakeLocalTranslatorServer() as srv:
            for path in ("/translate", "/v1/chat/completions", "/api/generate"):
                adapter = LocalHttpPromptTranslator(f"{srv.base_url}{path}")
                eff_p, eff_n, meta = translate_model_prompts(
                    prompt=raw_p,
                    negative_prompt=raw_n,
                    translator=adapter,
                )
                self.assertTrue(meta["applied"])
                self.assertEqual(meta["prompt_status"], "translated")
                self.assertEqual(meta["negative_prompt_status"], "translated")
                # Protected name & syntax must survive verbatim
                self.assertIn("Lý Thường Kiệt", eff_p)
                self.assertIn("(bronze armor:1.25)", eff_p)
                self.assertIn("<lora:svhk_v2:0.8>", eff_p)
                self.assertIn("#d97706", eff_p)
                self.assertIn("BREAK", eff_p)
                self.assertIn("embedding:clean_outline", eff_p)
                self.assertIn("General", eff_p)
                self.assertIn("holding a sword", eff_p)
                self.assertIn("blurry", eff_n)
                self.assertIn("cropped feet", eff_n)
                self.assertIn("embedding:bad_hands", eff_n)

    def test_fail_open_on_no_translator_timeout_and_corrupted_placeholder(self) -> None:
        raw_p = "Tướng quân Lý Thường Kiệt cầm kiếm <lora:svhk:0.8>"
        raw_n = "mờ nhòe, mất chân"

        # 1. No translator configured -> fail-open, original text returned
        eff_p, eff_n, meta = translate_model_prompts(prompt=raw_p, negative_prompt=raw_n, translator=None)
        self.assertEqual(eff_p, raw_p)
        self.assertEqual(eff_n, raw_n)
        self.assertFalse(meta["applied"])
        self.assertEqual(meta["prompt_status"], "fallback_no_translator")

        # 2. Timeout -> fail-open, original text returned, does not raise
        with _FakeLocalTranslatorServer(delay_s=0.5) as slow_srv:
            slow_adapter = LocalHttpPromptTranslator(f"{slow_srv.base_url}/translate", timeout_s=0.1)
            eff_p, eff_n, meta = translate_model_prompts(
                prompt=raw_p,
                negative_prompt=raw_n,
                translator=slow_adapter,
            )
            self.assertEqual(eff_p, raw_p)
            self.assertEqual(eff_n, raw_n)
            self.assertEqual(meta["prompt_status"], "fallback_timeout")
            self.assertEqual(meta["negative_prompt_status"], "fallback_timeout")

        # 3. Corrupted/dropped placeholder -> fail-open back to original text
        with _FakeLocalTranslatorServer(drop_placeholders=True) as bad_srv:
            bad_adapter = LocalHttpPromptTranslator(f"{bad_srv.base_url}/translate")
            eff_p, _, meta = translate_model_prompts(
                prompt=raw_p,
                negative_prompt="",
                translator=bad_adapter,
            )
            self.assertEqual(eff_p, raw_p)
            self.assertEqual(meta["prompt_status"], "fallback_error")


class ProviderAndReplayTranslationTests(unittest.TestCase):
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

    def test_comfyui_and_diffusers_receive_translated_english_and_preserve_raw(self) -> None:
        sample_png = _make_rgba_png()
        vn_prompt = "Tướng quân Lý Thường Kiệt cầm kiếm <lora:svhk:0.8>"
        vn_neg = "mờ nhòe, mất chân"

        with _FakeLocalTranslatorServer() as trans_srv, _FakeComfyServer(sample_png) as comfy_srv:
            adapter = LocalHttpPromptTranslator(f"{trans_srv.base_url}/translate")

            # Fake ComfyUI
            comfy_engine = ComfyUILocalEngine(
                _fake_hw(), comfyui_url=comfy_srv.url, prompt_translator=adapter
            )
            c_res = comfy_engine.generate_concept(prompt=vn_prompt, negative_prompt=vn_neg, seed=10, steps=4)
            self.assertEqual(c_res["prompt_raw"], vn_prompt)
            self.assertEqual(c_res["negative_prompt_raw"], vn_neg)
            self.assertTrue(c_res["prompt_translation"]["applied"])
            sent_pos = comfy_srv.clip_payloads[-1]["2"]
            sent_neg = comfy_srv.clip_payloads[-1]["3"]
            self.assertIn("General Lý Thường Kiệt holding a sword <lora:svhk:0.8>", sent_pos)
            self.assertEqual(sent_neg, "blurry, cropped feet")

            # Fake Diffusers
            diff_calls: list[dict] = []

            class _FakePipe:
                def __call__(self, **kwargs):
                    diff_calls.append(kwargs)
                    return types.SimpleNamespace(images=[Image.new("RGB", (64, 64), (80, 120, 160))])

            diff_engine = DiffusersEngine(_fake_hw(), prompt_translator=adapter)
            with patch.dict(sys.modules, {"torch": _build_fake_torch()}), patch.object(
                diff_engine, "_load_pipeline", return_value=(_FakePipe(), 0.01)
            ):
                d_res = diff_engine.generate_concept(
                    prompt=vn_prompt, negative_prompt=vn_neg, seed=11, width=64, height=64, steps=4
                )
            self.assertEqual(d_res["prompt_raw"], vn_prompt)
            self.assertEqual(d_res["negative_prompt_raw"], vn_neg)
            self.assertIn("General Lý Thường Kiệt holding a sword <lora:svhk:0.8>", diff_calls[0]["prompt"])
            self.assertEqual(diff_calls[0]["negative_prompt"], "blurry, cropped feet")

    def test_backend_translates_once_avoids_double_translation_on_replay_and_fails_open_on_timeout(self) -> None:
        sample_png = _make_rgba_png()
        vn_prompt = "Tướng quân Lý Thường Kiệt cầm kiếm mặc giáp đồng <lora:svhk:0.8>"
        vn_neg = "mờ nhòe, mất chân, chữ ký"

        with tempfile.TemporaryDirectory() as tmp, _FakeWorkerServer(sample_png) as fake_worker, _FakeLocalTranslatorServer() as trans_srv:
            adapter = LocalHttpPromptTranslator(f"{trans_srv.base_url}/translate")
            app = create_app(
                data_dir=Path(tmp) / "data",
                gpu_worker_url=fake_worker.url,
                prompt_translator=adapter,
            )
            client = TestClient(app)
            self.assertEqual(
                client.post(
                    "/api/projects",
                    json={
                        "project_id": "p_tr",
                        "name": "Translation Test",
                        "style_guide_id": "painterly_v1",
                        "style_keywords": "",
                        "cell_size": 256,
                    },
                ).status_code,
                201,
            )

            # 1. Create with Vietnamese prompt & negative_prompt -> translated once, raw preserved
            r_job = client.post(
                "/api/projects/p_tr/jobs",
                json={"job_type": "concept", "prompt": vn_prompt, "negative_prompt": vn_neg, "seed": 55},
            )
            self.assertEqual(r_job.status_code, 202)
            done = self._wait_job(client, r_job.json()["job_id"])
            self.assertEqual(done["status"], "succeeded", done.get("error_message"))
            self.assertEqual(len(trans_srv.calls), 2)  # 1 positive + 1 negative

            sent_body = fake_worker.requests[-1]["body"]
            self.assertIn("General Lý Thường Kiệt holding a sword wearing bronze armor <lora:svhk:0.8>", sent_body["prompt"])
            self.assertEqual(sent_body["negative_prompt"], "blurry, cropped feet, signature")
            self.assertTrue(sent_body["skip_translation"])

            asset_id = done["result_asset_id"]
            assets = client.get("/api/projects/p_tr/assets").json()["assets"]
            created = next(a for a in assets if a["asset_id"] == asset_id)
            self.assertEqual(created["prompt_raw"], vn_prompt)
            self.assertEqual(created["prompt_sent"], sent_body["prompt"])
            self.assertEqual(created["generation_params"]["negative_prompt_raw"], vn_neg)
            self.assertEqual(created["generation_params"]["negative_prompt"], "blurry, cropped feet, signature")
            self.assertTrue(created["generation_params"]["prompt_translation"]["applied"])

            # 2. Approve & export -> record manifest & PNG SHA-256
            approved = client.post(f"/api/assets/{asset_id}/approve").json()
            exp = client.post(f"/api/assets/{approved['asset_id']}/export", json={}).json()
            exp_id = exp["export_id"]
            manifest_before = client.get(f"/api/exports/{exp_id}/manifest").content
            png_before = client.get(f"/api/exports/{exp_id}/png").content
            manifest_sha_before = hashlib.sha256(manifest_before).hexdigest()
            png_sha_before = hashlib.sha256(png_before).hexdigest()
            parsed_png = read_png_provenance(png_before)
            self.assertIsNotNone(parsed_png)
            self.assertEqual(parsed_png["effective_prompts"]["prompt_raw"], vn_prompt)
            self.assertEqual(parsed_png["effective_prompts"]["prompt_sent"], sent_body["prompt"])

            # 3. Replay without override -> MUST NOT double-translate (0 additional translator calls)
            trans_calls_before_replay = len(trans_srv.calls)
            r_replay = client.post(f"/api/assets/{asset_id}/replay", json={})
            self.assertEqual(r_replay.status_code, 202)
            done_replay = self._wait_job(client, r_replay.json()["job_id"])
            self.assertEqual(done_replay["status"], "succeeded", done_replay.get("error_message"))
            self.assertEqual(len(trans_srv.calls), trans_calls_before_replay)
            self.assertEqual(fake_worker.requests[-1]["body"]["prompt"], sent_body["prompt"])
            self.assertEqual(fake_worker.requests[-1]["body"]["negative_prompt"], "blurry, cropped feet, signature")

            # Old export manifest JSON & PNG hashes remain bit-identical
            self.assertEqual(
                hashlib.sha256(client.get(f"/api/exports/{exp_id}/manifest").content).hexdigest(),
                manifest_sha_before,
            )
            self.assertEqual(
                hashlib.sha256(client.get(f"/api/exports/{exp_id}/png").content).hexdigest(),
                png_sha_before,
            )

        # 4. Timeout fail-open in backend: job MUST NOT be blocked and original text is sent
        with tempfile.TemporaryDirectory() as tmp2, _FakeWorkerServer(sample_png) as fake_worker2, _FakeLocalTranslatorServer(delay_s=0.5) as slow_srv:
            slow_adapter = LocalHttpPromptTranslator(f"{slow_srv.base_url}/translate", timeout_s=0.1)
            app2 = create_app(
                data_dir=Path(tmp2) / "data",
                gpu_worker_url=fake_worker2.url,
                prompt_translator=slow_adapter,
            )
            client2 = TestClient(app2)
            client2.post(
                "/api/projects",
                json={
                    "project_id": "p_to",
                    "name": "Timeout Fail-Open",
                    "style_guide_id": "painterly_v1",
                    "style_keywords": "",
                    "cell_size": 256,
                },
            )
            r_to = client2.post(
                "/api/projects/p_to/jobs",
                json={"job_type": "concept", "prompt": vn_prompt, "negative_prompt": vn_neg, "seed": 99},
            )
            self.assertEqual(r_to.status_code, 202)
            done_to = self._wait_job(client2, r_to.json()["job_id"])
            self.assertEqual(done_to["status"], "succeeded", done_to.get("error_message"))
            self.assertEqual(fake_worker2.requests[-1]["body"]["prompt"], vn_prompt)
            self.assertEqual(fake_worker2.requests[-1]["body"]["negative_prompt"], vn_neg)
            assets2 = client2.get("/api/projects/p_to/assets").json()["assets"]
            row2 = next(a for a in assets2 if a["asset_id"] == done_to["result_asset_id"])
            self.assertEqual(row2["generation_params"]["prompt_translation"]["prompt_status"], "fallback_timeout")


if __name__ == "__main__":
    unittest.main()

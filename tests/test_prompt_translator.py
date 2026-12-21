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
import os
from pathlib import Path
import socket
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
    TranslatorError,
    translate_model_prompts,
)
from backend.storage import AssetLoomStore
from workers.gpu_worker import (
    ACTION_POSE_DESCRIPTORS,
    ComfyUILocalEngine,
    DiffusersEngine,
    build_action_pose_prompt,
)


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

    def __init__(
        self,
        *,
        delay_s: float = 0.0,
        drop_placeholders: bool = False,
        custom_fn=None,
        redirect_to: str | None = None,
        redirect_code: int = 302,
        pad_bytes: int = 0,
    ) -> None:
        self.delay_s = delay_s
        self.drop_placeholders = drop_placeholders
        self.custom_fn = custom_fn
        self.redirect_to = redirect_to
        self.redirect_code = redirect_code
        self.pad_bytes = pad_bytes
        self.calls: list[dict] = []
        self.redirect_target_hits: int = 0
        outer = self

        def _translate(text: str) -> str:
            if outer.custom_fn is not None:
                return outer.custom_fn(text)
            if outer.drop_placeholders:
                return "translated without tokens"
            out = text
            replacements = [
                ("Tướng quân", "General"),
                ("Chiến binh", "Warrior"),
                ("Hiệp sĩ", "Knight"),
                ("cầm kiếm", "holding a sword"),
                ("mặc giáp đồng", "wearing bronze armor"),
                ("giáp đồng", "bronze armor"),
                ("trên nền trắng", "on pure white background"),
                ("nền trắng", "white background"),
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

            def do_GET(self) -> None:
                if self.path == "/redirected":
                    outer.redirect_target_hits += 1
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"translated_text":"redirected"}')

            def do_POST(self) -> None:
                if self.path == "/redirected":
                    outer.redirect_target_hits += 1
                    data = b'{"translated_text":"redirected"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                outer.calls.append({"path": self.path, "body": body})
                if outer.redirect_to is not None:
                    self.send_response(outer.redirect_code)
                    self.send_header("Location", outer.redirect_to)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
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
                if outer.pad_bytes > 0:
                    resp["padding"] = "x" * outer.pad_bytes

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
                resp_obj = {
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
                if self.path == "/generate/pose":
                    pose_pos, pose_neg = build_action_pose_prompt(
                        str(body.get("action") or "attack"),
                        str(body.get("prompt") or ""),
                        str(body.get("negative_prompt") or ""),
                        apply_pose_prompt=bool(body.get("apply_pose_prompt", True)),
                        apply_pose_negative=bool(body.get("apply_pose_negative", True)),
                    )
                    resp_obj["pose_prompt_used"] = pose_pos
                    resp_obj["negative_prompt"] = pose_neg
                    resp_obj["workflow_version"] = "fake_pose_v2"
                self._send_json(resp_obj)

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

    def test_refuses_redirects_ignores_proxies_and_rejects_non_loopback_dns(self) -> None:
        raw_p = "Tướng quân cầm kiếm"

        # 1. HTTP redirect (302 / 307) must be refused and never followed
        with _FakeLocalTranslatorServer() as target_srv:
            for code in (302, 307):
                with _FakeLocalTranslatorServer(
                    redirect_to=f"{target_srv.base_url}/redirected",
                    redirect_code=code,
                ) as redir_srv:
                    adapter = LocalHttpPromptTranslator(f"{redir_srv.base_url}/translate")
                    with self.assertRaises(TranslatorError):
                        adapter.translate_to_english(raw_p)
                    eff_p, _, meta = translate_model_prompts(
                        prompt=raw_p, negative_prompt="", translator=adapter
                    )
                    self.assertEqual(eff_p, raw_p)
                    self.assertEqual(meta["prompt_status"], "fallback_error")
            self.assertEqual(target_srv.redirect_target_hits, 0)

        # 2. HTTP_PROXY / HTTPS_PROXY / ALL_PROXY must be ignored completely
        proxy_hits: list[str] = []

        class _ProxySpyHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:
                return

            def do_POST(self) -> None:
                proxy_hits.append(self.path)
                self.send_response(500)
                self.end_headers()

            def do_GET(self) -> None:
                proxy_hits.append(self.path)
                self.send_response(500)
                self.end_headers()

        proxy_srv = ThreadingHTTPServer(("127.0.0.1", 0), _ProxySpyHandler)
        proxy_url = f"http://127.0.0.1:{proxy_srv.server_port}"
        proxy_thread = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
        proxy_thread.start()
        try:
            with _FakeLocalTranslatorServer() as srv, patch.dict(
                os.environ,
                {
                    "HTTP_PROXY": proxy_url,
                    "http_proxy": proxy_url,
                    "HTTPS_PROXY": proxy_url,
                    "https_proxy": proxy_url,
                    "ALL_PROXY": proxy_url,
                    "all_proxy": proxy_url,
                },
                clear=False,
            ):
                adapter = LocalHttpPromptTranslator(f"{srv.base_url}/translate")
                eff_p, _, meta = translate_model_prompts(
                    prompt=raw_p, negative_prompt="", translator=adapter
                )
                self.assertEqual(eff_p, "General holding a sword")
                self.assertTrue(meta["prompt_translated"])
                self.assertEqual(proxy_hits, [])
        finally:
            proxy_srv.shutdown()
            proxy_srv.server_close()

        # 3. Non-loopback DNS resolution for localhost must be refused (fail-open)
        fake_addrinfo = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("203.0.113.10", 8080))]
        adapter_local = LocalHttpPromptTranslator("http://localhost:8080/translate")
        with patch("backend.prompt_translator.socket.getaddrinfo", return_value=fake_addrinfo):
            eff_p, _, meta = translate_model_prompts(
                prompt=raw_p, negative_prompt="", translator=adapter_local
            )
            self.assertEqual(eff_p, raw_p)
            self.assertEqual(meta["prompt_status"], "fallback_error")

    def test_bounds_total_time_and_response_size_across_fields_and_weighted_groups(self) -> None:
        raw_p = "Tướng quân (giáp đồng:1.2) (cầm kiếm:1.1) (nền trắng:1.3)"
        raw_n = "(mờ nhòe:1.2) (mất chân:1.1) chữ ký"

        # 1. Total time budget across both fields and all weighted groups
        with _FakeLocalTranslatorServer(delay_s=0.07) as slow_srv:
            adapter = LocalHttpPromptTranslator(f"{slow_srv.base_url}/translate", timeout_s=0.16)
            t0 = time.monotonic()
            eff_p, eff_n, meta = translate_model_prompts(
                prompt=raw_p,
                negative_prompt=raw_n,
                translator=adapter,
            )
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.45)
            self.assertEqual(eff_p, raw_p)
            self.assertEqual(eff_n, raw_n)
            self.assertEqual(meta["prompt_status"], "fallback_timeout")
            self.assertEqual(meta["negative_prompt_status"], "fallback_timeout")
            self.assertLess(len(slow_srv.calls), 6)

        # 2. Single oversized response fails open
        with _FakeLocalTranslatorServer(pad_bytes=2048) as big_srv:
            adapter = LocalHttpPromptTranslator(
                f"{big_srv.base_url}/translate", max_response_bytes=512
            )
            eff_p, _, meta = translate_model_prompts(
                prompt="Tướng quân cầm kiếm", negative_prompt="", translator=adapter
            )
            self.assertEqual(eff_p, "Tướng quân cầm kiếm")
            self.assertEqual(meta["prompt_status"], "fallback_error")

        # 3. Cumulative response size across weighted groups & both fields fails open
        with _FakeLocalTranslatorServer(pad_bytes=160) as cum_srv:
            adapter = LocalHttpPromptTranslator(
                f"{cum_srv.base_url}/translate", max_response_bytes=360
            )
            eff_p, eff_n, meta = translate_model_prompts(
                prompt=raw_p,
                negative_prompt=raw_n,
                translator=adapter,
            )
            self.assertEqual(eff_p, raw_p)
            self.assertEqual(eff_n, raw_n)
            self.assertEqual(meta["prompt_status"], "fallback_error")
            self.assertEqual(meta["negative_prompt_status"], "fallback_error")

    def test_rejects_malformed_duplicate_and_fabricated_placeholders(self) -> None:
        raw_p = "Tướng quân Lý Thường Kiệt cầm kiếm <lora:svhk:0.8>"
        bad_responses = [
            "General __ALTOK0__ __ALTOK0__ holding a sword __ALTOK1__",  # duplicate
            "General __ALTOK0_ holding a sword __ALTOK1__",  # malformed trailing underscore
            "General _ALTOK0__ holding a sword __ALTOK1__",  # malformed leading underscore
            "General __altok0__ holding a sword __ALTOK1__",  # lowercased
            "General __ALTOK 0__ holding a sword __ALTOK1__",  # space inserted
            "General __ALTOK0__ holding a sword __ALTOK1__ __ALTOK99__",  # fabricated
            "General __ALTOK0__ holding a sword __ALTOK1__ __ALWGT0__",  # unexpected weight placeholder
        ]
        for bad_out in bad_responses:
            with _FakeLocalTranslatorServer(custom_fn=lambda _t, o=bad_out: o) as srv:
                adapter = LocalHttpPromptTranslator(f"{srv.base_url}/translate")
                eff_p, _, meta = translate_model_prompts(
                    prompt=raw_p, negative_prompt="", translator=adapter
                )
                self.assertEqual(eff_p, raw_p, f"Expected fallback for {bad_out!r}")
                self.assertFalse(meta["prompt_translated"])
                self.assertEqual(meta["prompt_status"], "fallback_error")

        # Also test duplicate/malformed weighted group placeholder in outer translation
        raw_weighted = "Tướng quân (giáp đồng:1.2) cầm kiếm"
        with _FakeLocalTranslatorServer(
            custom_fn=lambda t: "General __ALWGT0__ __ALWGT0__ holding a sword"
            if "__ALWGT0__" in t
            else "bronze armor"
        ) as srv:
            adapter = LocalHttpPromptTranslator(f"{srv.base_url}/translate")
            eff_p, _, meta = translate_model_prompts(
                prompt=raw_weighted, negative_prompt="", translator=adapter
            )
            self.assertEqual(eff_p, raw_weighted)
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

    def test_replay_uses_explicit_translation_metadata_and_independent_field_overrides(self) -> None:
        sample_png = _make_rgba_png()
        vn_prompt = "Tướng quân Lý Thường Kiệt cầm kiếm"
        vn_neg = "mờ nhòe, mất chân"

        with tempfile.TemporaryDirectory() as tmp, _FakeWorkerServer(sample_png) as fake_worker, _FakeLocalTranslatorServer() as trans_srv:
            data_dir = Path(tmp) / "data"

            # 1. Create asset WITHOUT translator, with style_keywords so prompt_sent != prompt_raw
            app_no_trans = create_app(
                data_dir=data_dir,
                gpu_worker_url=fake_worker.url,
                prompt_translator=None,
            )
            client_no_trans = TestClient(app_no_trans)
            self.assertEqual(
                client_no_trans.post(
                    "/api/projects",
                    json={
                        "project_id": "p_rep",
                        "name": "Replay Metadata Test",
                        "style_guide_id": "painterly_v1",
                        "style_keywords": "2D sprite art",
                        "cell_size": 256,
                    },
                ).status_code,
                201,
            )
            r0 = client_no_trans.post(
                "/api/projects/p_rep/jobs",
                json={"job_type": "concept", "prompt": vn_prompt, "negative_prompt": vn_neg, "seed": 11},
            )
            self.assertEqual(r0.status_code, 202)
            done0 = self._wait_job(client_no_trans, r0.json()["job_id"])
            self.assertEqual(done0["status"], "succeeded", done0.get("error_message"))
            untranslated_asset_id = done0["result_asset_id"]

            # 2. Replay on app WITH translator: must NOT skip due to prompt_sent != prompt_raw
            adapter = LocalHttpPromptTranslator(f"{trans_srv.base_url}/translate")
            app_trans = create_app(
                data_dir=data_dir,
                gpu_worker_url=fake_worker.url,
                prompt_translator=adapter,
            )
            client = TestClient(app_trans)
            r_rep1 = client.post(f"/api/assets/{untranslated_asset_id}/replay", json={})
            self.assertEqual(r_rep1.status_code, 202)
            done_rep1 = self._wait_job(client, r_rep1.json()["job_id"])
            self.assertEqual(done_rep1["status"], "succeeded", done_rep1.get("error_message"))
            self.assertEqual(len(trans_srv.calls), 2)
            translated_asset_id = done_rep1["result_asset_id"]

            sent1 = fake_worker.requests[-1]["body"]
            self.assertEqual(sent1["prompt"], "General Lý Thường Kiệt holding a sword, 2D sprite art")
            self.assertEqual(sent1["prompt"].count("2D sprite art"), 1)
            self.assertEqual(sent1["negative_prompt"], "blurry, cropped feet")

            assets = client.get("/api/projects/p_rep/assets").json()["assets"]
            tr_asset = next(a for a in assets if a["asset_id"] == translated_asset_id)
            self.assertEqual(tr_asset["prompt_raw"], vn_prompt)
            self.assertEqual(tr_asset["prompt_sent"], sent1["prompt"])
            self.assertEqual(tr_asset["generation_params"]["negative_prompt_raw"], vn_neg)
            self.assertEqual(tr_asset["generation_params"]["negative_prompt"], "blurry, cropped feet")

            # Export and verify distinct original vs effective provenance in PNG and manifest
            approved = client.post(f"/api/assets/{translated_asset_id}/approve").json()
            exp = client.post(f"/api/assets/{approved['asset_id']}/export", json={}).json()
            exp_id = exp["export_id"]
            png_prov = read_png_provenance(client.get(f"/api/exports/{exp_id}/png").content)
            manifest = client.get(f"/api/exports/{exp_id}/manifest").json()
            self.assertIsNotNone(png_prov)
            self.assertEqual(png_prov["original_prompts"]["prompt_raw"], vn_prompt)
            self.assertEqual(png_prov["original_prompts"]["negative_prompt_raw"], vn_neg)
            self.assertEqual(png_prov["effective_prompts"]["prompt_sent"], sent1["prompt"])
            self.assertEqual(png_prov["effective_prompts"]["negative_prompt"], "blurry, cropped feet")
            self.assertEqual(manifest["replay"]["original_prompts"], png_prov["original_prompts"])
            self.assertEqual(manifest["replay"]["effective_prompts"], png_prov["effective_prompts"])
            self.assertTrue(manifest["replay"]["prompt_translation"]["prompt_translated"])

            # 3. Override ONLY prompt -> translates only new prompt, keeps old translated neg & raw neg
            calls_before = len(trans_srv.calls)
            r_ovr_p = client.post(
                f"/api/assets/{translated_asset_id}/replay",
                json={"prompt_override": "Chiến binh cầm kiếm"},
            )
            self.assertEqual(r_ovr_p.status_code, 202)
            done_ovr_p = self._wait_job(client, r_ovr_p.json()["job_id"])
            self.assertEqual(done_ovr_p["status"], "succeeded", done_ovr_p.get("error_message"))
            self.assertEqual(len(trans_srv.calls) - calls_before, 1)
            ovr_p_asset_id = done_ovr_p["result_asset_id"]
            assets = client.get("/api/projects/p_rep/assets").json()["assets"]
            ovr_p_asset = next(a for a in assets if a["asset_id"] == ovr_p_asset_id)
            self.assertEqual(ovr_p_asset["prompt_raw"], "Chiến binh cầm kiếm")
            self.assertEqual(ovr_p_asset["prompt_sent"], "Warrior holding a sword, 2D sprite art")
            self.assertEqual(ovr_p_asset["generation_params"]["negative_prompt_raw"], vn_neg)
            self.assertEqual(ovr_p_asset["generation_params"]["negative_prompt"], "blurry, cropped feet")

            # 4. Override ONLY negative_prompt -> translates only new neg, keeps old translated prompt & raw prompt
            calls_before = len(trans_srv.calls)
            r_ovr_n = client.post(
                f"/api/assets/{translated_asset_id}/replay",
                json={"negative_prompt_override": "chữ ký"},
            )
            self.assertEqual(r_ovr_n.status_code, 202)
            done_ovr_n = self._wait_job(client, r_ovr_n.json()["job_id"])
            self.assertEqual(done_ovr_n["status"], "succeeded", done_ovr_n.get("error_message"))
            self.assertEqual(len(trans_srv.calls) - calls_before, 1)
            assets = client.get("/api/projects/p_rep/assets").json()["assets"]
            ovr_n_asset = next(a for a in assets if a["asset_id"] == done_ovr_n["result_asset_id"])
            self.assertEqual(ovr_n_asset["prompt_raw"], vn_prompt)
            self.assertEqual(ovr_n_asset["prompt_sent"], sent1["prompt"])
            self.assertEqual(ovr_n_asset["generation_params"]["negative_prompt_raw"], "chữ ký")
            self.assertEqual(ovr_n_asset["generation_params"]["negative_prompt"], "signature")

            # 5. Replay-of-replay with no overrides -> 0 translator calls
            calls_before = len(trans_srv.calls)
            r_rep2 = client.post(f"/api/assets/{ovr_p_asset_id}/replay", json={})
            self.assertEqual(r_rep2.status_code, 202)
            done_rep2 = self._wait_job(client, r_rep2.json()["job_id"])
            self.assertEqual(done_rep2["status"], "succeeded", done_rep2.get("error_message"))
            self.assertEqual(len(trans_srv.calls), calls_before)

    def test_pose_replay_adds_action_text_only_once_and_keeps_original_provenance_distinct(self) -> None:
        sample_png = _make_rgba_png()
        vn_prompt = "Tướng quân cầm kiếm"
        attack_pos_desc, attack_neg_desc = ACTION_POSE_DESCRIPTORS["attack"]

        # Direct idempotency check on build_action_pose_prompt
        once_pos, once_neg = build_action_pose_prompt("attack", "General holding a sword", "blurry")
        twice_pos, twice_neg = build_action_pose_prompt("attack", once_pos, once_neg)
        self.assertEqual(twice_pos, once_pos)
        self.assertEqual(twice_neg, once_neg)
        self.assertEqual(twice_pos.count(attack_pos_desc), 1)
        self.assertEqual(twice_neg.count(attack_neg_desc), 1)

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
                        "project_id": "p_pose",
                        "name": "Pose Replay Test",
                        "style_guide_id": "cel_shading_v1",
                        "style_keywords": "",
                        "cell_size": 256,
                    },
                ).status_code,
                201,
            )

            # Create and approve master concept
            r_m = client.post(
                "/api/projects/p_pose/jobs",
                json={"job_type": "concept", "prompt": "Vietnamese general in bronze armor", "seed": 1},
            )
            master_id = self._wait_job(client, r_m.json()["job_id"])["result_asset_id"]
            approved_master_id = client.post(f"/api/assets/{master_id}/approve").json()["asset_id"]

            # Create pose job with Vietnamese prompt & empty negative prompt
            r_pose = client.post(
                "/api/projects/p_pose/jobs",
                json={
                    "job_type": "pose",
                    "master_asset_id": approved_master_id,
                    "action": "attack",
                    "prompt": vn_prompt,
                    "negative_prompt": "",
                    "seed": 7,
                },
            )
            self.assertEqual(r_pose.status_code, 202)
            done_pose = self._wait_job(client, r_pose.json()["job_id"])
            self.assertEqual(done_pose["status"], "succeeded", done_pose.get("error_message"))
            pose_id = done_pose["result_asset_id"]
            assets = client.get("/api/projects/p_pose/assets").json()["assets"]
            pose_asset = next(a for a in assets if a["asset_id"] == pose_id)
            self.assertEqual(pose_asset["prompt_raw"], vn_prompt)
            self.assertEqual(pose_asset["prompt_sent"].count(attack_pos_desc), 1)
            self.assertEqual(pose_asset["generation_params"]["negative_prompt_raw"], "")
            self.assertEqual(pose_asset["generation_params"]["negative_prompt"].count(attack_neg_desc), 1)

            # 1. Replay pose with no overrides -> 0 translator calls, pose text still appears ONCE, raw stays distinct
            calls_before = len(trans_srv.calls)
            r_rp = client.post(f"/api/assets/{pose_id}/replay", json={})
            done_rp = self._wait_job(client, r_rp.json()["job_id"])
            self.assertEqual(done_rp["status"], "succeeded", done_rp.get("error_message"))
            self.assertEqual(len(trans_srv.calls), calls_before)
            assets = client.get("/api/projects/p_pose/assets").json()["assets"]
            rp_asset = next(a for a in assets if a["asset_id"] == done_rp["result_asset_id"])
            self.assertEqual(rp_asset["prompt_raw"], vn_prompt)
            self.assertEqual(rp_asset["prompt_sent"].count(attack_pos_desc), 1)
            self.assertEqual(rp_asset["generation_params"]["negative_prompt_raw"], "")
            self.assertEqual(rp_asset["generation_params"]["negative_prompt"].count(attack_neg_desc), 1)

            # 2. Replay pose with prompt_override only -> action text once on new prompt, once on old neg
            r_rp_p = client.post(
                f"/api/assets/{pose_id}/replay",
                json={"prompt_override": "Hiệp sĩ cầm kiếm"},
            )
            done_rp_p = self._wait_job(client, r_rp_p.json()["job_id"])
            self.assertEqual(done_rp_p["status"], "succeeded", done_rp_p.get("error_message"))
            assets = client.get("/api/projects/p_pose/assets").json()["assets"]
            rp_p_asset = next(a for a in assets if a["asset_id"] == done_rp_p["result_asset_id"])
            self.assertEqual(rp_p_asset["prompt_raw"], "Hiệp sĩ cầm kiếm")
            self.assertIn("Knight holding a sword", rp_p_asset["prompt_sent"])
            self.assertEqual(rp_p_asset["prompt_sent"].count(attack_pos_desc), 1)
            self.assertEqual(rp_p_asset["generation_params"]["negative_prompt_raw"], "")
            self.assertEqual(rp_p_asset["generation_params"]["negative_prompt"].count(attack_neg_desc), 1)

            # 3. Replay pose with negative_prompt_override only -> action text once on old prompt, once on new neg
            r_rp_n = client.post(
                f"/api/assets/{pose_id}/replay",
                json={"negative_prompt_override": "mờ nhòe"},
            )
            done_rp_n = self._wait_job(client, r_rp_n.json()["job_id"])
            self.assertEqual(done_rp_n["status"], "succeeded", done_rp_n.get("error_message"))
            assets = client.get("/api/projects/p_pose/assets").json()["assets"]
            rp_n_asset = next(a for a in assets if a["asset_id"] == done_rp_n["result_asset_id"])
            self.assertEqual(rp_n_asset["prompt_raw"], vn_prompt)
            self.assertEqual(rp_n_asset["prompt_sent"].count(attack_pos_desc), 1)
            self.assertEqual(rp_n_asset["generation_params"]["negative_prompt_raw"], "mờ nhòe")
            self.assertIn("blurry", rp_n_asset["generation_params"]["negative_prompt"])
            self.assertEqual(rp_n_asset["generation_params"]["negative_prompt"].count(attack_neg_desc), 1)

        # Direct ComfyUILocalEngine.generate_pose provenance separation check
        with _FakeLocalTranslatorServer() as trans_srv, _FakeComfyServer(sample_png) as comfy_srv:
            adapter = LocalHttpPromptTranslator(f"{trans_srv.base_url}/translate")
            comfy_engine = ComfyUILocalEngine(
                _fake_hw(), comfyui_url=comfy_srv.url, prompt_translator=adapter
            )
            p_res = comfy_engine.generate_pose(
                master_png=sample_png,
                action="attack",
                prompt=vn_prompt,
                negative_prompt="mờ nhòe",
                seed=12,
                steps=4,
            )
            self.assertEqual(p_res["prompt_raw"], vn_prompt)
            self.assertEqual(p_res["negative_prompt_raw"], "mờ nhòe")
            self.assertEqual(p_res["prompt_effective"], p_res["pose_prompt_used"])
            self.assertEqual(p_res["prompt_effective"].count(attack_pos_desc), 1)
            self.assertEqual(p_res["negative_prompt"].count(attack_neg_desc), 1)
            self.assertTrue(p_res["prompt_translation"]["applied"])

    def test_legacy_unwrapped_pose_replay_adds_action_once_and_preserves_old_files(self) -> None:
        sample_png = _make_rgba_png()
        attack_pos_desc, attack_neg_desc = ACTION_POSE_DESCRIPTORS["attack"]

        with tempfile.TemporaryDirectory() as tmp, _FakeWorkerServer(sample_png) as fake_worker:
            data_dir = Path(tmp) / "data"
            app = create_app(
                data_dir=data_dir,
                gpu_worker_url=fake_worker.url,
                prompt_translator=None,
            )
            client = TestClient(app)
            self.assertEqual(
                client.post(
                    "/api/projects",
                    json={
                        "project_id": "p_legacy_pose",
                        "name": "Legacy Pose Replay",
                        "style_guide_id": "cel_shading_v1",
                        "style_keywords": "",
                        "cell_size": 256,
                    },
                ).status_code,
                201,
            )
            r_m = client.post(
                "/api/projects/p_legacy_pose/jobs",
                json={"job_type": "concept", "prompt": "Vietnamese general in bronze armor", "seed": 1},
            )
            master_id = self._wait_job(client, r_m.json()["job_id"])["result_asset_id"]
            approved_master = client.post(f"/api/assets/{master_id}/approve").json()

            # Insert a legacy pose asset whose stored prompt_sent and negative_prompt lack the pose wrapper
            store = AssetLoomStore(data_dir)
            legacy_pose = store.create_asset_version(
                project_id="p_legacy_pose",
                character_id=approved_master.get("character_id"),
                kind="pose",
                png_bytes=sample_png,
                prompt_raw="Vietnamese general holding sword",
                prompt_sent="Vietnamese general holding sword",
                seed=21,
                provider="legacy_worker",
                model="test_sdxl.safetensors",
                parent_version_id=approved_master["asset_id"],
                action="attack",
                master_rev=approved_master["master_rev"],
                master_sha256=approved_master["master_sha256"],
                generation_params={"negative_prompt": "blurry, watermark", "steps": 12},
            )
            legacy_pose_id = legacy_pose["asset_id"]
            approved_legacy = client.post(f"/api/assets/{legacy_pose_id}/approve").json()
            exp = client.post(f"/api/assets/{approved_legacy['asset_id']}/export", json={}).json()
            exp_id = exp["export_id"]
            png_sha_before = hashlib.sha256(client.get(f"/api/exports/{exp_id}/png").content).hexdigest()
            manifest_sha_before = hashlib.sha256(client.get(f"/api/exports/{exp_id}/manifest").content).hexdigest()

            # 1. Replay legacy unwrapped pose without overrides -> worker applies action wrapper ONCE to both fields
            r_rep1 = client.post(f"/api/assets/{legacy_pose_id}/replay", json={})
            self.assertEqual(r_rep1.status_code, 202)
            done1 = self._wait_job(client, r_rep1.json()["job_id"])
            self.assertEqual(done1["status"], "succeeded", done1.get("error_message"))
            worker_req1 = fake_worker.requests[-1]["body"]
            self.assertTrue(worker_req1["apply_pose_prompt"])
            self.assertTrue(worker_req1["apply_pose_negative"])

            rep1_id = done1["result_asset_id"]
            assets = client.get("/api/projects/p_legacy_pose/assets").json()["assets"]
            rep1_asset = next(a for a in assets if a["asset_id"] == rep1_id)
            self.assertEqual(rep1_asset["prompt_raw"], "Vietnamese general holding sword")
            self.assertIn("Vietnamese general holding sword", rep1_asset["prompt_sent"])
            self.assertEqual(rep1_asset["prompt_sent"].count(attack_pos_desc), 1)
            self.assertEqual(rep1_asset["generation_params"]["negative_prompt_raw"], "blurry, watermark")
            self.assertIn("blurry, watermark", rep1_asset["generation_params"]["negative_prompt"])
            self.assertEqual(rep1_asset["generation_params"]["negative_prompt"].count(attack_neg_desc), 1)

            # 2. Replay again on the now-wrapped pose without overrides -> confirmed wrapped, NOT duplicated
            r_rep2 = client.post(f"/api/assets/{rep1_id}/replay", json={})
            self.assertEqual(r_rep2.status_code, 202)
            done2 = self._wait_job(client, r_rep2.json()["job_id"])
            self.assertEqual(done2["status"], "succeeded", done2.get("error_message"))
            worker_req2 = fake_worker.requests[-1]["body"]
            self.assertFalse(worker_req2["apply_pose_prompt"])
            self.assertFalse(worker_req2["apply_pose_negative"])

            rep2_id = done2["result_asset_id"]
            assets = client.get("/api/projects/p_legacy_pose/assets").json()["assets"]
            rep2_asset = next(a for a in assets if a["asset_id"] == rep2_id)
            self.assertEqual(rep2_asset["prompt_raw"], "Vietnamese general holding sword")
            self.assertEqual(rep2_asset["prompt_sent"], rep1_asset["prompt_sent"])
            self.assertEqual(rep2_asset["prompt_sent"].count(attack_pos_desc), 1)
            self.assertEqual(rep2_asset["generation_params"]["negative_prompt_raw"], "blurry, watermark")
            self.assertEqual(
                rep2_asset["generation_params"]["negative_prompt"],
                rep1_asset["generation_params"]["negative_prompt"],
            )
            self.assertEqual(rep2_asset["generation_params"]["negative_prompt"].count(attack_neg_desc), 1)

            # 3. Partially wrapped legacy pose (wrapped prompt, unwrapped negative) -> wraps only negative
            partial_pose = store.create_asset_version(
                project_id="p_legacy_pose",
                character_id=approved_master.get("character_id"),
                kind="pose",
                png_bytes=sample_png,
                prompt_raw="Vietnamese general holding sword",
                prompt_sent=rep1_asset["prompt_sent"],
                seed=22,
                provider="legacy_worker",
                model="test_sdxl.safetensors",
                parent_version_id=approved_master["asset_id"],
                action="attack",
                master_rev=approved_master["master_rev"],
                master_sha256=approved_master["master_sha256"],
                generation_params={"negative_prompt": "blurry", "steps": 12},
            )
            r_rep3 = client.post(f"/api/assets/{partial_pose['asset_id']}/replay", json={})
            self.assertEqual(r_rep3.status_code, 202)
            done3 = self._wait_job(client, r_rep3.json()["job_id"])
            self.assertEqual(done3["status"], "succeeded", done3.get("error_message"))
            worker_req3 = fake_worker.requests[-1]["body"]
            self.assertFalse(worker_req3["apply_pose_prompt"])
            self.assertTrue(worker_req3["apply_pose_negative"])
            assets = client.get("/api/projects/p_legacy_pose/assets").json()["assets"]
            rep3_asset = next(a for a in assets if a["asset_id"] == done3["result_asset_id"])
            self.assertEqual(rep3_asset["prompt_sent"].count(attack_pos_desc), 1)
            self.assertEqual(rep3_asset["generation_params"]["negative_prompt"].count(attack_neg_desc), 1)
            self.assertIn("blurry", rep3_asset["generation_params"]["negative_prompt"])

            # 4. Old exported legacy PNG and manifest JSON remain bit-identical
            self.assertEqual(
                hashlib.sha256(client.get(f"/api/exports/{exp_id}/png").content).hexdigest(),
                png_sha_before,
            )
            self.assertEqual(
                hashlib.sha256(client.get(f"/api/exports/{exp_id}/manifest").content).hexdigest(),
                manifest_sha_before,
            )


if __name__ == "__main__":
    unittest.main()

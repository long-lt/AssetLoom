"""Focused mocked tests for P0-4: local-only Diffusers, ControlNet, and IP-Adapter loads.

Verifies:
- Default behavior passes `local_files_only=True` to all Diffusers/ControlNet/IP-Adapter
  loaders (including `from_single_file` and the `variant="fp16"` retry path).
- Absent local weights fail clearly with an actionable RuntimeError naming local-only
  mode, the model ID, and `ASSETLOOM_ALLOW_MODEL_DOWNLOADS=1`.
- Explicit opt-in (`ASSETLOOM_ALLOW_MODEL_DOWNLOADS=1` or `allow_downloads=True`) passes
  `local_files_only=False`.
- No real downloads, GPU renders, or outbound network connections occur.
"""
from __future__ import annotations

import io
import os
from pathlib import Path
import socket
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import urllib.request

from PIL import Image

from backend.hardware_advisor import HardwareProfile
from workers.gpu_worker import DiffusersEngine, allow_model_downloads


def _make_hw() -> HardwareProfile:
    return HardwareProfile(
        os_name="Windows",
        os_version="11",
        arch="AMD64",
        cpu_name="Mock CPU",
        cpu_cores=8,
        ram_gb=32.0,
        free_disk_gb=100.0,
        backend="cuda",
        gpu_name="Mock RTX",
        vram_gb=12.0,
        is_unified_memory=False,
    )


def _make_png() -> bytes:
    im = Image.new("RGBA", (64, 64), (45, 95, 160, 255))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


class _FakeGenerator:
    def __init__(self, device: str = "cpu") -> None:
        self.device = device

    def manual_seed(self, seed: int) -> "_FakeGenerator":
        return self


class _FakeInferenceMode:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: object) -> bool:
        return False


class _FakePipe:
    def __init__(self, ip_adapter_calls: list[tuple[tuple, dict]], fail_ip_adapter: bool = False) -> None:
        self._ip_adapter_calls = ip_adapter_calls
        self._fail_ip_adapter = fail_ip_adapter
        self.scheduler = types.SimpleNamespace(config={})

    def to(self, _device: str) -> None:
        return None

    def enable_model_cpu_offload(self) -> None:
        return None

    def enable_vae_tiling(self) -> None:
        return None

    def enable_vae_slicing(self) -> None:
        return None

    def enable_attention_slicing(self) -> None:
        return None

    def load_ip_adapter(self, *args: object, **kwargs: object) -> None:
        self._ip_adapter_calls.append((args, kwargs))
        if self._fail_ip_adapter:
            raise OSError("adapter weights not in local cache")

    def set_ip_adapter_scale(self, _scale: float) -> None:
        return None

    def __call__(self, **_kwargs: object) -> types.SimpleNamespace:
        return types.SimpleNamespace(images=[Image.new("RGB", (64, 64), (80, 120, 200))])


def _build_fake_modules(
    *,
    t2i_fail_once_variant: bool = False,
    t2i_error: Exception | None = None,
    single_file_error: Exception | None = None,
    controlnet_error: Exception | None = None,
    ip_adapter_error: bool = False,
):
    calls: dict[str, list[tuple[tuple, dict]]] = {
        "t2i": [],
        "i2i": [],
        "inpaint": [],
        "single_file": [],
        "controlnet": [],
        "ip_adapter": [],
    }

    def _make_pipe() -> _FakePipe:
        return _FakePipe(calls["ip_adapter"], fail_ip_adapter=ip_adapter_error)

    class _FakeT2I:
        @classmethod
        def from_pretrained(cls, *args: object, **kwargs: object) -> _FakePipe:
            calls["t2i"].append((args, dict(kwargs)))
            if t2i_error is not None:
                raise t2i_error
            if t2i_fail_once_variant and "variant" in kwargs:
                raise OSError("no fp16 variant cached")
            return _make_pipe()

        @classmethod
        def from_single_file(cls, *args: object, **kwargs: object) -> _FakePipe:
            calls["single_file"].append((args, dict(kwargs)))
            if single_file_error is not None:
                raise single_file_error
            return _make_pipe()

    class _FakeI2I:
        @classmethod
        def from_pretrained(cls, *args: object, **kwargs: object) -> _FakePipe:
            calls["i2i"].append((args, dict(kwargs)))
            return _make_pipe()

    class _FakeInpaint:
        @classmethod
        def from_pretrained(cls, *args: object, **kwargs: object) -> _FakePipe:
            calls["inpaint"].append((args, dict(kwargs)))
            return _make_pipe()

    class _FakeControlNet:
        @classmethod
        def from_pretrained(cls, *args: object, **kwargs: object) -> object:
            calls["controlnet"].append((args, dict(kwargs)))
            if controlnet_error is not None:
                raise controlnet_error
            return object()

    fake_torch = types.SimpleNamespace(
        float32="fp32",
        float16="fp16",
        bfloat16="bf16",
        Generator=_FakeGenerator,
        inference_mode=_FakeInferenceMode,
        cuda=types.SimpleNamespace(
            is_available=lambda: False,
            reset_peak_memory_stats=lambda: None,
            empty_cache=lambda: None,
        ),
    )
    fake_diffusers = types.SimpleNamespace(
        AutoPipelineForText2Image=_FakeT2I,
        AutoPipelineForImage2Image=_FakeI2I,
        AutoPipelineForInpainting=_FakeInpaint,
        ControlNetModel=_FakeControlNet,
    )
    return fake_torch, fake_diffusers, calls


def _forbid_network(*_args: object, **_kwargs: object) -> None:
    raise AssertionError("Unexpected outbound network call during local-only test")


class TestDiffusersLocalOnly(unittest.TestCase):
    def test_allow_model_downloads_env_parsing(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(allow_model_downloads())
        for val in ("0", "false", "no", "off", ""):
            with patch.dict(os.environ, {"ASSETLOOM_ALLOW_MODEL_DOWNLOADS": val}, clear=True):
                self.assertFalse(allow_model_downloads())
        for val in ("1", "true", "TRUE", "yes", "on", " 1 "):
            with patch.dict(os.environ, {"ASSETLOOM_ALLOW_MODEL_DOWNLOADS": val}, clear=True):
                self.assertTrue(allow_model_downloads())

    def test_default_local_only_true_across_all_loaders_and_variant_retry(self) -> None:
        fake_torch, fake_diffusers, calls = _build_fake_modules(t2i_fail_once_variant=True)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "local_sdxl.safetensors"
            ckpt.write_bytes(b"fake_safetensors")

            with (
                patch.dict(os.environ, {}, clear=True),
                patch.dict(sys.modules, {"torch": fake_torch, "diffusers": fake_diffusers}),
                patch("workers.gpu_worker.check_ai_runtime", return_value={"runtime_ready": True, "missing": []}),
                patch.object(socket, "create_connection", _forbid_network),
                patch.object(urllib.request, "urlopen", _forbid_network),
            ):
                engine = DiffusersEngine(_make_hw())
                # 1. Concept with variant="fp16" failure -> retry also passes local_files_only=True
                plan = engine.resolve_plan("cel_shading", model_id="local/sdxl-test")
                plan["precision"] = "fp16"
                engine._load_pipeline("concept", plan)
                self.assertEqual(len(calls["t2i"]), 2)
                self.assertTrue(calls["t2i"][0][1]["local_files_only"])
                self.assertTrue(calls["t2i"][1][1]["local_files_only"])

                # 2. Single-file checkpoint load passes local_files_only=True
                sf_plan = engine.resolve_plan("cel_shading", model_id=str(ckpt))
                engine._load_pipeline("concept", sf_plan)
                self.assertEqual(len(calls["single_file"]), 1)
                self.assertTrue(calls["single_file"][0][1]["local_files_only"])

                # 3. Pose with ControlNet + IP-Adapter passes local_files_only=True to every loader
                engine.generate_pose(
                    master_png=_make_png(),
                    action="attack",
                    prompt="hero swinging sword",
                    model_id="local/sdxl-pose",
                    controlnet_model="local/openpose-sdxl",
                    ip_adapter_repo="local/ip-adapter-sdxl",
                )
                self.assertEqual(len(calls["controlnet"]), 1)
                self.assertTrue(calls["controlnet"][0][1]["local_files_only"])
                self.assertEqual(len(calls["i2i"]), 1)
                self.assertTrue(calls["i2i"][0][1]["local_files_only"])
                self.assertEqual(len(calls["ip_adapter"]), 1)
                self.assertTrue(calls["ip_adapter"][0][1]["local_files_only"])

    def test_absent_local_weights_fail_clearly_without_download(self) -> None:
        cases = [
            (
                "diffusers model",
                {"t2i_error": OSError("LocalEntryNotFoundError")},
                lambda e, _ckpt: e._load_pipeline("concept", e.resolve_plan("cel_shading", model_id="missing/sdxl")),
                "missing/sdxl",
            ),
            (
                "single-file checkpoint",
                {"single_file_error": OSError("corrupt or unreadable")},
                lambda e, ckpt: e._load_pipeline("concept", e.resolve_plan("cel_shading", model_id=str(ckpt))),
                "local_missing.safetensors",
            ),
            (
                "controlnet",
                {"controlnet_error": OSError("ControlNet not cached")},
                lambda e, _ckpt: e._load_pipeline(
                    "pose",
                    e.resolve_plan("cel_shading", model_id="local/sdxl"),
                    controlnet_model="missing/controlnet",
                ),
                "missing/controlnet",
            ),
            (
                "ip-adapter",
                {"ip_adapter_error": True},
                lambda e, _ckpt: e.generate_pose(
                    master_png=_make_png(),
                    action="idle",
                    prompt="standing hero",
                    model_id="local/sdxl",
                    ip_adapter_repo="missing/ip-adapter",
                ),
                "missing/ip-adapter",
            ),
        ]
        for label, mod_kwargs, action, expected_id in cases:
            with self.subTest(label=label):
                fake_torch, fake_diffusers, _ = _build_fake_modules(**mod_kwargs)
                with tempfile.TemporaryDirectory() as tmp:
                    ckpt = Path(tmp) / "local_missing.safetensors"
                    ckpt.write_bytes(b"fake")
                    with (
                        patch.dict(os.environ, {"ASSETLOOM_ALLOW_MODEL_DOWNLOADS": "0"}, clear=True),
                        patch.dict(sys.modules, {"torch": fake_torch, "diffusers": fake_diffusers}),
                        patch(
                            "workers.gpu_worker.check_ai_runtime",
                            return_value={"runtime_ready": True, "missing": []},
                        ),
                        patch.object(socket, "create_connection", _forbid_network),
                        patch.object(urllib.request, "urlopen", _forbid_network),
                    ):
                        engine = DiffusersEngine(_make_hw())
                        with self.assertRaises(RuntimeError) as ctx:
                            action(engine, ckpt)
                        msg = str(ctx.exception)
                        self.assertIn("Local-only mode", msg)
                        self.assertIn(expected_id, msg)
                        self.assertIn("ASSETLOOM_ALLOW_MODEL_DOWNLOADS=1", msg)
                        self.assertIn("No download was attempted", msg)

    def test_explicit_opt_in_passes_local_files_only_false(self) -> None:
        fake_torch, fake_diffusers, calls = _build_fake_modules()
        with (
            patch.dict(os.environ, {"ASSETLOOM_ALLOW_MODEL_DOWNLOADS": "1"}, clear=True),
            patch.dict(sys.modules, {"torch": fake_torch, "diffusers": fake_diffusers}),
            patch("workers.gpu_worker.check_ai_runtime", return_value={"runtime_ready": True, "missing": []}),
            patch.object(socket, "create_connection", _forbid_network),
            patch.object(urllib.request, "urlopen", _forbid_network),
        ):
            engine = DiffusersEngine(_make_hw())
            engine.generate_pose(
                master_png=_make_png(),
                action="attack",
                prompt="hero swinging sword",
                model_id="optin/sdxl",
                controlnet_model="optin/controlnet",
                ip_adapter_repo="optin/ip-adapter",
            )
            self.assertFalse(calls["controlnet"][0][1]["local_files_only"])
            self.assertFalse(calls["i2i"][0][1]["local_files_only"])
            self.assertFalse(calls["ip_adapter"][0][1]["local_files_only"])

        fake_torch2, fake_diffusers2, calls2 = _build_fake_modules()
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.dict(sys.modules, {"torch": fake_torch2, "diffusers": fake_diffusers2}),
            patch("workers.gpu_worker.check_ai_runtime", return_value={"runtime_ready": True, "missing": []}),
            patch.object(socket, "create_connection", _forbid_network),
            patch.object(urllib.request, "urlopen", _forbid_network),
        ):
            engine2 = DiffusersEngine(_make_hw(), allow_downloads=True)
            engine2._load_pipeline("concept", engine2.resolve_plan("cel_shading", model_id="optin/ctor"))
            self.assertFalse(calls2["t2i"][0][1]["local_files_only"])


if __name__ == "__main__":
    unittest.main()

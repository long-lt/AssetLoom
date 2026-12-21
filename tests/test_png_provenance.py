"""Unit & integration tests for versioned PNG replay provenance (Task C)."""
from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image, PngImagePlugin

from backend.image_ops import (
    PROVENANCE_PNG_KEY,
    PROVENANCE_SCHEMA_V1_LEGACY,
    PROVENANCE_SCHEMA_V2,
    build_replay_provenance,
    embed_png_metadata,
    read_png_metadata,
    read_png_provenance,
)
from backend.storage import AssetLoomStore


def _make_rgba_png(size=(64, 64), color=(42, 96, 158, 255)) -> bytes:
    im = Image.new("RGBA", size, color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


class TestPngProvenanceV2(unittest.TestCase):
    def test_v2_replay_schema_fields_and_replay_vs_pixel_identical_distinction(self) -> None:
        raw = _make_rgba_png((512, 768))
        meta = build_replay_provenance(
            prompt_raw="Tướng quân Lý Thường Kiệt cầm kiếm",
            prompt_sent="Tướng quân Lý Thường Kiệt cầm kiếm, painterly 2D",
            negative_prompt="blurry, cropped feet, watermark",
            seed=72431,
            sampler="euler",
            scheduler="normal",
            steps=25,
            cfg=5.5,
            width=512,
            height=768,
            model="sd_xl_base_1.0.safetensors",
            provider="comfyui_cuda",
            precision="fp16",
            workflow_version="comfyui_concept_v1",
        )
        embedded = embed_png_metadata(raw, meta)
        parsed = read_png_provenance(embedded)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["schema_version"], PROVENANCE_SCHEMA_V2)
        self.assertTrue(parsed["replay_capable"])
        # Replay vs pixel-identical distinction must be explicit
        self.assertEqual(parsed["reproducibility"]["mode"], "replay_parameters")
        self.assertFalse(parsed["reproducibility"]["pixel_identical_guaranteed"])
        self.assertIn("not guaranteed", parsed["reproducibility"]["note"].lower())
        # Full replay fields verified
        self.assertEqual(parsed["effective_prompts"]["prompt_raw"], "Tướng quân Lý Thường Kiệt cầm kiếm")
        self.assertEqual(parsed["effective_prompts"]["negative_prompt"], "blurry, cropped feet, watermark")
        self.assertEqual(parsed["generation"]["seed"], 72431)
        self.assertEqual(parsed["generation"]["sampler"], "euler")
        self.assertEqual(parsed["generation"]["scheduler"], "normal")
        self.assertEqual(parsed["generation"]["steps"], 25)
        self.assertEqual(parsed["generation"]["cfg"], 5.5)
        self.assertEqual(parsed["generation"]["dimensions"], {"width": 512, "height": 768})
        self.assertEqual(parsed["model"]["id"], "sd_xl_base_1.0.safetensors")
        self.assertEqual(parsed["model"]["provider"], "comfyui_cuda")
        self.assertEqual(parsed["model"]["precision"], "fp16")
        self.assertEqual(parsed["workflow_version"], "comfyui_concept_v1")

    def test_reads_legacy_v1_text_chunk_png_without_error(self) -> None:
        im = Image.new("RGBA", (32, 32), (10, 20, 30, 255))
        legacy_payload = {
            "asset_id": "ast_legacy123",
            "master_rev": 1,
            "project_id": "svhk_old",
            "provenance": {
                "model": "sdxl-base-1.0",
                "prompt_raw": "ancient general",
                "prompt_sent": "ancient general, painterly",
                "provider": "diffusers_cuda",
                "seed": 42,
            },
        }
        pnginfo = PngImagePlugin.PngInfo()
        # Simulate pre-Task-C Latin-1 tEXt chunk
        pnginfo.add_text(PROVENANCE_PNG_KEY, json.dumps(legacy_payload, sort_keys=True))
        buf = io.BytesIO()
        im.save(buf, format="PNG", pnginfo=pnginfo)
        old_png = buf.getvalue()

        raw_read = read_png_metadata(old_png)
        self.assertEqual(raw_read, legacy_payload)

        norm = read_png_provenance(old_png)
        self.assertIsNotNone(norm)
        assert norm is not None
        self.assertEqual(norm["schema_version"], PROVENANCE_SCHEMA_V1_LEGACY)
        self.assertFalse(norm["replay_capable"])
        self.assertFalse(norm["reproducibility"]["pixel_identical_guaranteed"])
        self.assertEqual(norm["generation"]["seed"], 42)
        self.assertEqual(norm["model"]["id"], "sdxl-base-1.0")
        self.assertEqual(norm["legacy_raw"]["asset_id"], "ast_legacy123")

    def test_vietnamese_utf8_round_trip_in_png_and_store_export(self) -> None:
        vn_prompt = "Trưng Trắc — Khởi nghĩa Hai Bà Trưng, giáp đồng đỏ, trống đồng Đông Sơn, sắc nét ở 256px"
        vn_neg = "mờ nhòe, mất chân, chữ thừa"
        with tempfile.TemporaryDirectory() as tmp:
            store = AssetLoomStore(Path(tmp))
            store.create_project(
                project_id="svhk_vn",
                name="Sử Việt: Hào Kiệt",
                style_guide_id="SVHK_2D_MOBILE_V1",
            )
            draft = store.create_asset_version(
                project_id="svhk_vn",
                character_id="VN-002",
                kind="concept",
                png_bytes=_make_rgba_png((128, 128)),
                prompt_raw=vn_prompt,
                prompt_sent=f"{vn_prompt}, painterly",
                seed=2026,
                provider="comfyui_cuda",
                model="sd_xl_base_1.0.safetensors",
                generation_params={
                    "negative_prompt": vn_neg,
                    "sampler": "euler",
                    "scheduler": "normal",
                    "steps": 25,
                    "cfg": 5.5,
                    "precision": "fp16",
                    "workflow_version": "comfyui_concept_v1",
                },
            )
            approved = store.approve_asset(draft["asset_id"])
            exported = store.export_approved_asset(approved["asset_id"])

            prov = read_png_provenance(exported.png_path.read_bytes())
            self.assertIsNotNone(prov)
            assert prov is not None
            self.assertEqual(prov["schema_version"], PROVENANCE_SCHEMA_V2)
            self.assertEqual(prov["effective_prompts"]["prompt_raw"], vn_prompt)
            self.assertEqual(prov["effective_prompts"]["negative_prompt"], vn_neg)
            self.assertEqual(prov["generation"]["sampler"], "euler")
            self.assertEqual(prov["generation"]["scheduler"], "normal")
            self.assertEqual(prov["generation"]["steps"], 25)
            self.assertEqual(prov["generation"]["cfg"], 5.5)
            self.assertEqual(prov["generation"]["dimensions"], {"width": 128, "height": 128})
            self.assertEqual(prov["workflow_version"], "comfyui_concept_v1")

    def test_privacy_strips_tokens_and_absolute_private_paths_from_png(self) -> None:
        raw = _make_rgba_png((64, 64))
        leaky_meta = build_replay_provenance(
            prompt_raw=(
                "hero ref C:\\Users\\alice\\Documents\\secret.png "
                "and /Users/alice/private/notes.txt with Bearer superSecretToken12345 "
                "and hf_AbCdEfGhIjKlMnOpQr123456"
            ),
            prompt_sent="token=my_private_tok_999 api_key:sk-proj-1234567890abcdef /home/bob/work/ref.png",
            negative_prompt="file:///C:/Users/alice/bad.png \\\\fileserver\\private\\ref.png",
            seed=9,
            sampler="euler",
            scheduler="normal",
            steps=20,
            cfg=6.0,
            width=64,
            height=64,
            model=r"D:\PrivateModels\ComfyUI\checkpoints\sd_xl_base_1.0.safetensors",
            provider="comfyui_cuda",
            workflow_version="comfyui_concept_v1",
            extra={
                "auth_token": "MUST_NOT_APPEAR",
                "api_key": "MUST_NOT_APPEAR_2",
                "private_dir": r"C:\Users\alice\Desktop\secret_dir",
            },
        )
        embedded = embed_png_metadata(raw, leaky_meta)
        parsed = read_png_provenance(embedded)
        assert parsed is not None
        dumped = json.dumps(parsed, ensure_ascii=False)

        # No tokens, no secret keys, no private absolute paths in PNG bytes or JSON
        for forbidden in (
            "superSecretToken12345",
            "hf_AbCdEfGhIjKlMnOpQr123456",
            "my_private_tok_999",
            "sk-proj-1234567890abcdef",
            "MUST_NOT_APPEAR",
            "Users\\alice",
            "Users/alice",
            "/home/bob",
            "PrivateModels",
            "fileserver",
            "file://",
        ):
            self.assertNotIn(forbidden, dumped)
            self.assertNotIn(forbidden.encode("utf-8"), embedded)

        # Safe model filename basename is preserved without private directory prefix
        self.assertEqual(parsed["model"]["id"], "sd_xl_base_1.0.safetensors")
        self.assertNotIn("auth_token", parsed)
        self.assertNotIn("api_key", parsed)


if __name__ == "__main__":
    unittest.main()

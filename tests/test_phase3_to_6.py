"""Integration tests for Phase 2-6 features (Export Download, QA, Bible, Planner, Atlas, VFX, 9-Slice)."""
from __future__ import annotations

import base64
import io
from pathlib import Path
import tempfile
import unittest

from PIL import Image, ImageDraw

from backend.qa_metrics import evaluate_asset_qa


def _make_sprite_png(size=(128, 128), fill=(45, 95, 160, 255), green_spill=False) -> bytes:
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    draw.rectangle((32, 20, 96, 118), fill=fill)
    if green_spill:
        draw.rectangle((32, 20, 60, 45), fill=(10, 240, 10, 255))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


class TestPhase3To6EndToEnd(unittest.TestCase):
    def test_cpu_qa_detects_green_spill_and_measures_iou_and_palette(self) -> None:
        clean = _make_sprite_png(fill=(43, 76, 126, 255), green_spill=False)
        qa_ok = evaluate_asset_qa(clean, reference_png=clean, locked_palette_hex=["#2B4C7E"])
        self.assertTrue(qa_ok["passed"])
        self.assertEqual(qa_ok["green_spill_pixels"], 0)
        self.assertEqual(qa_ok["silhouette_iou"], 1.0)
        self.assertEqual(qa_ok["palette_distance"], 0.0)

        dirty = _make_sprite_png(fill=(43, 76, 126, 255), green_spill=True)
        qa_bad = evaluate_asset_qa(dirty, reference_png=clean, locked_palette_hex=["#2B4C7E"])
        self.assertFalse(qa_bad["passed"])
        self.assertGreater(qa_bad["green_spill_pixels"], 60)

    def test_fastapi_phase2_to_6_full_pipeline(self) -> None:
        try:
            from fastapi.testclient import TestClient
            from backend.app import create_app
        except ImportError:
            self.skipTest("fastapi not installed in this Python interpreter")

        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(data_dir=Path(tmp))
            client = TestClient(app)

            # Create project with tight budget to verify budget warning
            p = client.post(
                "/api/projects",
                json={
                    "project_id": "svhk_e2e",
                    "name": "SVHK Full",
                    "style_guide_id": "SVHK_2D_MOBILE_V1",
                    "target_engine": "Godot 4",
                    "cell_size": 320,
                    "fps": 20,
                    "expected_roster_size": 166,
                    "gpu_hour_budget": 10.0,
                    "review_hour_budget": 5.0,
                },
            )
            self.assertEqual(p.status_code, 201)

            # Production plan
            plan = client.get("/api/projects/svhk_e2e/plan")
            self.assertEqual(plan.status_code, 200)
            self.assertFalse(plan.json()["within_budget"])
            self.assertGreater(len(plan.json()["warnings"]), 0)

            # Import sprite draft -> QA -> approve
            b64 = base64.b64encode(_make_sprite_png()).decode("ascii")
            imp = client.post(
                "/api/projects/svhk_e2e/assets/import",
                json={"kind": "concept", "image_b64": b64, "prompt_raw": "VN-029", "seed": 7},
            )
            self.assertEqual(imp.status_code, 201)
            draft_id = imp.json()["asset_id"]

            qa = client.post(f"/api/assets/{draft_id}/qa", json={"locked_palette": ["#2D5FA0"]})
            self.assertEqual(qa.status_code, 200)
            self.assertTrue(qa.json()["passed"])

            # Atlas must reject draft
            self.assertEqual(
                client.post("/api/projects/svhk_e2e/atlas", json={"asset_id": draft_id}).status_code,
                400,
            )

            app_res = client.post(f"/api/assets/{draft_id}/approve")
            self.assertEqual(app_res.status_code, 200)
            master_id = app_res.json()["asset_id"]

            # Export + download PNG & Manifest
            exp = client.post(f"/api/assets/{master_id}/export")
            self.assertEqual(exp.status_code, 201)
            exp_id = exp.json()["export_id"]

            ex_list = client.get("/api/projects/svhk_e2e/exports")
            self.assertEqual(ex_list.status_code, 200)
            self.assertEqual(len(ex_list.json()["exports"]), 1)

            dl_png = client.get(f"/api/exports/{exp_id}/png")
            self.assertEqual(dl_png.status_code, 200)
            self.assertEqual(dl_png.headers["content-type"], "image/png")

            dl_man = client.get(f"/api/exports/{exp_id}/manifest")
            self.assertEqual(dl_man.status_code, 200)
            self.assertEqual(dl_man.json()["export_id"], exp_id)

            # Character Bible
            cb = client.post(
                "/api/projects/svhk_e2e/characters",
                json={
                    "character_id": "VN-029",
                    "name": "Lý Thường Kiệt",
                    "canonical_prompt": "Song-era Vietnamese general, teal armor",
                    "locked_palette": ["#2D5FA0", "#D9A441"],
                    "master_asset_id": master_id,
                },
            )
            self.assertEqual(cb.status_code, 201)
            self.assertEqual(cb.json()["master_asset_id"], master_id)

            # Phase 4: Animation Atlas Packer + Download
            atlas = client.post(
                "/api/projects/svhk_e2e/atlas",
                json={"asset_id": master_id, "character_name": "VN-029", "cell_size": 320},
            )
            self.assertEqual(atlas.status_code, 201)
            self.assertEqual(atlas.json()["manifest"]["meta"]["frame_count"], 12)
            self.assertEqual(set(atlas.json()["manifest"]["animations"]), {"idle", "attack", "hit"})
            self.assertEqual(client.get(atlas.json()["png_url"]).status_code, 200)
            self.assertEqual(client.get(atlas.json()["manifest_url"]).status_code, 200)

            # Phase 5: VFX Overlay Generator + Download
            vfx = client.post(
                "/api/projects/svhk_e2e/vfx",
                json={"skill_name": "Nam Quoc Son Ha", "motif": "wave", "size": 256},
            )
            self.assertEqual(vfx.status_code, 201)
            self.assertEqual(vfx.json()["timing"]["layer"], "overlay")
            self.assertEqual(client.get(vfx.json()["png_url"]).status_code, 200)
            self.assertEqual(client.get(vfx.json()["timing_url"]).status_code, 200)

            # Phase 6: UI 9-Slice + Download
            ns = client.post(
                f"/api/assets/{master_id}/nine-slice",
                json={"left": 16, "right": 16, "top": 16, "bottom": 16, "preview_width": 256, "preview_height": 128},
            )
            self.assertEqual(ns.status_code, 201)
            self.assertEqual(ns.json()["manifest"]["unity_sprite_border"], [16, 16, 16, 16])
            self.assertEqual(ns.json()["manifest"]["godot_stylebox_texture"]["texture_margin_left"], 16)
            self.assertEqual(client.get(ns.json()["preview_url"]).status_code, 200)
            self.assertEqual(client.get(ns.json()["source_url"]).status_code, 200)
            self.assertEqual(client.get(ns.json()["manifest_url"]).status_code, 200)

            # Character Bible rejects nonexistent turnaround asset
            bad_cb = client.post(
                "/api/projects/svhk_e2e/characters",
                json={
                    "character_id": "VN-030",
                    "name": "Bad Turnaround",
                    "canonical_prompt": "hero",
                    "turnaround_asset_ids": ["ast_does_not_exist"],
                },
            )
            self.assertEqual(bad_cb.status_code, 404)


if __name__ == "__main__":
    unittest.main()

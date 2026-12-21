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
        self.assertEqual(qa_ok["embedding_similarity"], 1.0)
        self.assertEqual(qa_ok["embedding_method"], "cpu_spatial_color_hist_v1")
        self.assertEqual(qa_ok["palette_distance"], 0.0)

        dirty = _make_sprite_png(fill=(43, 76, 126, 255), green_spill=True)
        qa_bad = evaluate_asset_qa(dirty, reference_png=clean, locked_palette_hex=["#2B4C7E"])
        self.assertFalse(qa_bad["passed"])
        self.assertGreater(qa_bad["green_spill_pixels"], 60)
        self.assertLess(qa_bad["embedding_similarity"], 1.0)

        # Outside-mask QA check: green spill is inside (32, 20, 60, 45) -> outside mask is 100% preserved
        qa_masked_ok = evaluate_asset_qa(
            dirty,
            reference_png=clean,
            mask_box=(32, 20, 61, 46),
            feather_px=0,
        )
        self.assertTrue(qa_masked_ok["outside_mask_preserved"])
        self.assertEqual(qa_masked_ok["outside_mask_rgb_diff"], 0.0)

        # If mask excludes the modified region, outside_mask_preserved must be False
        qa_masked_fail = evaluate_asset_qa(
            dirty,
            reference_png=clean,
            mask_box=(70, 70, 90, 90),
            feather_px=0,
        )
        self.assertFalse(qa_masked_fail["outside_mask_preserved"])
        self.assertGreater(qa_masked_fail["outside_mask_rgb_diff"], 0.0)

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

            # UI 9-Slice must reject draft assets
            bad_ns = client.post(
                f"/api/assets/{draft_id}/nine-slice",
                json={"left": 8, "right": 8, "top": 8, "bottom": 8},
            )
            self.assertEqual(bad_ns.status_code, 400)

            # Phase 3: Code-based recolor (with strict mask preservation)
            rec = client.post(
                f"/api/assets/{master_id}/recolor",
                json={
                    "source_hex": "#2D5FA0",
                    "target_hex": "#B43228",
                    "tolerance": 70.0,
                    "mask_box": [32, 20, 64, 70],
                    "feather_px": 2,
                },
            )
            self.assertEqual(rec.status_code, 201)
            recolored_id = rec.json()["asset_id"]
            self.assertEqual(rec.json()["status"], "draft")
            self.assertEqual(rec.json()["provider"], "cpu_recolor")

            # Approve recolored frame and pack a multi-frame approved Atlas
            recolored_approved = client.post(f"/api/assets/{recolored_id}/approve").json()["asset_id"]
            mf_atlas = client.post(
                "/api/projects/svhk_e2e/atlas",
                json={
                    "asset_id": master_id,
                    "character_name": "VN-029",
                    "cell_size": 256,
                    "clip_asset_ids": {"idle": [master_id, recolored_approved], "attack": [recolored_approved]},
                },
            )
            self.assertEqual(mf_atlas.status_code, 201)
            mf_man = mf_atlas.json()["manifest"]
            self.assertEqual(mf_man["meta"]["frame_count"], 3)
            self.assertEqual(mf_man["animations"]["idle"]["source"], "approved_keyframes")
            self.assertEqual(len(mf_man["animations"]["idle"]["frames"]), 2)

            # CPU Cutout removes solid green background and despills edges
            green_bg_im = Image.new("RGBA", (64, 64), (20, 220, 20, 255))
            ImageDraw.Draw(green_bg_im).rectangle((16, 12, 48, 56), fill=(45, 95, 160, 255))
            gbuf = io.BytesIO()
            green_bg_im.save(gbuf, format="PNG")
            imp_green = client.post(
                "/api/projects/svhk_e2e/assets/import",
                json={
                    "kind": "concept",
                    "image_b64": base64.b64encode(gbuf.getvalue()).decode("ascii"),
                    "prompt_raw": "green bg",
                },
            )
            self.assertEqual(imp_green.status_code, 201)
            cut_res = client.post(
                f"/api/assets/{imp_green.json()['asset_id']}/cutout",
                json={"tolerance": 45.0, "despill_green": True},
            )
            self.assertEqual(cut_res.status_code, 201)
            cut_id = cut_res.json()["asset_id"]
            self.assertEqual(cut_res.json()["provider"], "cpu_cutout")
            cut_qa = client.post(f"/api/assets/{cut_id}/qa").json()
            self.assertTrue(cut_qa["passed"])
            self.assertEqual(cut_qa["green_spill_pixels"], 0)
            self.assertLess(cut_qa["alpha_coverage"], 0.6)

            # Step 4: Persisted studio_packages listing survives across refreshes
            pkgs_all = client.get("/api/projects/svhk_e2e/packages")
            self.assertEqual(pkgs_all.status_code, 200)
            pkg_types = [row["package_type"] for row in pkgs_all.json()["packages"]]
            # 2 atlases (default + multi-frame), 1 vfx, 1 nine_slice
            self.assertEqual(pkg_types.count("atlas"), 2)
            self.assertEqual(pkg_types.count("vfx"), 1)
            self.assertEqual(pkg_types.count("nine_slice"), 1)

            pkgs_vfx = client.get("/api/projects/svhk_e2e/packages?package_type=vfx")
            self.assertEqual(pkgs_vfx.status_code, 200)
            self.assertEqual(len(pkgs_vfx.json()["packages"]), 1)

            # Hardware recommendation falls back to local_backend when no worker is running on default port
            hw_local = client.get("/api/hardware-recommendation?style=painterly")
            self.assertEqual(hw_local.status_code, 200)
            self.assertIn(hw_local.json()["source"], {"local_backend", "gpu_worker"})

            # Step 3: Multi-character scoping (independent master_rev per character_id & cross-character guard)
            imp_c1 = client.post(
                "/api/projects/svhk_e2e/assets/import",
                json={"kind": "concept", "character_id": "VN-029", "image_b64": b64, "prompt_raw": "LTK v1"},
            ).json()
            self.assertEqual(imp_c1["character_id"], "VN-029")
            m_c1_r1 = client.post(f"/api/assets/{imp_c1['asset_id']}/approve").json()
            self.assertEqual(m_c1_r1["character_id"], "VN-029")
            self.assertEqual(m_c1_r1["master_rev"], 1)

            imp_c2 = client.post(
                "/api/projects/svhk_e2e/assets/import",
                json={"kind": "concept", "character_id": "VN-002", "image_b64": b64, "prompt_raw": "Trung Trac v1"},
            ).json()
            m_c2_r1 = client.post(f"/api/assets/{imp_c2['asset_id']}/approve").json()
            self.assertEqual(m_c2_r1["character_id"], "VN-002")
            self.assertEqual(m_c2_r1["master_rev"], 1)

            # Second master for VN-029 increments VN-029 to rev 2 while VN-002 remains rev 1
            rec_c1 = client.post(
                f"/api/assets/{m_c1_r1['asset_id']}/recolor",
                json={"source_hex": "#2D5FA0", "target_hex": "#3A7CA5", "tolerance": 50.0},
            ).json()
            self.assertEqual(rec_c1["character_id"], "VN-029")
            m_c1_r2 = client.post(f"/api/assets/{rec_c1['asset_id']}/approve").json()
            self.assertEqual(m_c1_r2["master_rev"], 2)

            # Filter assets by character_id
            only_vn002 = client.get("/api/projects/svhk_e2e/assets?character_id=VN-002").json()["assets"]
            self.assertEqual(len(only_vn002), 2)  # draft + approved
            self.assertTrue(all(a["character_id"] == "VN-002" for a in only_vn002))

            # Cross-character Bible master assignment must fail with 400
            cross_cb = client.post(
                "/api/projects/svhk_e2e/characters",
                json={
                    "character_id": "VN-002",
                    "name": "Trưng Trắc",
                    "canonical_prompt": "heroine",
                    "master_asset_id": m_c1_r1["asset_id"],
                },
            )
            self.assertEqual(cross_cb.status_code, 400)

            # Draft deletion lifecycle: standalone draft deletes cleanly; approved or parent draft refuses (409)
            standalone_draft = client.post(
                "/api/projects/svhk_e2e/assets/import",
                json={"kind": "concept", "character_id": "VN-029", "image_b64": b64, "prompt_raw": "throwaway"},
            ).json()
            del_ok = client.delete(f"/api/assets/{standalone_draft['asset_id']}")
            self.assertEqual(del_ok.status_code, 200)
            self.assertEqual(client.get(f"/api/assets/{standalone_draft['asset_id']}/blob").status_code, 404)

            # Approved asset must never be deleted
            self.assertEqual(client.delete(f"/api/assets/{m_c1_r1['asset_id']}").status_code, 409)
            # Draft referenced by approved child must not be deleted
            self.assertEqual(client.delete(f"/api/assets/{imp_c1['asset_id']}").status_code, 409)

            # Queued job cancellation lifecycle via store + API
            store = app.state.store
            q_job = store.create_job("svhk_e2e", "concept", {"prompt": "queued hero"}, character_id="VN-029")
            cancel_res = client.post(f"/api/jobs/{q_job['job_id']}/cancel")
            self.assertEqual(cancel_res.status_code, 200)
            self.assertEqual(cancel_res.json()["status"], "cancelled")

            done_job = store.create_job("svhk_e2e", "concept", {"prompt": "done hero"})
            store.update_job(done_job["job_id"], status="succeeded")
            self.assertEqual(client.post(f"/api/jobs/{done_job['job_id']}/cancel").status_code, 409)

            # Portable export path resolution: relative DB storage + relocated legacy absolute path fallback
            exp_rec = store.get_export(exp_id)
            self.assertFalse(Path(exp_rec["png_path"]).is_absolute())
            with store._connect() as conn:
                conn.execute(
                    "UPDATE exports SET png_path = ? WHERE export_id = ?",
                    (f"/relocated/old/root/exports/{exp_id}/{Path(exp_rec['png_path']).name}", exp_id),
                )
            relocated_dl = client.get(f"/api/exports/{exp_id}/png")
            self.assertEqual(relocated_dl.status_code, 200)

    def test_vectorized_cutout_1024_preserves_interior_color_and_runs_fast(self) -> None:
        import time
        from backend.image_ops import cutout_solid_background

        # 1024x1024 white background, dark character torso, and enclosed white chest emblem inside torso
        im = Image.new("RGBA", (1024, 1024), (255, 255, 255, 255))
        draw = ImageDraw.Draw(im)
        draw.rectangle((300, 180, 724, 880), fill=(40, 75, 130, 255))
        draw.rectangle((450, 350, 574, 470), fill=(255, 255, 255, 255))
        buf = io.BytesIO()
        im.save(buf, format="PNG")

        t0 = time.perf_counter()
        cut_bytes = cutout_solid_background(buf.getvalue(), tolerance=42.0, despill_green=True)
        elapsed = time.perf_counter() - t0

        cut_im = Image.open(io.BytesIO(cut_bytes)).convert("RGBA")
        # Exterior white background -> transparent
        self.assertEqual(cut_im.getpixel((10, 10))[3], 0)
        # Torso -> opaque
        self.assertEqual(cut_im.getpixel((320, 220))[3], 255)
        # Interior enclosed white emblem -> preserved opaque!
        self.assertEqual(cut_im.getpixel((512, 400)), (255, 255, 255, 255))
        # Vectorized coarse-to-fine flood-fill + PNG encode on 1024x1024 should finish well under 1.5s
        self.assertLess(elapsed, 1.5)

    def test_anchor_aligned_iou_recolor_and_gpu_worker_flux_helpers(self) -> None:
        from backend.storage import AssetLoomStore
        from prototype.hardware_advisor import HardwareProfile
        from workers.gpu_worker import DiffusersEngine, build_concept_kwargs, is_flux_model

        # Anchor-aligned IoU: identical silhouette shifted in canvas must still align to IoU == 1.0
        im1 = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        ImageDraw.Draw(im1).rectangle((20, 30, 60, 100), fill=(40, 80, 160, 255))
        im2 = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        ImageDraw.Draw(im2).rectangle((55, 10, 95, 80), fill=(40, 80, 160, 255))
        b1, b2 = io.BytesIO(), io.BytesIO()
        im1.save(b1, format="PNG")
        im2.save(b2, format="PNG")
        qa_shifted = evaluate_asset_qa(b2.getvalue(), reference_png=b1.getvalue())
        self.assertEqual(qa_shifted["silhouette_iou"], 1.0)

        # Interrupted job recovery on restart
        with tempfile.TemporaryDirectory() as tmp:
            store = AssetLoomStore(Path(tmp))
            store.create_project(project_id="p_rec", name="Recover", style_guide_id="cel")
            job = store.create_job("p_rec", "concept", {"prompt": "hero"})
            store.update_job(job["job_id"], status="running")
            recovered = store.mark_interrupted_jobs_failed()
            self.assertEqual(recovered, 1)
            after = store.get_job(job["job_id"])
            self.assertEqual(after["status"], "failed")
            self.assertIn("restarted", (after["error_message"] or "").lower())

        # FLUX vs SDXL inference kwargs & pipeline release
        self.assertTrue(is_flux_model("black-forest-labs/FLUX.1-schnell"))
        self.assertFalse(is_flux_model("stabilityai/stable-diffusion-xl-base-1.0"))
        flux_kw = build_concept_kwargs(
            model_id="black-forest-labs/FLUX.1-schnell",
            prompt="hero",
            negative_prompt="blurry",
            width=768,
            height=1024,
            steps=4,
            guidance_scale=None,
            generator=None,
        )
        self.assertEqual(flux_kw["guidance_scale"], 0.0)
        self.assertNotIn("negative_prompt", flux_kw)

        sdxl_kw = build_concept_kwargs(
            model_id="stabilityai/stable-diffusion-xl-base-1.0",
            prompt="hero",
            negative_prompt="blurry",
            width=640,
            height=896,
            steps=25,
            guidance_scale=None,
            generator=None,
        )
        self.assertEqual(sdxl_kw["guidance_scale"], 5.5)
        self.assertEqual(sdxl_kw["negative_prompt"], "blurry")

        dummy_hw = HardwareProfile(
            os_name="Windows",
            os_version="11",
            arch="AMD64",
            cpu_name="TestCPU",
            cpu_cores=8,
            ram_gb=16.0,
            free_disk_gb=100.0,
            backend="cpu",
            gpu_name=None,
            vram_gb=None,
        )
        eng = DiffusersEngine(dummy_hw)
        eng._pipeline = object()
        eng._loaded_key = ("concept", "m", "fp16")
        eng._release_pipeline()
        self.assertIsNone(eng._pipeline)
        self.assertIsNone(eng._loaded_key)

    def test_d4_benchmark_harness_reports_honest_status_without_mocking(self) -> None:
        import threading
        from workers.benchmark_d4_pilot import run_d4_benchmark
        from workers.gpu_worker import GPUWorkerHTTPServer, check_ai_runtime

        worker = GPUWorkerHTTPServer(("127.0.0.1", 0))
        port = worker.server_address[1]
        t = threading.Thread(target=worker.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp)
                report = run_d4_benchmark(
                    worker_url=f"http://127.0.0.1:{port}",
                    out_dir=out_dir,
                    target_cell_px=256,
                )
                self.assertEqual(report["schema"], "assetloom-g0-d4-benchmark-v1")
                self.assertEqual(len(report["cases"]), 3)
                self.assertTrue((out_dir / "g0_d4_report.json").is_file())
                self.assertTrue((out_dir / "g0_d4_report.md").is_file())
                if not check_ai_runtime()["runtime_ready"]:
                    self.assertFalse(report["all_styles_succeeded"])
                    for c in report["cases"]:
                        self.assertEqual(c["status"], "blocked_runtime")
                        self.assertEqual(c["http_status"], 503)
        finally:
            worker.shutdown()
            worker.server_close()


if __name__ == "__main__":
    unittest.main()

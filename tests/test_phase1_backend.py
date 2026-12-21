"""Integration tests for Phase 1 Backend (SQLite WAL + FastAPI) and GPU Worker HTTP."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from backend.image_ops import (
    embed_png_metadata,
    infill_masked_region,
    read_png_metadata,
)
from backend.storage import AssetLoomStore, verify_outside_mask_preserved
from workers.gpu_worker import GPUWorkerHTTPServer, apply_mask_composite, check_ai_runtime


def _make_png(size=(64, 64), color=(40, 120, 200, 255)) -> bytes:
    im = Image.new("RGBA", size, color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


class TestPhase1StorageAndWorker(unittest.TestCase):
    def test_sqlite_wal_blob_integrity_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = AssetLoomStore(Path(tmp))
            conn = sqlite3.connect(store.db_path)
            try:
                mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            finally:
                conn.close()
            self.assertEqual(mode.lower(), "wal")

            proj = store.create_project(
                project_id="svhk_test",
                name="Sử Việt Hào Kiệt",
                style_guide_id="SVHK_2D_MOBILE_V1",
                style_keywords="painterly historical vietnamese 2D",
                target_engine="Godot 4",
                cell_size=320,
                fps=20,
                expected_roster_size=166,
            )
            self.assertEqual(proj["project_id"], "svhk_test")

            png = _make_png((64, 64), (10, 20, 30, 255))
            draft = store.create_asset_version(
                project_id="svhk_test",
                kind="concept",
                png_bytes=png,
                prompt_raw="tuong linh cam kiem",
                prompt_sent="tuong linh cam kiem, painterly",
                seed=77,
                provider="imported_file",
                model="sdxl-base-1.0",
            )
            self.assertEqual(draft["status"], "draft")
            with self.assertRaises(ValueError):
                store.export_approved_asset(draft["asset_id"])

            approved = store.approve_asset(draft["asset_id"])
            self.assertEqual(approved["status"], "approved")
            self.assertEqual(approved["kind"], "character_master")
            self.assertEqual(approved["master_rev"], 1)
            self.assertEqual(approved["master_sha256"], draft["file_hash"])

            exp1 = store.export_approved_asset(approved["asset_id"])
            exp2 = store.export_approved_asset(approved["asset_id"])
            self.assertNotEqual(exp1.export_id, exp2.export_id)
            self.assertTrue(exp1.png_path.is_file())
            self.assertTrue(exp1.manifest_path.is_file())
            self.assertEqual(exp1.manifest["pivot"], {"x": 0.5, "y": 0.9375})
            self.assertEqual(exp1.manifest["file_hash"], exp1.png_sha256)
            embedded = read_png_metadata(exp1.png_path.read_bytes())
            self.assertIsNotNone(embedded)
            assert embedded is not None
            self.assertEqual(embedded["asset_id"], approved["asset_id"])
            self.assertEqual(embedded["master_rev"], 1)

            # Tamper blob on disk -> integrity check must fail
            blob_path = store.blobs_dir / draft["file_hash"][:2] / f"{draft['file_hash']}.png"
            blob_path.write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                store.read_blob_verified(draft["file_hash"])

    def test_mask_composite_preserves_100pct_outside_mask_and_feather(self) -> None:
        orig = _make_png((64, 64), (10, 20, 30, 255))
        gen = _make_png((64, 64), (240, 10, 10, 255))
        box = (16, 16, 48, 48)
        for feather in (0, 4):
            comp = apply_mask_composite(orig, gen, box, feather_px=feather)
            self.assertTrue(verify_outside_mask_preserved(orig, comp, box, feather_px=feather))
            # Inside mask center must reflect generated color
            im = Image.open(io.BytesIO(comp)).convert("RGBA")
            self.assertEqual(im.getpixel((32, 32)), (240, 10, 10, 255))
            # Far outside must remain original
            self.assertEqual(im.getpixel((0, 0)), (10, 20, 30, 255))

    def test_freehand_mask_infill_and_png_metadata_roundtrip(self) -> None:
        orig = _make_png((64, 64), (20, 60, 120, 255))
        gen = _make_png((64, 64), (220, 40, 40, 255))
        # Build a circular freehand mask PNG
        mask_im = Image.new("L", (64, 64), 0)
        from PIL import ImageDraw
        ImageDraw.Draw(mask_im).ellipse((20, 20, 44, 44), fill=255)
        buf = io.BytesIO()
        mask_im.save(buf, format="PNG")
        mask_png = buf.getvalue()

        infilled = infill_masked_region(orig, mask_png=mask_png, feather_px=3)
        self.assertTrue(verify_outside_mask_preserved(orig, infilled, mask_png=mask_png, feather_px=3))

        comp = apply_mask_composite(orig, gen, mask_png=mask_png, feather_px=3)
        self.assertTrue(verify_outside_mask_preserved(orig, comp, mask_png=mask_png, feather_px=3))

        tagged = embed_png_metadata(comp, {"project_id": "p1", "seed": 99})
        self.assertEqual(read_png_metadata(tagged), {"project_id": "p1", "seed": 99})

    def test_gpu_worker_http_real_health_and_honest_503_when_no_runtime(self) -> None:
        server = GPUWorkerHTTPServer(("127.0.0.1", 0))
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(health["status"], "ok")
            self.assertIn("hardware", health)
            self.assertIn("default_plan", health)

            with urlopen(f"http://127.0.0.1:{port}/recommend?style=painterly", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                rec = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(rec["style"]["id"], "painterly")

            rt = check_ai_runtime()
            if not rt["runtime_ready"]:
                req = Request(
                    f"http://127.0.0.1:{port}/generate/concept",
                    data=json.dumps({"prompt": "warrior", "style": "cel_shading"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(req, timeout=5)
                self.assertEqual(ctx.exception.code, 503)
        finally:
            server.shutdown()
            server.server_close()


class TestPhase1FastAPIApp(unittest.TestCase):
    def test_fastapi_endpoints_job_failure_honesty_and_origin_guard(self) -> None:
        try:
            from fastapi.testclient import TestClient
            from backend.app import create_app
        except ImportError:
            self.skipTest("fastapi not installed in this Python interpreter")

        worker = GPUWorkerHTTPServer(("127.0.0.1", 0))
        w_port = worker.server_address[1]
        wt = threading.Thread(target=worker.serve_forever, daemon=True)
        wt.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                app = create_app(data_dir=Path(tmp), gpu_worker_url=f"http://127.0.0.1:{w_port}")
                client = TestClient(app)

                h = client.get("/api/health")
                self.assertEqual(h.status_code, 200)
                self.assertTrue(h.json()["gpu_worker"]["reachable"])

                hw_rec = client.get("/api/hardware-recommendation?style=painterly")
                self.assertEqual(hw_rec.status_code, 200)
                self.assertEqual(hw_rec.json()["source"], "gpu_worker")

                # Non-loopback Origin rejected on write
                bad = client.post(
                    "/api/projects",
                    json={"project_id": "p1", "name": "P1", "style_guide_id": "cel"},
                    headers={"Origin": "https://evil.example.com"},
                )
                self.assertEqual(bad.status_code, 403)

                # Create project + duplicate check
                p = client.post(
                    "/api/projects",
                    json={"project_id": "p_cel", "name": "Cel Game", "style_guide_id": "cel_v1"},
                    headers={"Origin": "http://127.0.0.1:18780"},
                )
                self.assertEqual(p.status_code, 201)
                dup = client.post(
                    "/api/projects",
                    json={"project_id": "p_cel", "name": "Cel Game", "style_guide_id": "cel_v1"},
                    headers={"Origin": "http://127.0.0.1:18780"},
                )
                self.assertEqual(dup.status_code, 409)

                # Reject non-PNG (JPEG) on import
                jpg_buf = io.BytesIO()
                Image.new("RGB", (32, 32), (100, 100, 100)).save(jpg_buf, format="JPEG")
                bad_jpg = client.post(
                    "/api/projects/p_cel/assets/import",
                    json={
                        "kind": "concept",
                        "image_b64": base64.b64encode(jpg_buf.getvalue()).decode("ascii"),
                        "prompt_raw": "jpeg",
                    },
                )
                self.assertEqual(bad_jpg.status_code, 400)

                # Reject excessive feather_px and malformed mask_box
                bad_job = client.post(
                    "/api/projects/p_cel/jobs",
                    json={"job_type": "concept", "prompt": "hero", "feather_px": 999},
                )
                self.assertEqual(bad_job.status_code, 422)
                bad_box = client.post(
                    "/api/projects/p_cel/jobs",
                    json={"job_type": "inpaint", "prompt": "hero", "mask_box": [1, 2]},
                )
                self.assertEqual(bad_box.status_code, 422)

                # Import real PNG draft -> approve -> export
                png_b64 = base64.b64encode(_make_png((64, 64), (50, 150, 90, 255))).decode("ascii")
                imp = client.post(
                    "/api/projects/p_cel/assets/import",
                    json={"kind": "concept", "image_b64": png_b64, "prompt_raw": "hero", "seed": 9},
                )
                self.assertEqual(imp.status_code, 201)
                aid = imp.json()["asset_id"]

                # Draft export must fail
                self.assertEqual(client.post(f"/api/assets/{aid}/export").status_code, 400)

                app_res = client.post(f"/api/assets/{aid}/approve")
                self.assertEqual(app_res.status_code, 200)
                approved_id = app_res.json()["asset_id"]
                self.assertEqual(app_res.json()["master_rev"], 1)

                exp = client.post(f"/api/assets/{approved_id}/export")
                self.assertEqual(exp.status_code, 201)
                self.assertEqual(exp.json()["manifest"]["status"], "approved")

                # Blob fetch returns verified PNG
                blob = client.get(f"/api/assets/{approved_id}/blob")
                self.assertEqual(blob.status_code, 200)
                self.assertEqual(blob.headers["content-type"], "image/png")

                # Submit concept job against worker: if torch/diffusers absent, job must honestly fail (no mock!)
                rt = check_ai_runtime()
                if not rt["runtime_ready"]:
                    j = client.post(
                        "/api/projects/p_cel/jobs",
                        json={"job_type": "concept", "prompt": "hero idle", "style": "cel_shading"},
                    )
                    self.assertEqual(j.status_code, 202)
                    jid = j.json()["job_id"]
                    deadline = time.time() + 5.0
                    status = "queued"
                    err = None
                    while time.time() < deadline:
                        cur = client.get(f"/api/jobs/{jid}").json()
                        status = cur["status"]
                        err = cur["error_message"]
                        if status in {"succeeded", "failed"}:
                            break
                        time.sleep(0.05)
                    self.assertEqual(status, "failed")
                    self.assertIn("503", err or "")
        finally:
            worker.shutdown()
            worker.server_close()

    def test_gpu_worker_refuses_non_loopback_without_flag(self) -> None:
        from workers.gpu_worker import main as worker_main

        with self.assertRaises(SystemExit):
            worker_main(["--host", "0.0.0.0", "--port", "18770"])


if __name__ == "__main__":
    unittest.main()

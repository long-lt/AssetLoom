"""Tests for P1-2: slim job payloads via blob refs, status-only SSE reconnect, and pagination."""
from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import unittest

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app import EventBroker, create_app
from backend.storage import AssetLoomStore, sha256_bytes


def _make_png(color=(45, 95, 160, 255), size=64) -> bytes:
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(im).rectangle((16, 12, size - 16, size - 8), fill=color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


class TestJobsSsePagination(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)
        self.png = _make_png()
        self.png_b64 = base64.b64encode(self.png).decode("ascii")
        self.app = create_app(data_dir=self.data_dir)
        self.client_ctx = TestClient(self.app)
        self.client = self.client_ctx.__enter__()
        self.store: AssetLoomStore = self.app.state.store
        r = self.client.post(
            "/api/projects",
            json={
                "project_id": "proj_p12",
                "name": "P1-2 Slim Jobs",
                "style_guide_id": "sg_test",
                "cell_size": 256,
                "fps": 12,
            },
        )
        self.assertEqual(r.status_code, 201)

    def tearDown(self) -> None:
        self.client_ctx.__exit__(None, None, None)
        self._tmp.cleanup()

    def test_job_payload_replaces_inline_base64_with_verified_blob_hashes(self) -> None:
        mask_png = _make_png(color=(255, 255, 255, 255), size=32)
        skel_png = _make_png(color=(200, 100, 50, 255), size=32)
        mask_hash = sha256_bytes(mask_png)
        skel_hash = sha256_bytes(skel_png)

        job = self.store.create_job(
            "proj_p12",
            "inpaint",
            {
                "prompt": "gold emblem",
                "mask_b64": base64.b64encode(mask_png).decode("ascii"),
                "pose_skeleton_b64": base64.b64encode(skel_png).decode("ascii"),
                "seed": 7,
            },
            character_id="hero_01",
        )
        payload = job["payload"]
        self.assertNotIn("mask_b64", payload)
        self.assertNotIn("pose_skeleton_b64", payload)
        self.assertEqual(payload["mask_blob_hash"], mask_hash)
        self.assertEqual(payload["pose_skeleton_blob_hash"], skel_hash)
        self.assertEqual(self.store.read_blob_verified(mask_hash), mask_png)
        self.assertEqual(self.store.read_blob_verified(skel_hash), skel_png)

        fetched = self.client.get(f"/api/jobs/{job['job_id']}").json()
        self.assertNotIn("mask_b64", fetched["payload"])
        self.assertNotIn("pose_skeleton_b64", fetched["payload"])
        self.assertEqual(fetched["payload"]["mask_blob_hash"], mask_hash)

    def test_sse_broker_is_status_only_and_replays_since_last_event_id(self) -> None:
        broker = EventBroker(history_size=10)
        m1 = broker.publish(
            "job_updated",
            {
                "job_id": "job_1",
                "project_id": "proj_p12",
                "status": "queued",
                "payload": {"mask_b64": "HUGE_BASE64_SHOULD_NOT_APPEAR"},
                "manifest": {"frames": ["HUGE"]},
            },
        )
        m2 = broker.publish(
            "package_created",
            {
                "package_id": "pkg_1",
                "project_id": "proj_p12",
                "package_type": "atlas",
                "manifest": {"meta": {"frame_count": 12}},
            },
        )
        self.assertEqual(m1["id"], 1)
        self.assertEqual(m2["id"], 2)
        self.assertNotIn("payload", m1["data"])
        self.assertNotIn("manifest", m1["data"])
        self.assertNotIn("manifest", m2["data"])
        self.assertEqual(m1["data"]["status"], "queued")
        self.assertEqual(m2["data"]["package_id"], "pkg_1")

        missed = broker.replay_since(1)
        self.assertEqual([m["id"] for m in missed], [2])
        self.assertEqual(broker.replay_since(2), [])

        # Verify actual FastAPI /api/events reconnect replay header & query behavior
        app_broker: EventBroker = self.app.state.broker
        ev1 = app_broker.publish(
            "job_updated",
            {
                "job_id": "job_sse_1",
                "project_id": "proj_p12",
                "status": "running",
                "payload": {"prompt": "secret", "mask_b64": "RAW_B64"},
            },
        )
        ev2 = app_broker.publish(
            "job_updated",
            {
                "job_id": "job_sse_2",
                "project_id": "proj_p12",
                "status": "succeeded",
                "result_asset_id": "ast_123",
                "manifest": {"huge": True},
            },
        )
        # Exercise the ASGI streaming endpoint directly via its route handler generator
        sse_route = next(r for r in self.app.routes if getattr(r, "path", None) == "/api/events")

        class _FakeReq:
            def __init__(self, headers):
                self.headers = headers

            async def is_disconnected(self) -> bool:
                return True

        async def _collect() -> str:
            resp = await sse_route.endpoint(_FakeReq({"last-event-id": str(ev1["id"])}), last_event_id=None)
            chunks = []
            async for chunk in resp.body_iterator:
                chunks.append(chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk)
            return "".join(chunks)

        body = asyncio.run(_collect())
        self.assertIn("retry: 3000", body)
        self.assertIn("event: connected", body)
        self.assertIn(f"id: {ev2['id']}", body)
        self.assertNotIn(f"id: {ev1['id']}", body)
        self.assertNotIn("RAW_B64", body)
        self.assertNotIn("manifest", body)
        self.assertIn("ast_123", body)

    def test_jobs_and_assets_pagination(self) -> None:
        for i in range(5):
            r = self.client.post(
                "/api/projects/proj_p12/assets/import",
                json={"kind": "concept", "image_b64": self.png_b64, "prompt_raw": f"asset {i}", "seed": i},
            )
            self.assertEqual(r.status_code, 201)
            self.store.create_job("proj_p12", "concept", {"prompt": f"job {i}"})

        # Assets pagination
        a_p1 = self.client.get("/api/projects/proj_p12/assets?limit=2&offset=0").json()
        self.assertEqual(a_p1["total"], 5)
        self.assertEqual(a_p1["limit"], 2)
        self.assertEqual(a_p1["offset"], 0)
        self.assertEqual(len(a_p1["assets"]), 2)
        self.assertTrue(a_p1["has_more"])

        a_p3 = self.client.get("/api/projects/proj_p12/assets?limit=2&offset=4").json()
        self.assertEqual(a_p3["total"], 5)
        self.assertEqual(len(a_p3["assets"]), 1)
        self.assertFalse(a_p3["has_more"])

        # Jobs pagination
        j_p1 = self.client.get("/api/jobs?project_id=proj_p12&limit=2&offset=0").json()
        self.assertEqual(j_p1["total"], 5)
        self.assertEqual(len(j_p1["jobs"]), 2)
        self.assertTrue(j_p1["has_more"])

        j_p3 = self.client.get("/api/jobs?project_id=proj_p12&limit=2&offset=4").json()
        self.assertEqual(len(j_p3["jobs"]), 1)
        self.assertFalse(j_p3["has_more"])

        # Default (no limit) preserves full backward-compatible listing
        j_all = self.client.get("/api/jobs?project_id=proj_p12").json()
        self.assertEqual(len(j_all["jobs"]), 5)
        self.assertFalse(j_all["has_more"])

    def test_retry_failed_cancelled_and_legacy_jobs_is_idempotent_and_concurrency_safe(self) -> None:
        mask_png = _make_png(color=(255, 255, 255, 255), size=64)
        mask_b64 = base64.b64encode(mask_png).decode("ascii")
        mask_hash = sha256_bytes(mask_png)
        out_b64 = self.png_b64
        worker_calls: list[str] = []
        worker_lock = threading.Lock()

        class _StubWorker(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                with worker_lock:
                    worker_calls.append(self.path)
                body = json.dumps(
                    {
                        "image_b64": out_b64,
                        "seed": 11,
                        "provider": "stub_worker",
                        "model": "stub_v1",
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _StubWorker)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp2:
                app2 = create_app(
                    data_dir=Path(tmp2),
                    gpu_worker_url=f"http://127.0.0.1:{port}",
                )
                with TestClient(app2) as c2:
                    store2: AssetLoomStore = app2.state.store
                    self.assertEqual(
                        c2.post(
                            "/api/projects",
                            json={
                                "project_id": "proj_retry",
                                "name": "Retry Test",
                                "style_guide_id": "sg_retry",
                                "cell_size": 256,
                                "fps": 12,
                            },
                        ).status_code,
                        201,
                    )
                    src_asset = c2.post(
                        "/api/projects/proj_retry/assets/import",
                        json={
                            "kind": "concept",
                            "image_b64": self.png_b64,
                            "prompt_raw": "base hero",
                            "seed": 1,
                        },
                    ).json()

                    # 1. Non-retryable queued / succeeded jobs return 409
                    queued = store2.create_job("proj_retry", "concept", {"prompt": "wait", "seed": 2})
                    self.assertEqual(c2.post(f"/api/jobs/{queued['job_id']}/retry").status_code, 409)

                    # 2. Cancelled job retry succeeds and is idempotent on repeat calls
                    cancelled = store2.cancel_job(queued["job_id"])
                    self.assertEqual(cancelled["status"], "cancelled")
                    r1 = c2.post(f"/api/jobs/{cancelled['job_id']}/retry")
                    r2 = c2.post(f"/api/jobs/{cancelled['job_id']}/retry")
                    self.assertEqual(r1.status_code, 202)
                    self.assertEqual(r2.status_code, 202)
                    self.assertEqual(r1.json()["job_id"], r2.json()["job_id"])
                    retried_id = r1.json()["job_id"]
                    self.assertEqual(r1.json()["retry_of_job_id"], cancelled["job_id"])

                    deadline = time.time() + 10.0
                    final_job = store2.get_job(retried_id)
                    while final_job["status"] in {"queued", "running"} and time.time() < deadline:
                        time.sleep(0.05)
                        final_job = store2.get_job(retried_id)
                    self.assertEqual(final_job["status"], "succeeded", msg=str(final_job))
                    self.assertEqual(c2.post(f"/api/jobs/{retried_id}/retry").status_code, 409)

                    # 3. Failed job concurrent retry across independent AssetLoomStore instances
                    failed = store2.create_job("proj_retry", "concept", {"prompt": "fail once", "seed": 3})
                    store2.update_job(failed["job_id"], status="failed", error_message="worker down")

                    def _retry_with_new_store(_: int) -> tuple[str, bool]:
                        s = AssetLoomStore(Path(tmp2))
                        j, created = s.retry_job(failed["job_id"])
                        return j["job_id"], created

                    with ThreadPoolExecutor(max_workers=6) as pool:
                        results = list(pool.map(_retry_with_new_store, range(6)))
                    ids = {r[0] for r in results}
                    created_count = sum(1 for r in results if r[1])
                    self.assertEqual(len(ids), 1)
                    self.assertEqual(created_count, 1)
                    failed_after = store2.get_job(failed["job_id"])
                    self.assertEqual(failed_after["retried_to_job_id"], next(iter(ids)))

                    # 4. Legacy failed inpaint job with inline mask_b64 and NULL retry columns
                    legacy_id = "job_legacy_inline_mask"
                    legacy_payload = json.dumps(
                        {
                            "job_type": "inpaint",
                            "prompt": "fix belt",
                            "source_asset_id": src_asset["asset_id"],
                            "mask_box": [16, 12, 48, 56],
                            "mask_b64": mask_b64,
                            "seed": 5,
                        }
                    )
                    with closing(sqlite3.connect(store2.db_path)) as conn:
                        conn.execute(
                            """
                            INSERT INTO jobs (
                                job_id, project_id, character_id, job_type, status, payload_json,
                                result_asset_id, error_message, retry_of_job_id, retried_to_job_id,
                                created_at, updated_at
                            ) VALUES (?, 'proj_retry', NULL, 'inpaint', 'failed', ?, NULL, 'legacy crash', NULL, NULL, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
                            """,
                            (legacy_id, legacy_payload),
                        )
                        conn.commit()
                    lr = c2.post(f"/api/jobs/{legacy_id}/retry")
                    self.assertEqual(lr.status_code, 202, msg=lr.text)
                    lr_job = lr.json()
                    self.assertEqual(lr_job["retry_of_job_id"], legacy_id)
                    self.assertNotIn("mask_b64", lr_job["payload"])
                    self.assertEqual(lr_job["payload"]["mask_blob_hash"], mask_hash)
                    self.assertEqual(store2.read_blob_verified(mask_hash), mask_png)

                    deadline = time.time() + 10.0
                    legacy_done = store2.get_job(lr_job["job_id"])
                    while legacy_done["status"] in {"queued", "running"} and time.time() < deadline:
                        time.sleep(0.05)
                        legacy_done = store2.get_job(lr_job["job_id"])
                    self.assertEqual(legacy_done["status"], "succeeded", msg=str(legacy_done))

                    with closing(sqlite3.connect(store2.db_path)) as conn:
                        retry_rows = conn.execute(
                            "SELECT COUNT(*) FROM jobs WHERE retry_of_job_id = ?",
                            (legacy_id,),
                        ).fetchone()[0]
                    self.assertEqual(retry_rows, 1)
                    self.assertEqual(worker_calls, ["/generate/concept", "/generate/inpaint"])
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()

"""Tests for P1-2: slim job payloads via blob refs, status-only SSE reconnect, and pagination."""
from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
import tempfile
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


if __name__ == "__main__":
    unittest.main()

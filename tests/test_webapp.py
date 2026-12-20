"""HTTP integration tests for AssetLoom Phase 0 loopback web pilot."""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

from prototype.webapp import AssetLoomHTTPServer


class TestAssetLoomWebApp(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.server = AssetLoomHTTPServer(("127.0.0.1", 0), data_dir=Path(self._tmp.name))
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=2)
        self._tmp.cleanup()

    def _get(self, path: str):
        req = urllib.request.Request(self.base_url + path, method="GET")
        with urllib.request.urlopen(req) as resp:
            return resp.status, dict(resp.headers), resp.read()

    def _post(self, path: str, payload: dict, origin: str | None = "DEFAULT"):
        headers = {"Content-Type": "application/json"}
        if origin == "DEFAULT":
            headers["Origin"] = self.base_url
        elif origin is not None:
            headers["Origin"] = origin
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.base_url + path, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req) as resp:
                return resp.status, dict(resp.headers), json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, dict(err.headers), json.loads(err.read().decode("utf-8"))

    def test_index_html_vietnamese_mock_and_no_cdn(self) -> None:
        status, headers, body = self._get("/")
        self.assertEqual(status, 200)
        self.assertNotIn("Access-Control-Allow-Origin", headers)
        text = body.decode("utf-8")
        self.assertIn("MOCK OFFLINE", text)
        self.assertNotIn("https://", text)
        self.assertNotIn("cdn.", text.lower())

    def test_security_loopback_origin_and_id_validation(self) -> None:
        with self.assertRaises(ValueError):
            AssetLoomHTTPServer(("0.0.0.0", 0), data_dir=Path(self._tmp.name))

        # Missing Origin rejected
        code, headers, _ = self._post("/api/draft", {"project_id": "proj_cel", "prompt": "x", "seed": 1}, origin=None)
        self.assertEqual(code, 403)
        self.assertNotIn("Access-Control-Allow-Origin", headers)

        # Foreign Origin rejected
        code, _, _ = self._post(
            "/api/draft",
            {"project_id": "proj_cel", "prompt": "x", "seed": 1},
            origin="http://evil.example",
        )
        self.assertEqual(code, 403)

        # Path traversal ID rejected
        code, _, _ = self._post("/api/approve", {"asset_id": "../secret"})
        self.assertEqual(code, 400)

    def test_full_flow_two_profiles_isolated_and_verified(self) -> None:
        configs = [
            ("proj_cel", 256, "attack", [40, 40, 120, 120]),
            ("proj_chibi", 128, "skill", [20, 20, 64, 64]),
        ]
        seen_master_ids = {}

        for pid, expected_size, action, mask_box in configs:
            # 1. Create draft
            code, _, res = self._post("/api/draft", {"project_id": pid, "prompt": f"hero {pid}", "seed": 11})
            self.assertEqual(code, 201)
            draft = res["asset"]
            self.assertEqual(draft["status"], "draft")
            self.assertEqual(draft["width"], expected_size)

            # 2. Exporting draft must fail; pose from unapproved master must fail
            code, _, _ = self._post("/api/export", {"asset_id": draft["asset_id"]})
            self.assertEqual(code, 400)
            code, _, _ = self._post(
                "/api/pose",
                {"master_asset_id": draft["asset_id"], "action": action, "prompt": "swing", "seed": 22},
            )
            self.assertEqual(code, 400)

            # 3. Approve master
            code, _, res = self._post("/api/approve", {"asset_id": draft["asset_id"]})
            self.assertEqual(code, 200)
            master = res["asset"]
            self.assertEqual(master["status"], "approved")
            seen_master_ids[pid] = master["asset_id"]

            # 4. Masked edit preserves every RGBA pixel outside mask_box
            code, _, res = self._post(
                "/api/edit",
                {"source_asset_id": master["asset_id"], "mask_box": mask_box, "prompt": "recolor", "seed": 33},
            )
            self.assertEqual(code, 201)
            edited = res["asset"]

            _, _, orig_bytes = self._get(f"/api/assets/{master['asset_id']}/image")
            _, _, edit_bytes = self._get(f"/api/assets/{edited['asset_id']}/image")
            orig_img = Image.open(io.BytesIO(orig_bytes)).convert("RGBA")
            edit_img = Image.open(io.BytesIO(edit_bytes)).convert("RGBA")
            self.assertEqual(orig_img.size, (expected_size, expected_size))
            x0, y0, x1, y1 = mask_box
            opx, epx = orig_img.load(), edit_img.load()
            for y in range(expected_size):
                for x in range(expected_size):
                    if not (x0 <= x < x1 and y0 <= y < y1):
                        self.assertEqual(opx[x, y], epx[x, y])

            # 5. Pose binds immutable master_rev & master_sha256 even after edit
            code, _, res = self._post(
                "/api/pose",
                {
                    "master_asset_id": master["asset_id"],
                    "action": action,
                    "prompt": "strike",
                    "seed": 44,
                    "prev_frame_id": edited["asset_id"],
                },
            )
            self.assertEqual(code, 201)
            pose_draft = res["asset"]
            self.assertEqual(pose_draft["master_rev"], master["master_rev"])
            self.assertEqual(pose_draft["master_sha256"], master["master_sha256"])

            # Exporting pose draft must fail
            code, _, _ = self._post("/api/export", {"asset_id": pose_draft["asset_id"]})
            self.assertEqual(code, 400)

            # 6. Approve pose & export PNG RGBA + Manifest
            code, _, res = self._post("/api/approve", {"asset_id": pose_draft["asset_id"]})
            self.assertEqual(code, 200)
            pose_approved = res["asset"]

            code, _, exp = self._post("/api/export", {"asset_id": pose_approved["asset_id"]})
            self.assertEqual(code, 201)

            status, _, png_bytes = self._get(exp["png_url"])
            self.assertEqual(status, 200)
            status, _, man_bytes = self._get(exp["manifest_url"])
            self.assertEqual(status, 200)

            manifest = json.loads(man_bytes.decode("utf-8"))
            self.assertEqual(manifest["sprite"]["file_sha256"], hashlib.sha256(png_bytes).hexdigest())
            self.assertEqual(manifest["master_sha256"], master["master_sha256"])
            img = Image.open(io.BytesIO(png_bytes))
            self.assertEqual(img.mode, "RGBA")
            self.assertEqual(img.size, (expected_size, expected_size))
            self.assertEqual(img.getchannel("A").getextrema(), (0, 255))

        # 7. Verify profile isolation (switching profile does not mix assets/exports)
        _, _, st_cel_raw = self._get("/api/state?project_id=proj_cel")
        _, _, st_chibi_raw = self._get("/api/state?project_id=proj_chibi")
        st_cel = json.loads(st_cel_raw.decode("utf-8"))
        st_chibi = json.loads(st_chibi_raw.decode("utf-8"))
        cel_ids = {a["asset_id"] for a in st_cel["assets"]}
        chibi_ids = {a["asset_id"] for a in st_chibi["assets"]}
        self.assertTrue(cel_ids.isdisjoint(chibi_ids))
        self.assertIn(seen_master_ids["proj_cel"], cel_ids)
        self.assertNotIn(seen_master_ids["proj_chibi"], cel_ids)


if __name__ == "__main__":
    unittest.main()

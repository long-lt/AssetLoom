"""Focused tests for P0 (1): approved Character Master kind and lineage enforcement.

Covers Pose, Inpaint, QA, Character Bible, and Atlas endpoints plus replay:
- Enforces approved `character_master` kind where required.
- Enforces same-project and same-character lineage across both reference and source assets.
- Explicitly preserves valid legacy missing lineage (`character_id=None`).
- Rejects cross-project, cross-character, draft, and wrong-kind inputs synchronously
  with HTTP 400 and zero GPU worker calls.
"""
from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from typing import Any, Dict, List, Optional, Tuple

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app import create_app
from backend.storage import AssetLoomStore


def _make_png(color: Tuple[int, int, int, int] = (45, 95, 160, 255), size: int = 64) -> bytes:
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    draw.rectangle((16, 12, size - 16, size - 8), fill=color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


class _StubWorkerServer:
    """In-process loopback HTTP stub recording all calls without GPU or network."""

    def __init__(self) -> None:
        self.requests: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._png_b64 = _b64(_make_png((70, 130, 180, 255)))
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8"))
                with parent._lock:
                    parent.requests.append({"path": self.path, "body": body})
                out_b64 = body.get("image_b64") or parent._png_b64
                resp = json.dumps(
                    {
                        "image_b64": out_b64,
                        "seed": body.get("seed", 42),
                        "provider": "stub_worker",
                        "model": "stub_sdxl_v1",
                        "negative_prompt": body.get("negative_prompt", ""),
                        "pose_prompt_used": body.get("prompt", ""),
                        "workflow_version": "stub_v1",
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        self._server = HTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def clear(self) -> None:
        with self._lock:
            self.requests.clear()

    def count(self) -> int:
        with self._lock:
            return len(self.requests)

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


class TestLineageEnforcement(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)
        self.worker = _StubWorkerServer()
        self.app = create_app(
            data_dir=self.data_dir,
            gpu_worker_url=self.worker.url,
        )
        self.client_ctx = TestClient(self.app)
        self.client = self.client_ctx.__enter__()
        self.store: AssetLoomStore = self.app.state.store
        self.png_bytes = _make_png()
        self.png_b64 = _b64(self.png_bytes)

        for pid in ("proj_a", "proj_b"):
            r = self.client.post(
                "/api/projects",
                json={
                    "project_id": pid,
                    "name": f"Project {pid}",
                    "style_guide_id": "sg_test",
                    "cell_size": 256,
                    "fps": 12,
                },
            )
            self.assertEqual(r.status_code, 201)

    def tearDown(self) -> None:
        self.client_ctx.__exit__(None, None, None)
        self.worker.close()
        self._tmp.cleanup()

    def _import_asset(
        self,
        project_id: str,
        *,
        kind: str = "concept",
        character_id: Optional[str] = None,
        action: Optional[str] = None,
        parent_version_id: Optional[str] = None,
        reference_frame_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "kind": kind,
            "image_b64": self.png_b64,
            "prompt_raw": "hero sprite",
            "seed": 7,
        }
        if character_id is not None:
            payload["character_id"] = character_id
        if action is not None:
            payload["action"] = action
        if parent_version_id is not None:
            payload["parent_version_id"] = parent_version_id
        if reference_frame_id is not None:
            payload["reference_frame_id"] = reference_frame_id
        r = self.client.post(f"/api/projects/{project_id}/assets/import", json=payload)
        self.assertEqual(r.status_code, 201, r.text)
        return r.json()

    def _approve(self, asset_id: str, character_id: Optional[str] = None) -> Dict[str, Any]:
        body = {"character_id": character_id} if character_id is not None else None
        r = self.client.post(f"/api/assets/{asset_id}/approve", json=body)
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def _wait_job(self, job_id: str, timeout: float = 5.0) -> Dict[str, Any]:
        deadline = time.time() + timeout
        while time.time() < deadline:
            r = self.client.get(f"/api/jobs/{job_id}")
            self.assertEqual(r.status_code, 200)
            data = r.json()
            if data["status"] in {"succeeded", "failed", "cancelled"}:
                return data
            time.sleep(0.02)
        self.fail(f"Job {job_id} did not finish within {timeout}s")

    def _force_asset_status_kind(
        self,
        asset_id: str,
        *,
        status: str,
        kind: str,
        character_id: Optional[str] = "KEEP",
        master_sha256: Optional[str] = "KEEP",
    ) -> None:
        updates = ["status = ?", "kind = ?"]
        params: List[Any] = [status, kind]
        if character_id != "KEEP":
            updates.append("character_id = ?")
            params.append(character_id)
        if master_sha256 != "KEEP":
            updates.append("master_sha256 = ?")
            params.append(master_sha256)
        params.append(asset_id)
        with self.store._connect() as conn:
            conn.execute(
                f"UPDATE asset_versions SET {', '.join(updates)} WHERE asset_id = ?",
                tuple(params),
            )

    # --- 1. Pose ---

    def test_pose_valid_and_rejections(self) -> None:
        draft_concept = self._import_asset("proj_a", kind="concept", character_id="VN-029")
        draft_master = self._import_asset("proj_a", kind="character_master", character_id="VN-029")
        master_c1 = self._approve(draft_concept["asset_id"])
        self.assertEqual(master_c1["kind"], "character_master")

        pose_draft_c1 = self._import_asset(
            "proj_a", kind="pose", character_id="VN-029", action="attack"
        )
        approved_pose_c1 = self._approve(pose_draft_c1["asset_id"])
        self.assertEqual(approved_pose_c1["kind"], "pose")

        draft_c2 = self._import_asset("proj_a", kind="concept", character_id="VN-002")
        master_c2 = self._approve(draft_c2["asset_id"])
        ref_c2 = self._import_asset("proj_a", kind="pose", character_id="VN-002", action="idle")

        draft_b = self._import_asset("proj_b", kind="concept", character_id="VN-029")
        master_b = self._approve(draft_b["asset_id"])
        ref_b = self._import_asset("proj_b", kind="pose", character_id="VN-029", action="idle")

        # Valid approved character_master + same-project/same-character reference_frame_id
        r_ok = self.client.post(
            "/api/projects/proj_a/jobs",
            json={
                "job_type": "pose",
                "character_id": "VN-029",
                "master_asset_id": master_c1["asset_id"],
                "reference_frame_id": pose_draft_c1["asset_id"],
                "action": "attack",
                "prompt": "general swinging sword",
            },
        )
        self.assertEqual(r_ok.status_code, 202, r_ok.text)
        done = self._wait_job(r_ok.json()["job_id"])
        self.assertEqual(done["status"], "succeeded", done.get("error_message"))
        self.assertEqual(done["character_id"], "VN-029")
        self.assertEqual(self.worker.count(), 1)

        self.worker.clear()
        bad_cases = [
            ("draft concept master", {"master_asset_id": draft_concept["asset_id"], "character_id": "VN-029"}),
            ("draft character_master", {"master_asset_id": draft_master["asset_id"], "character_id": "VN-029"}),
            ("approved pose wrong kind", {"master_asset_id": approved_pose_c1["asset_id"], "character_id": "VN-029"}),
            ("cross-project master", {"master_asset_id": master_b["asset_id"], "character_id": "VN-029"}),
            ("cross-character master", {"master_asset_id": master_c2["asset_id"], "character_id": "VN-029"}),
            (
                "cross-project reference_frame_id",
                {
                    "master_asset_id": master_c1["asset_id"],
                    "character_id": "VN-029",
                    "reference_frame_id": ref_b["asset_id"],
                },
            ),
            (
                "cross-character reference_frame_id explicit",
                {
                    "master_asset_id": master_c1["asset_id"],
                    "character_id": "VN-029",
                    "reference_frame_id": ref_c2["asset_id"],
                },
            ),
            (
                "cross-character reference_frame_id inferred from master",
                {
                    "master_asset_id": master_c1["asset_id"],
                    "reference_frame_id": ref_c2["asset_id"],
                },
            ),
        ]
        for label, extra in bad_cases:
            with self.subTest(label=label):
                payload = {"job_type": "pose", "action": "attack", "prompt": "hero pose", **extra}
                r = self.client.post("/api/projects/proj_a/jobs", json=payload)
                self.assertEqual(r.status_code, 400, f"{label}: {r.status_code} {r.text}")
        self.assertEqual(self.worker.count(), 0)

    def test_pose_legacy_missing_lineage_acceptance_and_rejection(self) -> None:
        legacy_draft = self._import_asset("proj_a", kind="concept", character_id=None)
        legacy_master = self._approve(legacy_draft["asset_id"])
        self.assertIsNone(legacy_master["character_id"])
        unrelated_legacy_ref = self._import_asset("proj_a", kind="pose", character_id=None, action="idle")

        c1_draft = self._import_asset("proj_a", kind="concept", character_id="VN-029")
        c1_master = self._approve(c1_draft["asset_id"])
        c1_ref = self._import_asset("proj_a", kind="pose", character_id="VN-029", action="idle")

        # Legacy null-character ref with verified lineage back to c1_master (via parent_version_id)
        verified_legacy_ref = self._import_asset(
            "proj_a",
            kind="pose",
            character_id=None,
            action="idle",
            parent_version_id=c1_master["asset_id"],
        )
        self._force_asset_status_kind(verified_legacy_ref["asset_id"], status="draft", kind="pose", character_id=None)

        # Legacy null-character master bound in Character Bible for VN-029
        bible_legacy_master = self._approve(self._import_asset("proj_a", kind="concept", character_id=None)["asset_id"])
        cb = self.client.post(
            "/api/projects/proj_a/characters",
            json={
                "character_id": "VN-029",
                "name": "Hero One",
                "canonical_prompt": "hero armor",
                "master_asset_id": bible_legacy_master["asset_id"],
            },
        )
        self.assertEqual(cb.status_code, 201, cb.text)

        # Valid explicit project-level legacy & verified-lineage legacy cases
        ok_cases = [
            ("all project-level legacy None", legacy_master["asset_id"], unrelated_legacy_ref["asset_id"], None, None),
            ("bible-bound legacy master with char", bible_legacy_master["asset_id"], None, "VN-029", "VN-029"),
            ("c1 master with verified legacy ref", c1_master["asset_id"], verified_legacy_ref["asset_id"], None, "VN-029"),
        ]
        for label, mid, rid, cid, expected_cid in ok_cases:
            with self.subTest(label=label):
                payload: Dict[str, Any] = {
                    "job_type": "pose",
                    "master_asset_id": mid,
                    "action": "idle",
                    "prompt": "standing hero",
                }
                if rid is not None:
                    payload["reference_frame_id"] = rid
                if cid is not None:
                    payload["character_id"] = cid
                r = self.client.post("/api/projects/proj_a/jobs", json=payload)
                self.assertEqual(r.status_code, 202, f"{label}: {r.text}")
                done = self._wait_job(r.json()["job_id"])
                self.assertEqual(done["status"], "succeeded", done.get("error_message"))
                self.assertEqual(done["character_id"], expected_cid)

        # Rejections: null character_id must NOT establish ownership for a named character,
        # and named-character ref must NOT attach to an unscoped project-level legacy master.
        self.worker.clear()
        bad_cases = [
            ("unrelated legacy master with named char", legacy_master["asset_id"], None, "VN-029"),
            ("c1 master with unrelated legacy ref", c1_master["asset_id"], unrelated_legacy_ref["asset_id"], None),
            ("project-level legacy master with named ref", legacy_master["asset_id"], c1_ref["asset_id"], None),
        ]
        for label, mid, rid, cid in bad_cases:
            with self.subTest(label=label):
                payload = {
                    "job_type": "pose",
                    "master_asset_id": mid,
                    "action": "idle",
                    "prompt": "standing hero",
                }
                if rid is not None:
                    payload["reference_frame_id"] = rid
                if cid is not None:
                    payload["character_id"] = cid
                r = self.client.post("/api/projects/proj_a/jobs", json=payload)
                self.assertEqual(r.status_code, 400, f"{label}: {r.status_code} {r.text}")
        self.assertEqual(self.worker.count(), 0)

    def test_historical_pose_replay_keeps_original_approved_master(self) -> None:
        master_v1 = self._approve(self._import_asset("proj_a", kind="concept", character_id="VN-029")["asset_id"])
        self.assertEqual(master_v1["master_rev"], 1)

        # Generate a draft pose from master_v1, then approve it (approved_pose.parent_version_id -> draft_pose)
        r_pose = self.client.post(
            "/api/projects/proj_a/jobs",
            json={
                "job_type": "pose",
                "character_id": "VN-029",
                "master_asset_id": master_v1["asset_id"],
                "action": "attack",
                "prompt": "general swinging sword",
            },
        )
        self.assertEqual(r_pose.status_code, 202, r_pose.text)
        pose_job = self._wait_job(r_pose.json()["job_id"])
        self.assertEqual(pose_job["status"], "succeeded", pose_job.get("error_message"))
        draft_pose_id = pose_job["result_asset_id"]
        approved_pose = self._approve(draft_pose_id)
        self.assertEqual(approved_pose["kind"], "pose")
        self.assertEqual(approved_pose["parent_version_id"], draft_pose_id)

        # Approve a newer master_v2 (master_rev=2) for the same character
        master_v2 = self._approve(self._import_asset("proj_a", kind="concept", character_id="VN-029")["asset_id"])
        self.assertEqual(master_v2["master_rev"], 2)

        # Replay approved_pose: must resolve back to master_v1 (NOT draft_pose and NOT master_v2)
        r_replay = self.client.post(f"/api/assets/{approved_pose['asset_id']}/replay")
        self.assertEqual(r_replay.status_code, 202, r_replay.text)
        replay_job = self._wait_job(r_replay.json()["job_id"])
        self.assertEqual(replay_job["status"], "succeeded", replay_job.get("error_message"))
        self.assertEqual(replay_job["payload"]["master_asset_id"], master_v1["asset_id"])
        replayed = self.store.get_asset(replay_job["result_asset_id"])
        self.assertEqual(replayed["parent_version_id"], master_v1["asset_id"])
        self.assertEqual(replayed["master_rev"], 1)

    def test_replay_pose_validates_and_propagates_reference_frame(self) -> None:
        master_c1 = self._approve(self._import_asset("proj_a", kind="concept", character_id="VN-029")["asset_id"])
        ref_c1 = self._import_asset("proj_a", kind="pose", character_id="VN-029", action="idle")
        ref_c2 = self._import_asset("proj_a", kind="pose", character_id="VN-002", action="idle")

        good_pose = self._import_asset(
            "proj_a",
            kind="pose",
            character_id="VN-029",
            action="attack",
            parent_version_id=master_c1["asset_id"],
            reference_frame_id=ref_c1["asset_id"],
        )
        r_ok = self.client.post(f"/api/assets/{good_pose['asset_id']}/replay")
        self.assertEqual(r_ok.status_code, 202, r_ok.text)
        done = self._wait_job(r_ok.json()["job_id"])
        self.assertEqual(done["status"], "succeeded", done.get("error_message"))
        self.assertEqual(done["payload"]["reference_frame_id"], ref_c1["asset_id"])
        replayed_asset = self.store.get_asset(done["result_asset_id"])
        self.assertEqual(replayed_asset["reference_frame_id"], ref_c1["asset_id"])
        self.assertIsNotNone(self.worker.requests[-1]["body"]["reference_frame_b64"])

        self.worker.clear()
        bad_pose = self._import_asset(
            "proj_a",
            kind="pose",
            character_id="VN-029",
            action="attack",
            parent_version_id=master_c1["asset_id"],
            reference_frame_id=ref_c2["asset_id"],
        )
        r_bad = self.client.post(f"/api/assets/{bad_pose['asset_id']}/replay")
        self.assertEqual(r_bad.status_code, 400, r_bad.text)
        self.assertEqual(self.worker.count(), 0)

    # --- 2. Inpaint ---

    def test_inpaint_lineage_enforcement(self) -> None:
        src_c1 = self._import_asset("proj_a", kind="concept", character_id="VN-029")
        src_c2 = self._import_asset("proj_a", kind="concept", character_id="VN-002")
        src_legacy = self._import_asset("proj_a", kind="concept", character_id=None)
        src_b = self._import_asset("proj_b", kind="concept", character_id="VN-029")

        # Valid same-project/same-character
        r_ok = self.client.post(
            "/api/projects/proj_a/jobs",
            json={
                "job_type": "inpaint",
                "character_id": "VN-029",
                "source_asset_id": src_c1["asset_id"],
                "mask_box": [16, 16, 48, 48],
                "prompt": "gold emblem",
            },
        )
        self.assertEqual(r_ok.status_code, 202, r_ok.text)
        self.assertEqual(self._wait_job(r_ok.json()["job_id"])["status"], "succeeded")

        # Explicit project-level legacy & asset-inferred lineage
        for label, sid, cid, expected_cid in [
            ("all project-level legacy None", src_legacy["asset_id"], None, None),
            ("c1 src with no char", src_c1["asset_id"], None, "VN-029"),
        ]:
            with self.subTest(label=label):
                payload: Dict[str, Any] = {
                    "job_type": "inpaint",
                    "source_asset_id": sid,
                    "mask_box": [16, 16, 48, 48],
                    "prompt": "belt buckle",
                }
                if cid is not None:
                    payload["character_id"] = cid
                r = self.client.post("/api/projects/proj_a/jobs", json=payload)
                self.assertEqual(r.status_code, 202, r.text)
                done = self._wait_job(r.json()["job_id"])
                self.assertEqual(done["status"], "succeeded", done.get("error_message"))
                self.assertEqual(done["character_id"], expected_cid)

        self.worker.clear()
        for label, sid in [
            ("cross-project", src_b["asset_id"]),
            ("cross-character", src_c2["asset_id"]),
            ("unrelated null-char source with named char", src_legacy["asset_id"]),
        ]:
            with self.subTest(label=label):
                r = self.client.post(
                    "/api/projects/proj_a/jobs",
                    json={
                        "job_type": "inpaint",
                        "character_id": "VN-029",
                        "source_asset_id": sid,
                        "mask_box": [16, 16, 48, 48],
                        "prompt": "bad edit",
                    },
                )
                self.assertEqual(r.status_code, 400, f"{label}: {r.text}")
        self.assertEqual(self.worker.count(), 0)

    # --- 3. QA ---

    def test_qa_reference_lineage_enforcement(self) -> None:
        a_c1 = self._import_asset("proj_a", kind="concept", character_id="VN-029")
        ref_c1 = self._import_asset("proj_a", kind="concept", character_id="VN-029")
        ref_c2 = self._import_asset("proj_a", kind="concept", character_id="VN-002")
        a_legacy = self._import_asset("proj_a", kind="concept", character_id=None)
        ref_legacy = self._import_asset("proj_a", kind="concept", character_id=None)
        ref_b = self._import_asset("proj_b", kind="concept", character_id="VN-029")

        # Valid same-project/same-character
        self.assertEqual(
            self.client.post(
                f"/api/assets/{a_c1['asset_id']}/qa",
                json={"reference_asset_id": ref_c1["asset_id"]},
            ).status_code,
            200,
        )
        # Explicit project-level legacy (None vs None) is allowed
        self.assertEqual(
            self.client.post(
                f"/api/assets/{a_legacy['asset_id']}/qa",
                json={"reference_asset_id": ref_legacy["asset_id"]},
            ).status_code,
            200,
        )
        # Verified-lineage legacy reference (derived from a_c1) is allowed
        ref_verified = self._import_asset(
            "proj_a",
            kind="concept",
            character_id=None,
            parent_version_id=a_c1["asset_id"],
        )
        self._force_asset_status_kind(ref_verified["asset_id"], status="draft", kind="concept", character_id=None)
        self.assertEqual(
            self.client.post(
                f"/api/assets/{a_c1['asset_id']}/qa",
                json={"reference_asset_id": ref_verified["asset_id"]},
            ).status_code,
            200,
        )
        # Reject cross-project, cross-character, unrelated null-char ref, and named ref on unscoped legacy asset
        for label, aid, rid in [
            ("cross-project", a_c1["asset_id"], ref_b["asset_id"]),
            ("cross-character", a_c1["asset_id"], ref_c2["asset_id"]),
            ("named asset with unrelated null-char ref", a_c1["asset_id"], ref_legacy["asset_id"]),
            ("unscoped legacy asset with named ref", a_legacy["asset_id"], ref_c1["asset_id"]),
        ]:
            with self.subTest(label=label):
                self.assertEqual(
                    self.client.post(
                        f"/api/assets/{aid}/qa",
                        json={"reference_asset_id": rid},
                    ).status_code,
                    400,
                )

    # --- 4. Character Bible ---

    def test_character_bible_lineage_and_kind_enforcement(self) -> None:
        draft_c1 = self._import_asset("proj_a", kind="concept", character_id="VN-029")
        master_c1 = self._approve(draft_c1["asset_id"])
        turn_c1 = self._import_asset("proj_a", kind="concept", character_id="VN-029")
        pose_c1 = self._approve(
            self._import_asset("proj_a", kind="pose", character_id="VN-029", action="idle")["asset_id"]
        )

        master_c2 = self._approve(self._import_asset("proj_a", kind="concept", character_id="VN-002")["asset_id"])
        turn_c2 = self._import_asset("proj_a", kind="concept", character_id="VN-002")

        master_b = self._approve(self._import_asset("proj_b", kind="concept", character_id="VN-029")["asset_id"])
        turn_b = self._import_asset("proj_b", kind="concept", character_id="VN-029")

        legacy_master = self._approve(self._import_asset("proj_a", kind="concept", character_id=None)["asset_id"])
        unrelated_legacy_turn = self._import_asset("proj_a", kind="concept", character_id=None)
        verified_legacy_turn = self._import_asset(
            "proj_a",
            kind="concept",
            character_id=None,
            parent_version_id=legacy_master["asset_id"],
        )

        # Valid approved character_master + same-character turnarounds
        r_ok = self.client.post(
            "/api/projects/proj_a/characters",
            json={
                "character_id": "VN-029",
                "name": "Hero One",
                "canonical_prompt": "hero armor",
                "master_asset_id": master_c1["asset_id"],
                "turnaround_asset_ids": [turn_c1["asset_id"]],
            },
        )
        self.assertEqual(r_ok.status_code, 201, r_ok.text)

        # Legacy master adoption + turnaround with verified lineage to that master is allowed
        r_leg = self.client.post(
            "/api/projects/proj_a/characters",
            json={
                "character_id": "VN-099",
                "name": "Legacy Hero",
                "canonical_prompt": "legacy armor",
                "master_asset_id": legacy_master["asset_id"],
                "turnaround_asset_ids": [verified_legacy_turn["asset_id"]],
            },
        )
        self.assertEqual(r_leg.status_code, 201, r_leg.text)

        bad_cases = [
            ("draft master", {"master_asset_id": draft_c1["asset_id"]}),
            ("approved pose wrong kind", {"master_asset_id": pose_c1["asset_id"]}),
            ("cross-project master", {"master_asset_id": master_b["asset_id"]}),
            ("cross-character master", {"master_asset_id": master_c2["asset_id"]}),
            ("cross-project turnaround", {"turnaround_asset_ids": [turn_b["asset_id"]]}),
            ("cross-character turnaround", {"turnaround_asset_ids": [turn_c2["asset_id"]]}),
            ("unrelated null-char turnaround", {"turnaround_asset_ids": [unrelated_legacy_turn["asset_id"]]}),
        ]
        for label, extra in bad_cases:
            with self.subTest(label=label):
                payload: Dict[str, Any] = {
                    "character_id": "VN-029",
                    "name": "Hero One",
                    "canonical_prompt": "hero armor",
                    **extra,
                }
                r = self.client.post("/api/projects/proj_a/characters", json=payload)
                self.assertEqual(r.status_code, 400, f"{label}: {r.status_code} {r.text}")

    # --- 5. Atlas ---

    def test_atlas_lineage_and_kind_enforcement(self) -> None:
        draft_c1 = self._import_asset("proj_a", kind="concept", character_id="VN-029")
        master_c1 = self._approve(draft_c1["asset_id"])
        pose_draft_c1 = self._import_asset("proj_a", kind="pose", character_id="VN-029", action="attack")
        pose_approved_c1 = self._approve(pose_draft_c1["asset_id"])

        master_c2 = self._approve(self._import_asset("proj_a", kind="concept", character_id="VN-002")["asset_id"])
        pose_c2 = self._approve(
            self._import_asset("proj_a", kind="pose", character_id="VN-002", action="attack")["asset_id"]
        )

        master_b = self._approve(self._import_asset("proj_b", kind="concept", character_id="VN-029")["asset_id"])
        pose_b = self._approve(
            self._import_asset("proj_b", kind="pose", character_id="VN-029", action="attack")["asset_id"]
        )

        legacy_master = self._approve(self._import_asset("proj_a", kind="concept", character_id=None)["asset_id"])
        unrelated_legacy_pose = self._approve(
            self._import_asset("proj_a", kind="pose", character_id=None, action="idle")["asset_id"]
        )
        # Legacy null-character approved pose with verified lineage to master_c1 (via master_sha256)
        verified_legacy_pose = self._approve(
            self._import_asset(
                "proj_a",
                kind="pose",
                character_id=None,
                action="hit",
                parent_version_id=master_c1["asset_id"],
            )["asset_id"]
        )
        self._force_asset_status_kind(
            verified_legacy_pose["asset_id"],
            status="approved",
            kind="pose",
            character_id=None,
            master_sha256=master_c1["master_sha256"],
        )
        # Legacy approved edit clip frame with verified lineage to master_c1
        legacy_approved_edit = self._import_asset(
            "proj_a",
            kind="edit",
            character_id="VN-029",
            parent_version_id=master_c1["asset_id"],
        )
        self._force_asset_status_kind(legacy_approved_edit["asset_id"], status="approved", kind="edit")

        # Simulate legacy DB row with status='approved' and wrong kind='concept'
        wrong_kind_clip = self._import_asset("proj_a", kind="concept", character_id="VN-029")
        self._force_asset_status_kind(wrong_kind_clip["asset_id"], status="approved", kind="concept")

        # Valid approved character_master + approved pose, master, and legacy approved edit clips
        r_ok = self.client.post(
            "/api/projects/proj_a/atlas",
            json={
                "asset_id": master_c1["asset_id"],
                "character_id": "VN-029",
                "character_name": "Hero One",
                "cell_size": 256,
                "clip_asset_ids": {
                    "idle": [master_c1["asset_id"]],
                    "attack": [pose_approved_c1["asset_id"]],
                    "hit": [legacy_approved_edit["asset_id"]],
                },
            },
        )
        self.assertEqual(r_ok.status_code, 201, r_ok.text)

        # Explicit project-level legacy (all None) is allowed
        r_leg1 = self.client.post(
            "/api/projects/proj_a/atlas",
            json={
                "asset_id": legacy_master["asset_id"],
                "cell_size": 256,
                "clip_asset_ids": {"idle": [legacy_master["asset_id"], unrelated_legacy_pose["asset_id"]]},
            },
        )
        self.assertEqual(r_leg1.status_code, 201, r_leg1.text)
        # Verified-lineage legacy null-character pose clip against c1 master is allowed
        r_leg2 = self.client.post(
            "/api/projects/proj_a/atlas",
            json={
                "asset_id": master_c1["asset_id"],
                "cell_size": 256,
                "clip_asset_ids": {"idle": [verified_legacy_pose["asset_id"]]},
            },
        )
        self.assertEqual(r_leg2.status_code, 201, r_leg2.text)

        bad_cases = [
            ("draft base asset", {"asset_id": draft_c1["asset_id"]}),
            ("approved pose wrong kind base asset", {"asset_id": pose_approved_c1["asset_id"]}),
            ("cross-project base asset", {"asset_id": master_b["asset_id"]}),
            ("cross-character base asset", {"asset_id": master_c2["asset_id"], "character_id": "VN-029"}),
            (
                "unrelated null-char base asset with named body.character_id",
                {"asset_id": legacy_master["asset_id"], "character_id": "VN-029"},
            ),
            (
                "named base asset with unrelated null-char clip frame",
                {
                    "asset_id": master_c1["asset_id"],
                    "clip_asset_ids": {"idle": [unrelated_legacy_pose["asset_id"]]},
                },
            ),
            (
                "project-level legacy base asset with named clip frame",
                {
                    "asset_id": legacy_master["asset_id"],
                    "clip_asset_ids": {"idle": [pose_approved_c1["asset_id"]]},
                },
            ),
            (
                "draft clip frame",
                {"asset_id": master_c1["asset_id"], "clip_asset_ids": {"attack": [pose_draft_c1["asset_id"]]}},
            ),
            (
                "cross-project clip frame",
                {"asset_id": master_c1["asset_id"], "clip_asset_ids": {"attack": [pose_b["asset_id"]]}},
            ),
            (
                "cross-character clip frame vs body.character_id",
                {
                    "asset_id": legacy_master["asset_id"],
                    "character_id": "VN-029",
                    "clip_asset_ids": {"attack": [pose_c2["asset_id"]]},
                },
            ),
            (
                "cross-character clip frame vs asset.character_id",
                {
                    "asset_id": master_c1["asset_id"],
                    "clip_asset_ids": {"attack": [pose_c2["asset_id"]]},
                },
            ),
            (
                "mixed characters across clips with legacy base master",
                {
                    "asset_id": legacy_master["asset_id"],
                    "clip_asset_ids": {
                        "idle": [pose_approved_c1["asset_id"]],
                        "attack": [pose_c2["asset_id"]],
                    },
                },
            ),
            (
                "wrong-kind approved clip frame",
                {
                    "asset_id": master_c1["asset_id"],
                    "clip_asset_ids": {"idle": [wrong_kind_clip["asset_id"]]},
                },
            ),
        ]
        for label, payload in bad_cases:
            with self.subTest(label=label):
                r = self.client.post(
                    "/api/projects/proj_a/atlas",
                    json={"cell_size": 256, **payload},
                )
                self.assertEqual(r.status_code, 400, f"{label}: {r.status_code} {r.text}")


if __name__ == "__main__":
    unittest.main()

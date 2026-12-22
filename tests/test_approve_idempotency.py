"""Disposable-data regression tests for P0-2: atomic, idempotent draft approval.

Verifies:
- Re-approving the same draft via store or HTTP API returns the exact same
  approved ``asset_id`` with a single ``master_rev`` increment.
- Distinct drafts with identical PNG bytes (``file_hash``) remain separate
  approved versions with sequential ``master_rev`` values.
- Concurrent approval of the same draft across independent ``AssetLoomStore``
  instances is atomic and idempotent (one approved row, one revision increment).
- Concurrent approval of distinct identical-pixel drafts across independent
  ``AssetLoomStore`` instances assigns distinct IDs and contiguous revisions.
- Legacy SQLite schemas migrate cleanly and legacy DBs containing historical
  duplicate approvals remain readable and preserve historical rows intact.
"""
from __future__ import annotations

import io
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from typing import Dict, List, Tuple

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app import create_app
from backend.storage import AssetLoomStore, sha256_bytes, utc_now


def _make_png(color: Tuple[int, int, int, int] = (45, 95, 160, 255), size: int = 64) -> bytes:
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(im).rectangle((16, 12, size - 16, size - 8), fill=color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


class TestApproveIdempotency(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)
        self.png_bytes = _make_png()
        self.store = AssetLoomStore(self.data_dir)
        self.store.create_project(
            project_id="proj_idem",
            name="Idempotency Project",
            style_guide_id="sg_idem",
            cell_size=256,
            fps=12,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _create_draft(
        self,
        *,
        kind: str = "concept",
        character_id: str | None = "VN-029",
        action: str | None = None,
        prompt: str = "hero sprite",
        png_bytes: bytes | None = None,
    ) -> Dict:
        return self.store.create_asset_version(
            project_id="proj_idem",
            character_id=character_id,
            kind=kind,
            png_bytes=png_bytes if png_bytes is not None else self.png_bytes,
            prompt_raw=prompt,
            prompt_sent=prompt,
            seed=42,
            provider="stub",
            model="stub_v1",
            action=action,
        )

    def _count_approved(self, *, parent_version_id: str | None = None, kind: str | None = None) -> int:
        clauses = ["status = 'approved'"]
        params: List[object] = []
        if parent_version_id is not None:
            clauses.append("parent_version_id = ?")
            params.append(parent_version_id)
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        with self.store._connect() as conn:
            row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM asset_versions WHERE {' AND '.join(clauses)}",
                tuple(params),
            ).fetchone()
        return int(row["cnt"])

    def test_same_draft_approval_is_idempotent_via_store_and_api(self) -> None:
        draft = self._create_draft(kind="concept", character_id="VN-029")
        a1 = self.store.approve_asset(draft["asset_id"])
        a2 = self.store.approve_asset(draft["asset_id"])
        self.assertEqual(a1["asset_id"], a2["asset_id"])
        self.assertEqual(a1["master_rev"], 1)
        self.assertEqual(a2["master_rev"], 1)
        self.assertEqual(self._count_approved(parent_version_id=draft["asset_id"]), 1)

        # HTTP API repeat approval returns 200 with exact same ID and master_rev
        app = create_app(data_dir=self.data_dir)
        with TestClient(app) as client:
            r1 = client.post(f"/api/assets/{draft['asset_id']}/approve")
            r2 = client.post(f"/api/assets/{draft['asset_id']}/approve", json={"character_id": "VN-029"})
            self.assertEqual(r1.status_code, 200, r1.text)
            self.assertEqual(r2.status_code, 200, r2.text)
            self.assertEqual(r1.json()["asset_id"], a1["asset_id"])
            self.assertEqual(r2.json()["asset_id"], a1["asset_id"])
            self.assertEqual(r2.json()["master_rev"], 1)

            # Conflicting character_id must return 409 without inserting a new row
            r_conflict = client.post(f"/api/assets/{draft['asset_id']}/approve", json={"character_id": "VN-002"})
            self.assertEqual(r_conflict.status_code, 409, r_conflict.text)
            self.assertEqual(self._count_approved(parent_version_id=draft["asset_id"]), 1)

        # Pose draft approval is also idempotent (one approved pose row)
        pose_draft = self._create_draft(kind="pose", character_id="VN-029", action="attack")
        p1 = self.store.approve_asset(pose_draft["asset_id"])
        p2 = self.store.approve_asset(pose_draft["asset_id"])
        self.assertEqual(p1["asset_id"], p2["asset_id"])
        self.assertEqual(p1["kind"], "pose")
        self.assertEqual(self._count_approved(parent_version_id=pose_draft["asset_id"]), 1)

    def test_distinct_drafts_with_identical_pixels_remain_separate(self) -> None:
        draft_a = self._create_draft(prompt="draft A", png_bytes=self.png_bytes)
        draft_b = self._create_draft(prompt="draft B", png_bytes=self.png_bytes)
        self.assertNotEqual(draft_a["asset_id"], draft_b["asset_id"])
        self.assertEqual(draft_a["file_hash"], draft_b["file_hash"])

        approved_a1 = self.store.approve_asset(draft_a["asset_id"])
        approved_a2 = self.store.approve_asset(draft_a["asset_id"])
        approved_b1 = self.store.approve_asset(draft_b["asset_id"])
        approved_b2 = self.store.approve_asset(draft_b["asset_id"])

        self.assertEqual(approved_a1["asset_id"], approved_a2["asset_id"])
        self.assertEqual(approved_b1["asset_id"], approved_b2["asset_id"])
        self.assertNotEqual(approved_a1["asset_id"], approved_b1["asset_id"])
        self.assertEqual(approved_a1["file_hash"], approved_b1["file_hash"])
        self.assertEqual(approved_a1["master_rev"], 1)
        self.assertEqual(approved_b1["master_rev"], 2)
        self.assertEqual(self._count_approved(kind="character_master"), 2)

    def test_concurrent_same_draft_approval_across_independent_store_instances(self) -> None:
        draft = self._create_draft(kind="concept", character_id="VN-029")
        workers = 8
        barrier = threading.Barrier(workers)
        results: List[Dict] = []
        errors: List[BaseException] = []
        res_lock = threading.Lock()

        def _worker() -> None:
            try:
                independent_store = AssetLoomStore(self.data_dir)
                barrier.wait(timeout=10.0)
                approved = independent_store.approve_asset(draft["asset_id"])
                with res_lock:
                    results.append(approved)
            except BaseException as exc:  # pragma: no cover - captured for assertion
                with res_lock:
                    errors.append(exc)

        threads = [threading.Thread(target=_worker) for _ in range(workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)

        self.assertEqual(errors, [], f"Concurrent errors: {errors!r}")
        self.assertEqual(len(results), workers)
        unique_ids = {r["asset_id"] for r in results}
        unique_revs = {r["master_rev"] for r in results}
        self.assertEqual(len(unique_ids), 1)
        self.assertEqual(unique_revs, {1})
        self.assertEqual(self._count_approved(parent_version_id=draft["asset_id"]), 1)

    def test_concurrent_distinct_identical_pixel_drafts_across_independent_stores(self) -> None:
        count = 6
        drafts = [self._create_draft(prompt=f"same px {i}", png_bytes=self.png_bytes) for i in range(count)]
        barrier = threading.Barrier(count)
        results: List[Dict] = []
        errors: List[BaseException] = []
        res_lock = threading.Lock()

        def _worker(draft_id: str) -> None:
            try:
                independent_store = AssetLoomStore(self.data_dir)
                barrier.wait(timeout=10.0)
                approved = independent_store.approve_asset(draft_id)
                with res_lock:
                    results.append(approved)
            except BaseException as exc:  # pragma: no cover - captured for assertion
                with res_lock:
                    errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(d["asset_id"],)) for d in drafts]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)

        self.assertEqual(errors, [], f"Concurrent errors: {errors!r}")
        self.assertEqual(len(results), count)
        self.assertEqual(len({r["asset_id"] for r in results}), count)
        self.assertEqual(sorted(r["master_rev"] for r in results), list(range(1, count + 1)))
        self.assertEqual(self._count_approved(kind="character_master"), count)

    def test_legacy_sqlite_migration_and_historical_duplicate_approvals(self) -> None:
        # Case A: pre-migration legacy schema missing character_id & generation_params_json
        with tempfile.TemporaryDirectory() as tmp_mig:
            mig_dir = Path(tmp_mig)
            blob_hash = sha256_bytes(self.png_bytes)
            blob_path = mig_dir / "blobs" / blob_hash[:2] / f"{blob_hash}.png"
            blob_path.parent.mkdir(parents=True, exist_ok=True)
            blob_path.write_bytes(self.png_bytes)
            now = utc_now()
            conn = sqlite3.connect(mig_dir / "assetloom.sqlite3")
            conn.executescript(
                """
                CREATE TABLE projects (
                    project_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    style_guide_id TEXT NOT NULL,
                    style_guide_version TEXT NOT NULL,
                    style_keywords TEXT NOT NULL,
                    target_engine TEXT NOT NULL,
                    cell_size INTEGER NOT NULL,
                    fps INTEGER NOT NULL,
                    expected_roster_size INTEGER NOT NULL,
                    gpu_hour_budget REAL NOT NULL DEFAULT 0,
                    review_hour_budget REAL NOT NULL DEFAULT 0,
                    actions_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE asset_versions (
                    asset_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    prompt_raw TEXT NOT NULL,
                    prompt_sent TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    master_rev INTEGER,
                    master_sha256 TEXT,
                    parent_version_id TEXT,
                    reference_frame_id TEXT,
                    action TEXT,
                    mask_box_json TEXT,
                    feather_px INTEGER NOT NULL DEFAULT 0,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    file_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE jobs (
                    job_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    job_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    result_asset_id TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "INSERT INTO projects VALUES ('p_leg','Legacy','sg','v1','','Godot 4',256,12,1,1,1,'[\"idle\"]',?)",
                (now,),
            )
            conn.execute(
                """
                INSERT INTO asset_versions VALUES (
                    'ast_legacy_draft','p_leg','concept','draft','legacy','legacy',1,'stub','stub',
                    NULL,NULL,NULL,NULL,NULL,NULL,0,64,64,?,?
                )
                """,
                (blob_hash, now),
            )
            conn.commit()
            conn.close()

            migrated_store = AssetLoomStore(mig_dir)
            a1 = migrated_store.approve_asset("ast_legacy_draft")
            a2 = migrated_store.approve_asset("ast_legacy_draft")
            self.assertEqual(a1["asset_id"], a2["asset_id"])
            self.assertEqual(a1["master_rev"], 1)
            with migrated_store._connect() as c:
                idx = c.execute(
                    "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_asset_versions_approved_per_parent'"
                ).fetchone()
                self.assertIsNotNone(idx)

        # Case B: legacy DB with pre-existing historical duplicate approved rows
        with tempfile.TemporaryDirectory() as tmp_dup:
            dup_dir = Path(tmp_dup)
            s1 = AssetLoomStore(dup_dir)
            s1.create_project(
                project_id="p_dup",
                name="Legacy Dups",
                style_guide_id="sg",
                cell_size=256,
                fps=12,
            )
            draft = s1.create_asset_version(
                project_id="p_dup",
                character_id="VN-029",
                kind="concept",
                png_bytes=self.png_bytes,
                prompt_raw="dup",
                prompt_sent="dup",
                seed=1,
                provider="stub",
                model="stub",
            )
            # Drop partial unique index temporarily to simulate historical duplicate rows
            with s1._connect() as c:
                c.execute("DROP INDEX IF EXISTS idx_asset_versions_approved_per_parent")
                c.execute(
                    """
                    INSERT INTO asset_versions (
                        asset_id, project_id, character_id, kind, status, prompt_raw, prompt_sent,
                        seed, provider, model, master_rev, master_sha256, parent_version_id,
                        reference_frame_id, action, mask_box_json, feather_px, generation_params_json,
                        width, height, file_hash, created_at
                    ) VALUES
                        ('ast_hist_1','p_dup','VN-029','character_master','approved','dup','dup',1,'stub','stub',1,?, ?,NULL,NULL,NULL,0,NULL,64,64,?,'2026-01-01T00:00:01+00:00'),
                        ('ast_hist_2','p_dup','VN-029','character_master','approved','dup','dup',1,'stub','stub',2,?, ?,NULL,NULL,NULL,0,NULL,64,64,?,'2026-01-01T00:00:02+00:00')
                    """,
                    (
                        draft["file_hash"],
                        draft["asset_id"],
                        draft["file_hash"],
                        draft["file_hash"],
                        draft["asset_id"],
                        draft["file_hash"],
                    ),
                )

            # Re-opening must NOT crash and must keep both historical rows intact
            s2 = AssetLoomStore(dup_dir)
            with s2._connect() as c:
                cnt_before = int(
                    c.execute(
                        "SELECT COUNT(*) FROM asset_versions WHERE status='approved' AND parent_version_id=?",
                        (draft["asset_id"],),
                    ).fetchone()[0]
                )
            self.assertEqual(cnt_before, 2)

            # Approving again returns canonical earliest row without adding a 3rd row
            res = s2.approve_asset(draft["asset_id"])
            self.assertEqual(res["asset_id"], "ast_hist_1")
            self.assertEqual(res["master_rev"], 1)
            with s2._connect() as c:
                cnt_after = int(
                    c.execute(
                        "SELECT COUNT(*) FROM asset_versions WHERE status='approved' AND parent_version_id=?",
                        (draft["asset_id"],),
                    ).fetchone()[0]
                )
            self.assertEqual(cnt_after, 2)


if __name__ == "__main__":
    unittest.main()

"""Persistent SQLite (WAL) metadata store and SHA-256 content-addressed blob store.

Follows docs/SPEC_V3.md:
- Immutable AssetVersion records with full provenance.
- Strict separation between draft and approved assets.
- SHA-256 verification on blob read and before approval/export.
- Never overwrites approved assets or previous export packages.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

from PIL import Image

from backend.image_ops import (
    PROVENANCE_SCHEMA_V2,
    build_replay_provenance,
    embed_png_metadata,
    sanitize_provenance_data,
    verify_outside_mask_preserved as _verify_mask_ops,
)


SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,96}$")
HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_optional_id(raw_id: Optional[str], field_name: str = "character_id") -> Optional[str]:
    if raw_id is None:
        return None
    val = raw_id.strip()
    if not val:
        return None
    if not SAFE_ID_RE.match(val):
        raise ValueError(f"Invalid {field_name}: {raw_id!r}")
    return val


def assert_same_character_lineage(
    expected_character_id: Optional[str],
    asset: Dict[str, Any],
    *,
    field_name: str = "asset",
) -> Optional[str]:
    """Validate that ``asset`` does not conflict with ``expected_character_id``.

    Explicitly preserves valid legacy records where either side has
    ``character_id is None``. Raises ``ValueError`` when both sides specify
    different character IDs. Returns the resolved ``character_id`` (if any).
    """
    expected_cid = normalize_optional_id(expected_character_id, "character_id")
    asset_cid = normalize_optional_id(asset.get("character_id"), "character_id")
    if expected_cid is not None and asset_cid is not None and asset_cid != expected_cid:
        raise ValueError(
            f"{field_name} {asset['asset_id']!r} belongs to character {asset_cid!r}, not {expected_cid!r}"
        )
    return expected_cid or asset_cid


def normalize_hex_palette(palette: Optional[List[str]]) -> List[str]:
    """Validate and canonicalize Character Bible locked_palette hex colors.

    Accepts ``#RRGGBB`` or legacy ``RRGGBB`` entries, ignoring surrounding
    whitespace, and returns uppercase ``#RRGGBB`` values. Empty palettes are
    valid; malformed entries raise ValueError so callers never persist them.
    """
    if palette is None:
        return []
    if isinstance(palette, str):
        raise ValueError("locked_palette must be a list of hex color strings")
    normalized: List[str] = []
    for raw in palette:
        if not isinstance(raw, str):
            raise ValueError("locked_palette entries must be hex color strings")
        value = raw.strip()
        if not value:
            raise ValueError("locked_palette entries must not be empty")
        if not value.startswith("#"):
            value = f"#{value}"
        if not HEX_COLOR_RE.fullmatch(value):
            raise ValueError(
                f"Invalid locked_palette hex color {raw!r}; expected #RRGGBB"
            )
        normalized.append(value.upper())
    return normalized


def verify_outside_mask_preserved(
    original_png: bytes,
    edited_png: bytes,
    mask_box: Optional[Tuple[int, int, int, int]] = None,
    feather_px: int = 0,
    mask_png: Optional[bytes] = None,
) -> bool:
    """Return True iff every RGBA pixel strictly outside mask + feather_px is identical."""
    return _verify_mask_ops(
        original_png,
        edited_png,
        mask_box=mask_box,
        mask_png=mask_png,
        feather_px=feather_px,
    )


@dataclass(frozen=True)
class ExportResult:
    export_id: str
    project_id: str
    asset_id: str
    png_path: Path
    manifest_path: Path
    png_sha256: str
    manifest_sha256: str
    manifest: Dict[str, Any]


class AssetLoomStore:
    """Thread-safe SQLite WAL + SHA-256 blob store for AssetLoom Phase 1."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.blobs_dir = self.data_dir / "blobs"
        self.exports_dir = self.data_dir / "exports"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "assetloom.sqlite3"
        self._lock = threading.RLock()
        self._init_db()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=10000;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @contextmanager
    def _immediate_transaction(self):
        """Acquire a SQLite write lock before reading (safe across store instances)."""
        conn = sqlite3.connect(
            self.db_path,
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=10000;")
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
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

                CREATE TABLE IF NOT EXISTS asset_versions (
                    asset_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(project_id),
                    character_id TEXT,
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
                    generation_params_json TEXT,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    file_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(project_id),
                    character_id TEXT,
                    job_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    result_asset_id TEXT,
                    error_message TEXT,
                    retry_of_job_id TEXT,
                    retried_to_job_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS exports (
                    export_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(project_id),
                    asset_id TEXT NOT NULL REFERENCES asset_versions(asset_id),
                    png_path TEXT NOT NULL,
                    manifest_path TEXT NOT NULL,
                    png_sha256 TEXT NOT NULL,
                    manifest_sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS character_bibles (
                    character_id TEXT NOT NULL,
                    project_id TEXT NOT NULL REFERENCES projects(project_id),
                    name TEXT NOT NULL,
                    canonical_prompt TEXT NOT NULL,
                    locked_palette_json TEXT NOT NULL,
                    master_asset_id TEXT,
                    turnaround_ids_json TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (project_id, character_id)
                );

                CREATE TABLE IF NOT EXISTS studio_packages (
                    package_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(project_id),
                    package_type TEXT NOT NULL,
                    character_id TEXT,
                    source_asset_id TEXT,
                    label TEXT NOT NULL,
                    primary_sha256 TEXT NOT NULL,
                    urls_json TEXT NOT NULL,
                    manifest_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            # Safe schema migration for pre-existing SQLite databases
            asset_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(asset_versions);").fetchall()
            }
            if "character_id" not in asset_cols:
                conn.execute("ALTER TABLE asset_versions ADD COLUMN character_id TEXT;")
            if "generation_params_json" not in asset_cols:
                conn.execute("ALTER TABLE asset_versions ADD COLUMN generation_params_json TEXT;")
            job_cols = {r["name"] for r in conn.execute("PRAGMA table_info(jobs);").fetchall()}
            if "character_id" not in job_cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN character_id TEXT;")
            if "retry_of_job_id" not in job_cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN retry_of_job_id TEXT;")
            if "retried_to_job_id" not in job_cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN retried_to_job_id TEXT;")
            try:
                conn.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_retry_of_job_id
                    ON jobs(retry_of_job_id)
                    WHERE retry_of_job_id IS NOT NULL
                    """
                )
            except sqlite3.IntegrityError:
                pass
            try:
                conn.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_asset_versions_approved_per_parent
                    ON asset_versions(parent_version_id)
                    WHERE status = 'approved' AND parent_version_id IS NOT NULL
                    """
                )
            except sqlite3.IntegrityError:
                # Legacy database already contains historical duplicate approvals for a
                # parent_version_id; keep historical rows intact and rely on
                # BEGIN IMMEDIATE idempotency checks in approve_asset().
                pass

    def _blob_path(self, file_hash: str) -> Path:
        return self.blobs_dir / file_hash[:2] / f"{file_hash}.png"

    def write_blob(self, png_bytes: bytes) -> Tuple[str, int, int]:
        im = Image.open(io.BytesIO(png_bytes))
        fmt = im.format
        im.verify()
        if fmt != "PNG":
            raise ValueError(f"Only PNG images are supported (got {fmt or 'unknown'})")
        im = Image.open(io.BytesIO(png_bytes))
        width, height = im.size
        digest = sha256_bytes(png_bytes)
        path = self._blob_path(digest)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
            tmp.write_bytes(png_bytes)
            tmp.replace(path)
        return digest, width, height

    def read_blob_verified(self, file_hash: str) -> bytes:
        path = self._blob_path(file_hash)
        if not path.is_file():
            raise FileNotFoundError(f"Blob missing for hash {file_hash}")
        data = path.read_bytes()
        if sha256_bytes(data) != file_hash:
            raise ValueError(f"Blob integrity check failed for hash {file_hash}")
        return data

    # --- Projects ---

    def create_project(
        self,
        *,
        project_id: str,
        name: str,
        style_guide_id: str,
        style_guide_version: str = "v1",
        style_keywords: str = "",
        target_engine: str = "Godot 4",
        cell_size: int = 256,
        fps: int = 12,
        expected_roster_size: int = 10,
        gpu_hour_budget: float = 10.0,
        review_hour_budget: float = 5.0,
        actions: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if not SAFE_ID_RE.match(project_id):
            raise ValueError(f"Invalid project_id: {project_id!r}")
        if cell_size <= 0 or fps <= 0 or expected_roster_size <= 0:
            raise ValueError("cell_size, fps, and expected_roster_size must be positive")
        act_list = actions or ["idle", "attack", "skill", "hit", "victory", "death"]
        now = utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO projects (
                    project_id, name, style_guide_id, style_guide_version,
                    style_keywords, target_engine, cell_size, fps,
                    expected_roster_size, gpu_hour_budget, review_hour_budget,
                    actions_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    name,
                    style_guide_id,
                    style_guide_version,
                    style_keywords,
                    target_engine,
                    cell_size,
                    fps,
                    expected_roster_size,
                    gpu_hour_budget,
                    review_hour_budget,
                    json.dumps(act_list, ensure_ascii=False),
                    now,
                ),
            )
        return self.get_project(project_id)

    def _row_to_project(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["actions"] = json.loads(d.pop("actions_json"))
        return d

    def get_project(self, project_id: str) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM projects WHERE project_id = ?", (project_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown project_id: {project_id}")
        return self._row_to_project(row)

    def list_projects(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM projects ORDER BY created_at ASC").fetchall()
        return [self._row_to_project(r) for r in rows]

    # --- Assets ---

    def _row_to_asset(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        mask_raw = d.pop("mask_box_json")
        d["mask_box"] = json.loads(mask_raw) if mask_raw else None
        gen_raw = d.pop("generation_params_json", None)
        d["generation_params"] = json.loads(gen_raw) if gen_raw else {}
        return d

    def create_asset_version(
        self,
        *,
        project_id: str,
        kind: str,
        png_bytes: bytes,
        prompt_raw: str,
        prompt_sent: str,
        seed: int,
        provider: str,
        model: str,
        character_id: Optional[str] = None,
        parent_version_id: Optional[str] = None,
        reference_frame_id: Optional[str] = None,
        action: Optional[str] = None,
        mask_box: Optional[Tuple[int, int, int, int]] = None,
        feather_px: int = 0,
        master_rev: Optional[int] = None,
        master_sha256: Optional[str] = None,
        generation_params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if kind not in {"concept", "character_master", "edit", "pose"}:
            raise ValueError(f"Invalid asset kind: {kind!r}")
        self.get_project(project_id)
        resolved_char_id = normalize_optional_id(character_id, "character_id")
        if resolved_char_id is None and parent_version_id:
            try:
                parent = self.get_asset(parent_version_id)
                if parent["project_id"] == project_id:
                    resolved_char_id = parent.get("character_id")
            except KeyError:
                pass
        safe_gen_params = sanitize_provenance_data(generation_params) if generation_params else {}
        file_hash, width, height = self.write_blob(png_bytes)
        asset_id = f"ast_{uuid.uuid4().hex[:12]}"
        now = utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO asset_versions (
                    asset_id, project_id, character_id, kind, status, prompt_raw, prompt_sent,
                    seed, provider, model, master_rev, master_sha256,
                    parent_version_id, reference_frame_id, action, mask_box_json,
                    feather_px, generation_params_json, width, height, file_hash, created_at
                ) VALUES (?, ?, ?, ?, 'draft', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    asset_id,
                    project_id,
                    resolved_char_id,
                    kind,
                    prompt_raw,
                    prompt_sent,
                    seed,
                    provider,
                    model,
                    master_rev,
                    master_sha256,
                    parent_version_id,
                    reference_frame_id,
                    action,
                    json.dumps(list(mask_box)) if mask_box is not None else None,
                    feather_px,
                    json.dumps(safe_gen_params, ensure_ascii=False) if safe_gen_params else None,
                    width,
                    height,
                    file_hash,
                    now,
                ),
            )
        return self.get_asset(asset_id)

    def get_asset(self, asset_id: str) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM asset_versions WHERE asset_id = ?", (asset_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown asset_id: {asset_id}")
        return self._row_to_asset(row)

    def list_assets(
        self,
        project_id: str,
        character_id: Optional[str] = None,
        *,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        self.get_project(project_id)
        norm_cid = normalize_optional_id(character_id, "character_id")
        if offset < 0:
            raise ValueError("offset must be >= 0")
        if limit is not None and limit < 1:
            raise ValueError("limit must be >= 1")
        params: List[Any] = [project_id]
        where = "WHERE project_id = ?"
        if norm_cid is not None:
            where += " AND character_id = ?"
            params.append(norm_cid)
        sql = f"SELECT * FROM asset_versions {where} ORDER BY created_at ASC, rowid ASC"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        elif offset > 0:
            sql += " LIMIT -1 OFFSET ?"
            params.append(offset)
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_asset(r) for r in rows]

    def count_assets(
        self,
        project_id: str,
        character_id: Optional[str] = None,
    ) -> int:
        self.get_project(project_id)
        norm_cid = normalize_optional_id(character_id, "character_id")
        with self._lock, self._connect() as conn:
            if norm_cid is not None:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM asset_versions WHERE project_id = ? AND character_id = ?",
                    (project_id, norm_cid),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM asset_versions WHERE project_id = ?",
                    (project_id,),
                ).fetchone()
        return int(row["cnt"])

    def approve_asset(
        self,
        asset_id: str,
        character_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Atomically and idempotently approve an AssetVersion.

        Safe across concurrent threads, processes, and independent
        ``AssetLoomStore`` instances pointing at the same SQLite database.
        Re-approving the same draft returns the exact same approved ``asset_id``
        with a single ``master_rev`` increment. Distinct drafts with identical
        pixel bytes (``file_hash``) remain separate approved versions.
        """
        norm_cid = normalize_optional_id(character_id, "character_id")
        initial_src = self.get_asset(asset_id)
        initial_src_cid = normalize_optional_id(initial_src.get("character_id"), "character_id")
        if norm_cid and initial_src_cid and norm_cid != initial_src_cid:
            raise ValueError(
                f"Asset {asset_id} belongs to character {initial_src_cid!r}, cannot approve as {norm_cid!r}"
            )
        # Verify blob integrity before acquiring the SQLite write lock
        self.read_blob_verified(initial_src["file_hash"])

        new_id = f"ast_{uuid.uuid4().hex[:12]}"
        now = utc_now()
        max_attempts = 6
        for attempt in range(max_attempts):
            try:
                with self._lock, self._immediate_transaction() as conn:
                    src_row = conn.execute(
                        "SELECT * FROM asset_versions WHERE asset_id = ?",
                        (asset_id,),
                    ).fetchone()
                    if src_row is None:
                        raise KeyError(f"Unknown asset_id: {asset_id}")
                    src = self._row_to_asset(src_row)
                    src_cid = normalize_optional_id(src.get("character_id"), "character_id")
                    if norm_cid and src_cid and norm_cid != src_cid:
                        raise ValueError(
                            f"Asset {asset_id} belongs to character {src_cid!r}, cannot approve as {norm_cid!r}"
                        )
                    resolved_cid = norm_cid or src_cid
                    if src["status"] == "approved" and src_cid == resolved_cid:
                        return src

                    existing_row = conn.execute(
                        """
                        SELECT * FROM asset_versions
                        WHERE status = 'approved' AND parent_version_id = ?
                        ORDER BY created_at ASC, rowid ASC
                        LIMIT 1
                        """,
                        (src["asset_id"],),
                    ).fetchone()
                    if existing_row is not None:
                        existing = self._row_to_asset(existing_row)
                        existing_cid = normalize_optional_id(
                            existing.get("character_id"), "character_id"
                        )
                        if norm_cid is not None and existing_cid != norm_cid:
                            raise ValueError(
                                f"Asset {asset_id} was already approved for character "
                                f"{existing_cid!r}, cannot approve as {norm_cid!r}"
                            )
                        return existing

                    master_rev = src["master_rev"]
                    master_sha256 = src["master_sha256"]
                    new_kind = src["kind"]
                    if src["kind"] in {"concept", "character_master", "edit"}:
                        new_kind = "character_master"
                        if resolved_cid is not None:
                            row = conn.execute(
                                """
                                SELECT COALESCE(MAX(master_rev), 0) AS max_rev
                                FROM asset_versions
                                WHERE project_id = ? AND character_id = ? AND status = 'approved' AND kind = 'character_master'
                                """,
                                (src["project_id"], resolved_cid),
                            ).fetchone()
                        else:
                            row = conn.execute(
                                """
                                SELECT COALESCE(MAX(master_rev), 0) AS max_rev
                                FROM asset_versions
                                WHERE project_id = ? AND character_id IS NULL AND status = 'approved' AND kind = 'character_master'
                                """,
                                (src["project_id"],),
                            ).fetchone()
                        master_rev = int(row["max_rev"]) + 1
                        master_sha256 = src["file_hash"]
                    conn.execute(
                        """
                        INSERT INTO asset_versions (
                            asset_id, project_id, character_id, kind, status, prompt_raw, prompt_sent,
                            seed, provider, model, master_rev, master_sha256,
                            parent_version_id, reference_frame_id, action, mask_box_json,
                            feather_px, generation_params_json, width, height, file_hash, created_at
                        ) VALUES (?, ?, ?, ?, 'approved', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            new_id,
                            src["project_id"],
                            resolved_cid,
                            new_kind,
                            src["prompt_raw"],
                            src["prompt_sent"],
                            src["seed"],
                            src["provider"],
                            src["model"],
                            master_rev,
                            master_sha256,
                            src["asset_id"],
                            src["reference_frame_id"],
                            src["action"],
                            json.dumps(src["mask_box"]) if src["mask_box"] is not None else None,
                            src["feather_px"],
                            json.dumps(src.get("generation_params") or {}, ensure_ascii=False)
                            if src.get("generation_params")
                            else None,
                            src["width"],
                            src["height"],
                            src["file_hash"],
                            now,
                        ),
                    )
                    inserted_row = conn.execute(
                        "SELECT * FROM asset_versions WHERE asset_id = ?",
                        (new_id,),
                    ).fetchone()
                    return self._row_to_asset(inserted_row)
            except sqlite3.OperationalError as exc:
                msg = str(exc).lower()
                if ("locked" in msg or "busy" in msg) and attempt < max_attempts - 1:
                    time.sleep(0.02 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"Failed to approve asset {asset_id} after {max_attempts} attempts")

    def delete_draft_asset(self, asset_id: str) -> Dict[str, Any]:
        """Delete a draft AssetVersion while strictly protecting approved assets and lineage."""
        asset = self.get_asset(asset_id)
        if asset["status"] != "draft":
            raise ValueError(
                f"Refusing to delete immutable {asset['status']} asset {asset_id}"
            )
        with self._lock, self._connect() as conn:
            child = conn.execute(
                """
                SELECT asset_id FROM asset_versions
                WHERE parent_version_id = ? OR reference_frame_id = ?
                LIMIT 1
                """,
                (asset_id, asset_id),
            ).fetchone()
            if child is not None:
                raise ValueError(
                    f"Cannot delete draft {asset_id}: referenced by derived asset {child['asset_id']}"
                )
            exp_ref = conn.execute(
                "SELECT export_id FROM exports WHERE asset_id = ? LIMIT 1",
                (asset_id,),
            ).fetchone()
            if exp_ref is not None:
                raise ValueError(
                    f"Cannot delete draft {asset_id}: referenced by export {exp_ref['export_id']}"
                )
            conn.execute("DELETE FROM asset_versions WHERE asset_id = ?", (asset_id,))
            remaining = conn.execute(
                "SELECT COUNT(*) AS cnt FROM asset_versions WHERE file_hash = ?",
                (asset["file_hash"],),
            ).fetchone()
            should_prune_blob = int(remaining["cnt"]) == 0
        if should_prune_blob:
            blob_path = self._blob_path(asset["file_hash"])
            if blob_path.is_file():
                try:
                    blob_path.unlink()
                except OSError:
                    pass
        return {"deleted_asset_id": asset_id, "project_id": asset["project_id"]}

    # --- Jobs ---

    def _row_to_job(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["payload"] = json.loads(d.pop("payload_json"))
        return d

    def _slim_job_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Store inline base64 PNGs in the blob store and keep only hashes in SQLite."""
        slim = dict(payload)
        for b64_key, hash_key in (
            ("mask_b64", "mask_blob_hash"),
            ("pose_skeleton_b64", "pose_skeleton_blob_hash"),
        ):
            raw_b64 = slim.pop(b64_key, None)
            if raw_b64:
                png_bytes = base64.b64decode(raw_b64)
                digest, _, _ = self.write_blob(png_bytes)
                slim[hash_key] = digest
        return slim

    def create_job(
        self,
        project_id: str,
        job_type: str,
        payload: Dict[str, Any],
        character_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.get_project(project_id)
        norm_cid = normalize_optional_id(character_id, "character_id")
        slim_payload = self._slim_job_payload(payload)
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        now = utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, project_id, character_id, job_type, status, payload_json,
                    result_asset_id, error_message, retry_of_job_id, retried_to_job_id,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'queued', ?, NULL, NULL, NULL, NULL, ?, ?)
                """,
                (job_id, project_id, norm_cid, job_type, json.dumps(slim_payload, ensure_ascii=False), now, now),
            )
        return self.get_job(job_id)

    def update_job(
        self,
        job_id: str,
        *,
        status: str,
        result_asset_id: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> Dict[str, Any]:
        now = utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, result_asset_id = COALESCE(?, result_asset_id),
                    error_message = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (status, result_asset_id, error_message, now, job_id),
            )
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        return self._row_to_job(row)

    def list_jobs(
        self,
        project_id: Optional[str] = None,
        *,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        if offset < 0:
            raise ValueError("offset must be >= 0")
        if limit is not None and limit < 1:
            raise ValueError("limit must be >= 1")
        params: List[Any] = []
        where = ""
        if project_id:
            where = "WHERE project_id = ?"
            params.append(project_id)
        sql = f"SELECT * FROM jobs {where} ORDER BY created_at DESC, rowid DESC"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        elif offset > 0:
            sql += " LIMIT -1 OFFSET ?"
            params.append(offset)
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_job(r) for r in rows]

    def count_jobs(self, project_id: Optional[str] = None) -> int:
        with self._lock, self._connect() as conn:
            if project_id:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM jobs WHERE project_id = ?",
                    (project_id,),
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) AS cnt FROM jobs").fetchone()
        return int(row["cnt"])

    def mark_interrupted_jobs_failed(self) -> int:
        """Mark any leftover queued/running jobs from a prior server run as failed."""
        now = utc_now()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE jobs
                SET status = 'failed',
                    error_message = COALESCE(error_message, 'Server restarted before job completed'),
                    updated_at = ?
                WHERE status IN ('queued', 'running')
                """,
                (now,),
            )
            return int(cur.rowcount)

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        """Cancel a queued job before GPU execution begins."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown job_id: {job_id}")
            cur_status = row["status"]
            if cur_status == "cancelled":
                return self._row_to_job(row)
            if cur_status != "queued":
                raise ValueError(
                    f"Cannot cancel job {job_id} in status {cur_status!r} (only 'queued' jobs can be cancelled)"
                )
            now = utc_now()
            conn.execute(
                """
                UPDATE jobs
                SET status = 'cancelled',
                    error_message = 'Cancelled by user while queued',
                    updated_at = ?
                WHERE job_id = ?
                """,
                (now, job_id),
            )
        return self.get_job(job_id)

    def retry_job(self, job_id: str) -> Tuple[Dict[str, Any], bool]:
        """Atomically enqueue a single retry for a failed or cancelled job.

        Returns ``(job, created)`` where ``created`` is ``False`` if the job
        was already retried (concurrently or previously), preventing duplicate
        enqueue across threads and independent ``AssetLoomStore`` instances.
        """
        max_attempts = 6
        for attempt in range(max_attempts):
            try:
                with self._lock, self._immediate_transaction() as conn:
                    row = conn.execute(
                        "SELECT * FROM jobs WHERE job_id = ?",
                        (job_id,),
                    ).fetchone()
                    if row is None:
                        raise KeyError(f"Unknown job_id: {job_id}")
                    linked_id = row["retried_to_job_id"]
                    if linked_id:
                        existing = conn.execute(
                            "SELECT * FROM jobs WHERE job_id = ?",
                            (linked_id,),
                        ).fetchone()
                        if existing is not None:
                            return self._row_to_job(existing), False
                    existing_by_origin = conn.execute(
                        "SELECT * FROM jobs WHERE retry_of_job_id = ? ORDER BY created_at ASC, rowid ASC LIMIT 1",
                        (job_id,),
                    ).fetchone()
                    if existing_by_origin is not None:
                        existing_id = existing_by_origin["job_id"]
                        if row["retried_to_job_id"] != existing_id:
                            conn.execute(
                                "UPDATE jobs SET retried_to_job_id = ?, updated_at = ? WHERE job_id = ?",
                                (existing_id, utc_now(), job_id),
                            )
                        return self._row_to_job(existing_by_origin), False
                    cur_status = row["status"]
                    if cur_status not in {"failed", "cancelled"}:
                        raise ValueError(
                            f"Cannot retry job {job_id} in status {cur_status!r} "
                            "(only 'failed' or 'cancelled' jobs can be retried)"
                        )
                    orig_payload = json.loads(row["payload_json"])
                    slim_payload = self._slim_job_payload(orig_payload)
                    new_job_id = f"job_{uuid.uuid4().hex[:12]}"
                    now = utc_now()
                    conn.execute(
                        """
                        INSERT INTO jobs (
                            job_id, project_id, character_id, job_type, status, payload_json,
                            result_asset_id, error_message, retry_of_job_id, retried_to_job_id,
                            created_at, updated_at
                        ) VALUES (?, ?, ?, ?, 'queued', ?, NULL, NULL, ?, NULL, ?, ?)
                        """,
                        (
                            new_job_id,
                            row["project_id"],
                            row["character_id"],
                            row["job_type"],
                            json.dumps(slim_payload, ensure_ascii=False),
                            job_id,
                            now,
                            now,
                        ),
                    )
                    conn.execute(
                        "UPDATE jobs SET retried_to_job_id = ?, updated_at = ? WHERE job_id = ?",
                        (new_job_id, now, job_id),
                    )
                    created_row = conn.execute(
                        "SELECT * FROM jobs WHERE job_id = ?",
                        (new_job_id,),
                    ).fetchone()
                    return self._row_to_job(created_row), True
            except sqlite3.OperationalError as exc:
                msg = str(exc).lower()
                if ("locked" in msg or "busy" in msg) and attempt + 1 < max_attempts:
                    continue
                raise
        raise RuntimeError(f"Could not acquire SQLite lock to retry job {job_id}")

    # --- Exports ---

    def export_approved_asset(
        self,
        asset_id: str,
        pivot: Tuple[float, float] = (0.5, 0.9375),
    ) -> ExportResult:
        asset = self.get_asset(asset_id)
        if asset["status"] != "approved":
            raise ValueError(f"Refusing to export non-approved asset {asset_id} (status={asset['status']})")
        raw = self.read_blob_verified(asset["file_hash"])
        im = Image.open(io.BytesIO(raw)).convert("RGBA")
        export_id = f"exp_{asset['project_id']}_{uuid.uuid4().hex[:8]}"
        out_dir = self.exports_dir / export_id
        out_dir.mkdir(parents=True, exist_ok=False)
        png_path = out_dir / f"{asset['asset_id']}.png"
        manifest_path = out_dir / f"{asset['asset_id']}.manifest.json"

        gen_params = asset.get("generation_params") or {}
        raw_provenance: Dict[str, Any] = {
            "prompt_raw": asset["prompt_raw"],
            "prompt_sent": asset["prompt_sent"],
            "negative_prompt": str(gen_params.get("negative_prompt", "")),
            "seed": asset["seed"],
            "provider": asset["provider"],
            "model": asset["model"],
            "parent_version_id": asset["parent_version_id"],
        }
        if "negative_prompt_raw" in gen_params:
            raw_provenance["negative_prompt_raw"] = str(gen_params.get("negative_prompt_raw", ""))
        extra_meta: Dict[str, Any] = {
            "export_id": export_id,
            "project_id": asset["project_id"],
            "character_id": asset.get("character_id"),
            "asset_id": asset["asset_id"],
            "master_rev": asset["master_rev"],
            "master_sha256": asset["master_sha256"],
            "pivot": {"x": pivot[0], "y": pivot[1]},
            "provenance": raw_provenance,
        }
        if isinstance(gen_params.get("prompt_translation"), dict):
            extra_meta["prompt_translation"] = gen_params["prompt_translation"]
        neg_raw = (
            str(gen_params.get("negative_prompt_raw", ""))
            if "negative_prompt_raw" in gen_params
            else None
        )
        replay_meta = build_replay_provenance(
            prompt_raw=asset["prompt_raw"],
            prompt_sent=asset["prompt_sent"],
            negative_prompt=str(gen_params.get("negative_prompt", "")),
            negative_prompt_raw=neg_raw,
            seed=int(asset["seed"]),
            sampler=gen_params.get("sampler"),
            scheduler=gen_params.get("scheduler"),
            steps=gen_params.get("steps"),
            cfg=gen_params.get("cfg"),
            width=im.width,
            height=im.height,
            model=str(asset["model"]),
            provider=str(asset["provider"]),
            precision=gen_params.get("precision"),
            workflow_version=str(gen_params.get("workflow_version") or f"{asset['provider']}_{asset['kind']}_v1"),
            extra=extra_meta,
        )
        safe_provenance = replay_meta["provenance"]
        embedded_png = embed_png_metadata(raw, replay_meta)
        rgba_bytes = embedded_png
        png_sha = sha256_bytes(rgba_bytes)

        replay_block: Dict[str, Any] = {
            "reproducibility": replay_meta["reproducibility"],
            "original_prompts": replay_meta["original_prompts"],
            "effective_prompts": replay_meta["effective_prompts"],
            "generation": replay_meta["generation"],
            "model": replay_meta["model"],
            "workflow_version": replay_meta["workflow_version"],
        }
        if isinstance(replay_meta.get("prompt_translation"), dict):
            replay_block["prompt_translation"] = replay_meta["prompt_translation"]

        manifest: Dict[str, Any] = sanitize_provenance_data(
            {
                "schema": "assetloom-export-v1",
                "provenance_schema": PROVENANCE_SCHEMA_V2,
                "export_id": export_id,
                "project_id": asset["project_id"],
                "character_id": asset.get("character_id"),
                "asset_id": asset["asset_id"],
                "kind": asset["kind"],
                "status": asset["status"],
                "master_rev": asset["master_rev"],
                "master_sha256": asset["master_sha256"],
                "width": im.width,
                "height": im.height,
                "mode": "RGBA",
                "pivot": {"x": pivot[0], "y": pivot[1]},
                "file": png_path.name,
                "file_hash": png_sha,
                "provenance": safe_provenance,
                "replay": replay_block,
                "exported_at": utc_now(),
            }
        )
        manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        manifest_sha = sha256_bytes(manifest_bytes)

        with png_path.open("xb") as f:
            f.write(rgba_bytes)
        with manifest_path.open("xb") as f:
            f.write(manifest_bytes)

        rel_png = png_path.relative_to(self.data_dir).as_posix()
        rel_manifest = manifest_path.relative_to(self.data_dir).as_posix()
        now = utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO exports (
                    export_id, project_id, asset_id, png_path, manifest_path,
                    png_sha256, manifest_sha256, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    export_id,
                    asset["project_id"],
                    asset["asset_id"],
                    rel_png,
                    rel_manifest,
                    png_sha,
                    manifest_sha,
                    now,
                ),
            )
        return ExportResult(
            export_id=export_id,
            project_id=asset["project_id"],
            asset_id=asset["asset_id"],
            png_path=png_path,
            manifest_path=manifest_path,
            png_sha256=png_sha,
            manifest_sha256=manifest_sha,
            manifest=manifest,
        )

    def resolve_export_path(self, stored_path: str) -> Path:
        """Resolve a stored relative (or legacy absolute) export file path portably."""
        candidate = Path(stored_path)
        if not candidate.is_absolute():
            resolved = self.data_dir / candidate
            if resolved.is_file():
                return resolved
        elif candidate.is_file():
            return candidate
        # Relocated data_dir fallback for legacy absolute paths: exports/<export_id>/<filename>
        fallback = self.exports_dir / candidate.parent.name / candidate.name
        return fallback

    def get_export(self, export_id: str) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM exports WHERE export_id = ?", (export_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown export_id: {export_id}")
        return dict(row)

    def list_exports(self, project_id: str) -> List[Dict[str, Any]]:
        self.get_project(project_id)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM exports WHERE project_id = ? ORDER BY created_at DESC",
                (project_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # --- Character Bibles (Phase 3) ---

    def _row_to_bible(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["locked_palette"] = json.loads(d.pop("locked_palette_json"))
        d["turnaround_asset_ids"] = json.loads(d.pop("turnaround_ids_json"))
        return d

    def _resolve_character_bible_master(
        self,
        project_id: str,
        character_id: str,
    ) -> Optional[Dict[str, Any]]:
        try:
            bible = self.get_character_bible(project_id, character_id)
        except KeyError:
            return None
        mid = bible.get("master_asset_id")
        if not mid:
            return None
        try:
            master = self.get_asset(mid)
        except KeyError:
            return None
        if master["project_id"] != project_id:
            return None
        return master

    def has_verified_character_lineage(
        self,
        asset: Dict[str, Any],
        *,
        project_id: str,
        character_id: str,
        anchor_master: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Return True iff ``asset`` has verified ownership/lineage for ``character_id``.

        A null ``character_id`` alone NEVER establishes ownership for a named
        character. Legacy null-character assets are accepted only when SQLite
        proves lineage to ``character_id`` (via ancestor chain, matching
        ``anchor_master`` / ``master_sha256``, or the Character Bible's bound
        ``master_asset_id``). Conflicting ancestors fail closed.
        """
        if asset["project_id"] != project_id:
            return False
        target_cid = normalize_optional_id(character_id, "character_id")
        if target_cid is None:
            return False
        asset_cid = normalize_optional_id(asset.get("character_id"), "character_id")
        if asset_cid is not None:
            return asset_cid == target_cid

        valid_anchor = (
            anchor_master
            if (anchor_master is not None and anchor_master.get("project_id") == project_id)
            else None
        )
        bible_master = self._resolve_character_bible_master(project_id, target_cid)

        anchor_ids = set()
        anchor_sha256s = set()
        for ref in (valid_anchor, bible_master):
            if ref is None:
                continue
            ref_cid = normalize_optional_id(ref.get("character_id"), "character_id")
            if ref_cid is not None and ref_cid != target_cid:
                continue
            anchor_ids.add(ref["asset_id"])
            if ref.get("master_sha256"):
                anchor_sha256s.add(ref["master_sha256"])

        if asset["asset_id"] in anchor_ids:
            return True

        # Walk parent_version_id chain (cycle-safe, max 64 hops, same project only).
        # Conflicting named ancestors fail closed immediately.
        matched_anchor = False
        seen = {asset["asset_id"]}
        cur_parent_id = asset.get("parent_version_id")
        for _ in range(64):
            if not cur_parent_id or cur_parent_id in seen:
                break
            seen.add(cur_parent_id)
            try:
                parent = self.get_asset(cur_parent_id)
            except KeyError:
                break
            if parent["project_id"] != project_id:
                return False
            p_cid = normalize_optional_id(parent.get("character_id"), "character_id")
            if p_cid is not None:
                return p_cid == target_cid
            if parent["asset_id"] in anchor_ids:
                matched_anchor = True
                break
            cur_parent_id = parent.get("parent_version_id")

        if matched_anchor:
            return True
        if (
            asset["kind"] != "character_master"
            and asset.get("master_sha256")
            and asset["master_sha256"] in anchor_sha256s
        ):
            return True
        return False

    def resolve_pose_master_asset_id(self, pose_asset: Dict[str, Any]) -> Optional[str]:
        """Resolve a pose asset back to its original approved ``character_master`` ID.

        Handles approved poses whose ``parent_version_id`` points to their draft
        pose, without substituting a newer ``master_rev``.
        """
        direct_parent = pose_asset.get("parent_version_id")
        if not direct_parent:
            return None
        project_id = pose_asset["project_id"]
        seen = {pose_asset["asset_id"]}
        cur_parent_id: Optional[str] = direct_parent
        for _ in range(64):
            if not cur_parent_id or cur_parent_id in seen:
                break
            seen.add(cur_parent_id)
            try:
                parent = self.get_asset(cur_parent_id)
            except KeyError:
                return direct_parent
            if parent["project_id"] != project_id:
                return direct_parent
            if parent["status"] == "approved" and parent["kind"] == "character_master":
                return parent["asset_id"]
            if parent["kind"] == "pose" and parent.get("parent_version_id"):
                cur_parent_id = parent["parent_version_id"]
                continue
            break
        return direct_parent

    def _validate_character_lineage(
        self,
        *,
        asset: Dict[str, Any],
        project_id: str,
        character_id: Optional[str],
        field_name: str,
        anchor_master: Optional[Dict[str, Any]] = None,
        allow_unscoped_adoption: bool = False,
    ) -> Optional[str]:
        req_cid = normalize_optional_id(character_id, "character_id")
        asset_cid = normalize_optional_id(asset.get("character_id"), "character_id")
        if req_cid is None and asset_cid is None:
            return None
        if req_cid is None and asset_cid is not None:
            if (
                anchor_master is not None
                and normalize_optional_id(anchor_master.get("character_id"), "character_id") is None
            ):
                raise ValueError(
                    f"{field_name} {asset['asset_id']!r} belongs to character {asset_cid!r}, "
                    "cannot attach to an unscoped project-level legacy asset"
                )
            return asset_cid
        if req_cid is not None and asset_cid is not None:
            if asset_cid != req_cid:
                raise ValueError(
                    f"{field_name} {asset['asset_id']!r} belongs to character {asset_cid!r}, not {req_cid!r}"
                )
            return req_cid
        # req_cid is not None and asset_cid is None
        if allow_unscoped_adoption:
            return req_cid
        if self.has_verified_character_lineage(
            asset,
            project_id=project_id,
            character_id=req_cid,  # type: ignore[arg-type]
            anchor_master=anchor_master,
        ):
            return req_cid
        raise ValueError(
            f"{field_name} {asset['asset_id']!r} has no character_id and no verified lineage "
            f"for character {req_cid!r}"
        )

    def require_approved_character_master(
        self,
        asset_id: str,
        *,
        project_id: str,
        character_id: Optional[str] = None,
        field_name: str = "master_asset_id",
        anchor_master: Optional[Dict[str, Any]] = None,
        allow_unscoped_adoption: bool = False,
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """Validate that ``asset_id`` is an approved ``character_master`` with verified lineage."""
        asset = self.get_asset(asset_id)
        if asset["project_id"] != project_id:
            raise ValueError(f"{field_name} {asset_id!r} does not belong to project {project_id!r}")
        if asset["status"] != "approved":
            raise ValueError(f"{field_name} {asset_id!r} must be an approved character_master")
        if asset["kind"] != "character_master":
            raise ValueError(
                f"{field_name} {asset_id!r} must have kind 'character_master', got {asset['kind']!r}"
            )
        effective_cid = self._validate_character_lineage(
            asset=asset,
            project_id=project_id,
            character_id=character_id,
            field_name=field_name,
            anchor_master=anchor_master,
            allow_unscoped_adoption=allow_unscoped_adoption,
        )
        return asset, effective_cid

    def require_project_character_asset(
        self,
        asset_id: str,
        *,
        project_id: str,
        character_id: Optional[str] = None,
        require_approved: bool = False,
        allowed_kinds: Optional[set[str]] = None,
        field_name: str = "asset_id",
        anchor_master: Optional[Dict[str, Any]] = None,
        allow_unscoped_adoption: bool = False,
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """Validate that ``asset_id`` belongs to ``project_id`` with verified character lineage."""
        asset = self.get_asset(asset_id)
        if asset["project_id"] != project_id:
            raise ValueError(f"{field_name} {asset_id!r} does not belong to project {project_id!r}")
        if require_approved and asset["status"] != "approved":
            raise ValueError(f"{field_name} {asset_id!r} must be an approved asset")
        if allowed_kinds is not None and asset["kind"] not in allowed_kinds:
            allowed_label = ", ".join(sorted(allowed_kinds))
            raise ValueError(
                f"{field_name} {asset_id!r} must have kind in ({allowed_label}), got {asset['kind']!r}"
            )
        effective_cid = self._validate_character_lineage(
            asset=asset,
            project_id=project_id,
            character_id=character_id,
            field_name=field_name,
            anchor_master=anchor_master,
            allow_unscoped_adoption=allow_unscoped_adoption,
        )
        return asset, effective_cid

    def upsert_character_bible(
        self,
        *,
        project_id: str,
        character_id: str,
        name: str,
        canonical_prompt: str,
        locked_palette: Optional[List[str]] = None,
        master_asset_id: Optional[str] = None,
        turnaround_asset_ids: Optional[List[str]] = None,
        notes: str = "",
    ) -> Dict[str, Any]:
        if not SAFE_ID_RE.match(character_id):
            raise ValueError(f"Invalid character_id: {character_id!r}")
        self.get_project(project_id)
        normalized_palette = normalize_hex_palette(locked_palette)
        anchor_master: Optional[Dict[str, Any]] = None
        if master_asset_id:
            anchor_master, _ = self.require_approved_character_master(
                master_asset_id,
                project_id=project_id,
                character_id=character_id,
                field_name="master_asset_id",
                allow_unscoped_adoption=True,
            )
        else:
            anchor_master = self._resolve_character_bible_master(project_id, character_id)
        if turnaround_asset_ids:
            for tid in turnaround_asset_ids:
                self.require_project_character_asset(
                    tid,
                    project_id=project_id,
                    character_id=character_id,
                    anchor_master=anchor_master,
                    field_name="turnaround_asset_id",
                )
        now = utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO character_bibles (
                    character_id, project_id, name, canonical_prompt,
                    locked_palette_json, master_asset_id, turnaround_ids_json,
                    notes, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id, character_id) DO UPDATE SET
                    name = excluded.name,
                    canonical_prompt = excluded.canonical_prompt,
                    locked_palette_json = excluded.locked_palette_json,
                    master_asset_id = excluded.master_asset_id,
                    turnaround_ids_json = excluded.turnaround_ids_json,
                    notes = excluded.notes,
                    updated_at = excluded.updated_at
                """,
                (
                    character_id,
                    project_id,
                    name,
                    canonical_prompt,
                    json.dumps(normalized_palette, ensure_ascii=False),
                    master_asset_id,
                    json.dumps(turnaround_asset_ids or [], ensure_ascii=False),
                    notes,
                    now,
                    now,
                ),
            )
        return self.get_character_bible(project_id, character_id)

    def get_character_bible(self, project_id: str, character_id: str) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM character_bibles WHERE project_id = ? AND character_id = ?",
                (project_id, character_id),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown character_id {character_id!r} in project {project_id!r}")
        return self._row_to_bible(row)

    def list_character_bibles(self, project_id: str) -> List[Dict[str, Any]]:
        self.get_project(project_id)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM character_bibles WHERE project_id = ? ORDER BY character_id ASC",
                (project_id,),
            ).fetchall()
        return [self._row_to_bible(r) for r in rows]

    # --- Studio Packages (Phase 4-6: Atlas, VFX, UI 9-Slice) ---

    def _row_to_package(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["urls"] = json.loads(d.pop("urls_json"))
        d["manifest"] = json.loads(d.pop("manifest_json"))
        return d

    def record_studio_package(
        self,
        *,
        package_id: str,
        project_id: str,
        package_type: str,
        label: str,
        primary_sha256: str,
        urls: Dict[str, str],
        manifest: Dict[str, Any],
        character_id: Optional[str] = None,
        source_asset_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if package_type not in {"atlas", "vfx", "nine_slice"}:
            raise ValueError(f"Unsupported package_type: {package_type!r}")
        if not SAFE_ID_RE.match(package_id):
            raise ValueError(f"Invalid package_id: {package_id!r}")
        self.get_project(project_id)
        norm_cid = normalize_optional_id(character_id, "character_id")
        now = utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO studio_packages (
                    package_id, project_id, package_type, character_id,
                    source_asset_id, label, primary_sha256, urls_json,
                    manifest_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    package_id,
                    project_id,
                    package_type,
                    norm_cid,
                    source_asset_id,
                    label,
                    primary_sha256,
                    json.dumps(urls, ensure_ascii=False),
                    json.dumps(manifest, ensure_ascii=False),
                    now,
                ),
            )
        return self.get_studio_package(package_id)

    def get_studio_package(self, package_id: str) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM studio_packages WHERE package_id = ?",
                (package_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown package_id: {package_id}")
        return self._row_to_package(row)

    def list_studio_packages(
        self,
        project_id: str,
        package_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        self.get_project(project_id)
        if package_type is not None and package_type not in {"atlas", "vfx", "nine_slice"}:
            raise ValueError(f"Unsupported package_type: {package_type!r}")
        with self._lock, self._connect() as conn:
            if package_type:
                rows = conn.execute(
                    "SELECT * FROM studio_packages WHERE project_id = ? AND package_type = ? ORDER BY created_at DESC",
                    (project_id, package_type),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM studio_packages WHERE project_id = ? ORDER BY created_at DESC",
                    (project_id,),
                ).fetchall()
        return [self._row_to_package(r) for r in rows]

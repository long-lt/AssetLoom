"""Core offline deterministic mock pipeline for AssetLoom Phase 0.

This module uses Pillow to synthesize deterministic RGBA test sprites.
It does NOT call any AI model, GPU, or network service and makes no claims
about real image quality or GPU performance.
"""

from __future__ import annotations

import hashlib
from io import BytesIO
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

PROVIDER_NAME = "mock_pillow_offline"
MODEL_NAME = "deterministic_rgba_v0"
MOCK_DISCLAIMER = (
    "Offline deterministic Pillow mock for workflow/contract verification only; "
    "not real AI output and not a quality or GPU benchmark."
)


@dataclass(frozen=True)
class ProductionProfile:
    project_id: str
    style_name: str
    style_keywords: str
    target_engine: str
    cell_size: int
    fps: int
    expected_roster_size: int
    actions: Tuple[str, ...] = ("idle", "attack")

    def build_prompt(self, user_prompt: str) -> str:
        return f"[{self.style_name}: {self.style_keywords}] {user_prompt}".strip()


@dataclass(frozen=True)
class AssetRecord:
    asset_id: str
    project_id: str
    kind: str  # "character_master" | "edit" | "pose"
    status: str  # "draft" | "approved"
    rev: int
    prompt_raw: str
    prompt_sent: str
    seed: int
    provider: str
    model: str
    image_path: str
    sha256: str
    width: int
    height: int
    pivot: Tuple[int, int]
    master_id: Optional[str] = None
    master_rev: Optional[int] = None
    master_sha256: Optional[str] = None
    parent_id: Optional[str] = None
    reference_frame_id: Optional[str] = None
    mask_box: Optional[Tuple[int, int, int, int]] = None
    action: Optional[str] = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _verified_bytes(asset: AssetRecord) -> bytes:
    data = Path(asset.image_path).read_bytes()
    if hashlib.sha256(data).hexdigest() != asset.sha256:
        raise ValueError(f"Asset hash mismatch: {asset.asset_id}")
    return data


def _verified_image(asset: AssetRecord) -> Image.Image:
    with Image.open(BytesIO(_verified_bytes(asset))) as image:
        return image.convert("RGBA")


def _deterministic_palette(key: str) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    primary = (60 + digest[0] % 160, 60 + digest[1] % 160, 60 + digest[2] % 160)
    secondary = (60 + digest[3] % 160, 60 + digest[4] % 160, 60 + digest[5] % 160)
    accent = (80 + digest[6] % 160, 80 + digest[7] % 160, 80 + digest[8] % 160)
    return primary, secondary, accent


def _render_mock_character(
    size: int,
    key: str,
    pose_shift: Tuple[int, int] = (0, 0),
    accent_override: Optional[Tuple[int, int, int]] = None,
) -> Image.Image:
    """Render a deterministic RGBA character silhouette on a transparent canvas."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    primary, secondary, accent = _deterministic_palette(key)
    if accent_override is not None:
        accent = accent_override

    cx = size // 2 + pose_shift[0]
    cy = size // 2 + pose_shift[1]
    unit = max(8, size // 8)

    # Head
    draw.ellipse(
        (cx - unit, cy - 3 * unit, cx + unit, cy - unit),
        fill=(*primary, 255),
        outline=(20, 20, 20, 255),
        width=max(2, size // 64),
    )
    # Torso
    draw.rectangle(
        (cx - int(1.2 * unit), cy - unit, cx + int(1.2 * unit), cy + int(1.5 * unit)),
        fill=(*secondary, 255),
        outline=(20, 20, 20, 255),
        width=max(2, size // 64),
    )
    # Prop / emblem
    draw.polygon(
        [
            (cx + int(1.2 * unit), cy - int(0.5 * unit)),
            (cx + int(2.6 * unit), cy - int(1.4 * unit)),
            (cx + int(2.2 * unit), cy + int(0.6 * unit)),
        ],
        fill=(*accent, 255),
        outline=(20, 20, 20, 255),
    )
    # Feet
    draw.rectangle(
        (cx - unit, cy + int(1.5 * unit), cx - int(0.2 * unit), cy + int(2.8 * unit)),
        fill=(*primary, 255),
    )
    draw.rectangle(
        (cx + int(0.2 * unit), cy + int(1.5 * unit), cx + unit, cy + int(2.8 * unit)),
        fill=(*primary, 255),
    )
    return img


class AssetPipeline:
    """In-memory metadata store + local disk blob store for Phase 0 mock CLI."""

    def __init__(self, workspace_dir: Path) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.blobs_dir = self.workspace_dir / "blobs"
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.profiles: Dict[str, ProductionProfile] = {}
        self.assets: Dict[str, AssetRecord] = {}
        self._seq = 0

    def register_profile(self, profile: ProductionProfile) -> None:
        self.profiles[profile.project_id] = profile

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}_{self._seq:03d}"

    def _save_png_no_overwrite(self, img: Image.Image, filename: str) -> Tuple[Path, str]:
        if img.mode != "RGBA":
            img = img.convert("RGBA")
        out_path = self.blobs_dir / filename
        if out_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing blob: {out_path}")
        img.save(out_path, format="PNG")
        return out_path, sha256_file(out_path)

    def create_draft_from_prompt(
        self,
        project_id: str,
        prompt: str,
        seed: int,
        pivot: Optional[Tuple[int, int]] = None,
    ) -> AssetRecord:
        profile = self.profiles[project_id]
        prompt_sent = profile.build_prompt(prompt)
        asset_id = self._next_id(f"{project_id}_master")
        key = f"{project_id}|{prompt_sent}|{seed}"
        img = _render_mock_character(profile.cell_size, key=key)
        path, file_hash = self._save_png_no_overwrite(img, f"{asset_id}_r1_draft.png")
        resolved_pivot = pivot or (profile.cell_size // 2, int(profile.cell_size * 0.85))
        record = AssetRecord(
            asset_id=asset_id,
            project_id=project_id,
            kind="character_master",
            status="draft",
            rev=1,
            prompt_raw=prompt,
            prompt_sent=prompt_sent,
            seed=seed,
            provider=PROVIDER_NAME,
            model=MODEL_NAME,
            image_path=str(path),
            sha256=file_hash,
            width=img.width,
            height=img.height,
            pivot=resolved_pivot,
        )
        self.assets[asset_id] = record
        return record

    def approve_asset(self, asset_id: str) -> AssetRecord:
        src = self.assets[asset_id]
        if src.status == "approved":
            return src
        approved_id = self._next_id(f"{asset_id}_approved")
        img = _verified_image(src)
        out_path, file_hash = self._save_png_no_overwrite(img, f"{approved_id}.png")
        master_id = src.master_id
        master_rev = src.master_rev
        master_sha = src.master_sha256
        if src.kind == "character_master":
            master_id = approved_id
            master_rev = src.rev
            master_sha = file_hash

        approved = AssetRecord(
            asset_id=approved_id,
            project_id=src.project_id,
            kind=src.kind,
            status="approved",
            rev=src.rev,
            prompt_raw=src.prompt_raw,
            prompt_sent=src.prompt_sent,
            seed=src.seed,
            provider=src.provider,
            model=src.model,
            image_path=str(out_path),
            sha256=file_hash,
            width=src.width,
            height=src.height,
            pivot=src.pivot,
            master_id=master_id,
            master_rev=master_rev,
            master_sha256=master_sha,
            parent_id=src.asset_id,
            reference_frame_id=src.reference_frame_id,
            mask_box=src.mask_box,
            action=src.action,
        )
        self.assets[approved_id] = approved
        return approved

    def edit_in_mask(
        self,
        source_asset_id: str,
        mask_box: Tuple[int, int, int, int],
        prompt: str,
        seed: int,
    ) -> AssetRecord:
        """Edit only pixels strictly inside mask_box; preserve outside pixels identically."""
        src = self.assets[source_asset_id]
        profile = self.profiles[src.project_id]
        prompt_sent = profile.build_prompt(prompt)

        base_img = _verified_image(src)
        x0, y0, x1, y1 = mask_box
        if not (0 <= x0 < x1 <= base_img.width and 0 <= y0 < y1 <= base_img.height):
            raise ValueError(f"Invalid mask_box {mask_box} for image {base_img.size}")

        edited = base_img.copy()
        _, _, accent = _deterministic_palette(f"edit|{prompt_sent}|{seed}")
        patch = Image.new("RGBA", (x1 - x0, y1 - y0), (*accent, 255))
        draw = ImageDraw.Draw(patch)
        draw.line((0, 0, patch.width - 1, patch.height - 1), fill=(255, 255, 255, 255), width=2)
        edited.paste(patch, (x0, y0))

        edit_id = self._next_id(f"{src.project_id}_edit")
        out_path, file_hash = self._save_png_no_overwrite(edited, f"{edit_id}_draft.png")
        record = AssetRecord(
            asset_id=edit_id,
            project_id=src.project_id,
            kind="edit",
            status="draft",
            rev=src.rev + 1,
            prompt_raw=prompt,
            prompt_sent=prompt_sent,
            seed=seed,
            provider=PROVIDER_NAME,
            model=MODEL_NAME,
            image_path=str(out_path),
            sha256=file_hash,
            width=edited.width,
            height=edited.height,
            pivot=src.pivot,
            master_id=src.master_id,
            master_rev=src.master_rev,
            master_sha256=src.master_sha256,
            parent_id=src.asset_id,
            mask_box=mask_box,
        )
        self.assets[edit_id] = record
        return record

    def generate_pose(
        self,
        master_asset_id: str,
        action: str,
        prompt: str,
        seed: int,
        prev_frame_id: Optional[str] = None,
    ) -> AssetRecord:
        """Generate a pose strictly bound to an approved immutable Character Master."""
        master = self.assets[master_asset_id]
        if master.kind != "character_master" or master.status != "approved":
            raise ValueError(
                f"Pose generation requires an approved character_master; "
                f"got kind={master.kind!r}, status={master.status!r}"
            )
        _verified_bytes(master)
        profile = self.profiles[master.project_id]
        prompt_sent = profile.build_prompt(f"{prompt} (action={action})")
        pose_id = self._next_id(f"{master.project_id}_pose_{action}")

        # Derive pose visual deterministically from master_sha256 + action + seed
        # (prev_frame_id is supplementary reference metadata only).
        digest = hashlib.sha256(f"{master.sha256}|{action}|{seed}".encode("utf-8")).digest()
        shift_x = (digest[0] % 13) - 6
        shift_y = (digest[1] % 9) - 4
        master_key = f"{master.project_id}|{master.prompt_sent}|{master.seed}"
        img = _render_mock_character(
            profile.cell_size,
            key=master_key,
            pose_shift=(shift_x, shift_y),
        )
        out_path, file_hash = self._save_png_no_overwrite(img, f"{pose_id}_draft.png")
        record = AssetRecord(
            asset_id=pose_id,
            project_id=master.project_id,
            kind="pose",
            status="draft",
            rev=1,
            prompt_raw=prompt,
            prompt_sent=prompt_sent,
            seed=seed,
            provider=PROVIDER_NAME,
            model=MODEL_NAME,
            image_path=str(out_path),
            sha256=file_hash,
            width=img.width,
            height=img.height,
            pivot=master.pivot,
            master_id=master.asset_id,
            master_rev=master.master_rev,
            master_sha256=master.master_sha256,
            parent_id=master.asset_id,
            reference_frame_id=prev_frame_id,
            action=action,
        )
        self.assets[pose_id] = record
        return record

    def export_sprite(
        self,
        asset_id: str,
        export_dir: Path,
        filename_prefix: Optional[str] = None,
    ) -> Dict[str, object]:
        """Export an approved asset as PNG RGBA + manifest JSON without overwriting."""
        asset = self.assets[asset_id]
        if asset.status != "approved":
            raise ValueError(
                f"Cannot export non-approved asset {asset_id!r} (status={asset.status!r})"
            )

        data = _verified_bytes(asset)
        export_dir = Path(export_dir)
        export_dir.mkdir(parents=True, exist_ok=True)
        prefix = filename_prefix or asset.asset_id
        png_path = export_dir / f"{prefix}.png"
        manifest_path = export_dir / f"{prefix}.manifest.json"

        if png_path.exists() or manifest_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing export files in {export_dir} for prefix {prefix!r}"
            )

        with png_path.open("xb") as export:
            export.write(data)
        exported_sha = asset.sha256

        profile = self.profiles[asset.project_id]
        manifest: Dict[str, object] = {
            "schema_version": "assetloom-manifest-v0",
            "mock_disclaimer": MOCK_DISCLAIMER,
            "asset_id": asset.asset_id,
            "kind": asset.kind,
            "status": asset.status,
            "rev": asset.rev,
            "action": asset.action,
            "profile": asdict(profile),
            "provider": asset.provider,
            "model": asset.model,
            "prompt_raw": asset.prompt_raw,
            "prompt_sent": asset.prompt_sent,
            "seed": asset.seed,
            "master_id": asset.master_id,
            "master_rev": asset.master_rev,
            "master_sha256": asset.master_sha256,
            "parent_id": asset.parent_id,
            "reference_frame_id": asset.reference_frame_id,
            "sprite": {
                "file": png_path.name,
                "mode": "RGBA",
                "width": asset.width,
                "height": asset.height,
                "pivot": {"x": asset.pivot[0], "y": asset.pivot[1]},
                "file_sha256": exported_sha,
            },
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return {
            "png_path": str(png_path),
            "manifest_path": str(manifest_path),
            "manifest": manifest,
        }

"""Phase 4-6 Studio Tools: Animation Atlas Packer, VFX Overlay Generator, UI 9-Slice.

Generates engine-ready RGBA PNGs + JSON manifests compatible with Godot 4 and Unity
without touching any external live game repository.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import uuid

from PIL import Image, ImageDraw, ImageFilter

from backend.image_ops import PROVENANCE_SCHEMA_V2, embed_png_metadata, sanitize_provenance_data


DEFAULT_CODE_ANIM_PLANS: Dict[str, Tuple[int, bool, List[Tuple[int, float, float]]]] = {
    # clip_name: (fps, loop, [(dx_px, scale_y, rotation_deg), ...])
    "idle": (8, True, [(0, 1.0, 0.0), (0, 1.015, 0.4), (0, 1.02, 0.0), (0, 0.99, -0.3)]),
    "attack": (16, False, [(0, 1.0, 0.0), (-8, 0.98, 4.0), (16, 1.0, -5.0), (8, 0.99, -2.0)]),
    "hit": (16, False, [(0, 1.0, 0.0), (-12, 0.95, 9.0), (-5, 0.98, 4.0), (0, 1.0, 0.0)]),
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


FOOT_SCAN_ROWS = 24  # lowest pixel rows used to find the planted foot center


def _foot_center_x(im: Image.Image) -> float:
    """Horizontal center of the lowest opaque rows (the planted foot line).

    Matches the SVHK pilot workers' grounding rule so capes, weapons or an
    asymmetric silhouette do not pull the foot off the Godot pivot line.
    """
    alpha = im.getchannel("A")
    width, height = im.size
    strip = alpha.crop((0, max(0, height - FOOT_SCAN_ROWS), width, height))
    box = strip.getbbox()
    if box is None:
        return width / 2.0
    return (box[0] + box[2]) / 2.0


def _pivot_metadata(cell_size: int, pivot: Tuple[float, float]) -> Dict[str, Any]:
    """Pixel pivot and Godot Sprite2D/AnimatedSprite2D (centered=true) offset."""
    pivot_px = {
        "x": round(cell_size * pivot[0]),
        "y": round(cell_size * pivot[1]),
    }
    return {
        "pivot_px": pivot_px,
        "godot": {
            "centered": True,
            # Godot draws the frame at offset - frame_size/2 when centered.
            # Derive from pivot_px so the rounded pixel lands exactly on origin.
            "offset": {
                "x": round(cell_size / 2 - pivot_px["x"], 4),
                "y": round(cell_size / 2 - pivot_px["y"], 4),
            },
        },
    }


def _place_on_cell(
    src: Image.Image,
    cell_size: int,
    pivot: Tuple[float, float],
    dx: int = 0,
    sy: float = 1.0,
    deg: float = 0.0,
) -> Image.Image:
    im = src.convert("RGBA")
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
    target_h = max(16, int(cell_size * 0.78))
    scale = min((cell_size - 16) / max(1, im.width), target_h / max(1, im.height))
    new_w = max(1, round(im.width * scale))
    new_h = max(1, round(im.height * scale * sy))
    im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
    if deg:
        im = im.rotate(deg, resample=Image.Resampling.BICUBIC, expand=True)
        b2 = im.getbbox()
        if b2:
            im = im.crop(b2)
    anchor_x = round(cell_size * pivot[0])
    anchor_y = round(cell_size * pivot[1])
    foot_x = _foot_center_x(im)
    left = round(anchor_x + dx - foot_x)
    left = max(2, min(cell_size - im.width - 2, left))
    top = max(2, min(cell_size - im.height - 2, anchor_y - im.height))
    canvas = Image.new("RGBA", (cell_size, cell_size), (0, 0, 0, 0))
    canvas.alpha_composite(im, (left, top))
    return canvas


def pack_animation_atlas(
    *,
    out_dir: Path,
    project_id: str,
    character_name: str,
    base_png: bytes,
    cell_size: int = 320,
    pivot: Tuple[float, float] = (0.5, 0.9375),
    target_engine: str = "Godot 4",
    fps: int = 12,
    clip_plans: Optional[Dict[str, Tuple[int, bool, List[Tuple[int, float, float]]]]] = None,
    clip_frames: Optional[Dict[str, List[bytes]]] = None,
) -> Dict[str, Any]:
    """Pack real approved pose frames and/or code-transformed clips into an RGBA animation atlas."""
    plans = clip_plans or DEFAULT_CODE_ANIM_PLANS
    src = Image.open(io.BytesIO(base_png)).convert("RGBA")
    rendered: List[Tuple[str, Image.Image]] = []
    animations: Dict[str, Any] = {}

    if clip_frames:
        for clip, frame_bytes_list in clip_frames.items():
            if not frame_bytes_list:
                continue
            frame_ids: List[str] = []
            for idx, fb in enumerate(frame_bytes_list):
                fid = f"{clip}_{idx:02d}"
                frame_im = Image.open(io.BytesIO(fb)).convert("RGBA")
                rendered.append((fid, _place_on_cell(frame_im, cell_size, pivot)))
                frame_ids.append(fid)
            default_fps, default_loop = plans.get(clip, (fps, clip == "idle"))[:2]
            animations[clip] = {
                "fps": default_fps,
                "loop": default_loop,
                "source": "approved_keyframes",
                "frames": frame_ids,
            }
    else:
        for clip, (clip_fps, loop, transforms) in plans.items():
            frame_ids = []
            for idx, (dx, sy, deg) in enumerate(transforms):
                fid = f"{clip}_{idx:02d}"
                rendered.append((fid, _place_on_cell(src, cell_size, pivot, dx=dx, sy=sy, deg=deg)))
                frame_ids.append(fid)
            animations[clip] = {
                "fps": clip_fps,
                "loop": loop,
                "source": "code_transform",
                "frames": frame_ids,
            }

    if not rendered:
        raise ValueError("No frames provided for animation atlas packing")

    cols = min(8, max(1, len(rendered)))
    rows = math.ceil(len(rendered) / cols)
    atlas = Image.new("RGBA", (cols * cell_size, rows * cell_size), (0, 0, 0, 0))
    frames_meta: Dict[str, Any] = {}
    pivot_meta = _pivot_metadata(cell_size, pivot)

    for idx, (fid, frame_im) in enumerate(rendered):
        x = (idx % cols) * cell_size
        y = (idx // cols) * cell_size
        atlas.alpha_composite(frame_im, (x, y))
        frames_meta[fid] = {
            "frame": {"x": x, "y": y, "w": cell_size, "h": cell_size},
            "pivot": {"x": pivot[0], "y": pivot[1]},
            "pivot_px": pivot_meta["pivot_px"],
        }

    atlas_id = f"atlas_{uuid.uuid4().hex[:8]}"
    pkg_dir = out_dir / atlas_id
    pkg_dir.mkdir(parents=True, exist_ok=False)

    raw_buf = io.BytesIO()
    atlas.save(raw_buf, format="PNG")
    atlas_provenance = sanitize_provenance_data(
        {
            "schema_version": PROVENANCE_SCHEMA_V2,
            "workflow_version": "atlas_packer_v1",
            "reproducibility": {
                "mode": "deterministic_pack",
                "pixel_identical_guaranteed": False,
                "note": "Atlas packing metadata records layout and pivot parameters for replay.",
            },
            "atlas_id": atlas_id,
            "project_id": project_id,
            "character_name": character_name,
            "target_engine": target_engine,
            "cell_size": cell_size,
            "pivot": {"x": pivot[0], "y": pivot[1]},
            "pivot_px": pivot_meta["pivot_px"],
            "godot": pivot_meta["godot"],
        }
    )
    png_bytes = embed_png_metadata(raw_buf.getvalue(), atlas_provenance)
    png_sha = _sha(png_bytes)
    png_path = pkg_dir / f"{atlas_id}.png"
    json_path = pkg_dir / f"{atlas_id}.json"
    png_path.write_bytes(png_bytes)

    manifest = sanitize_provenance_data(
        {
            "schema": "assetloom-atlas-v1",
            "provenance_schema": PROVENANCE_SCHEMA_V2,
            "atlas_id": atlas_id,
            "project_id": project_id,
            "character_name": atlas_provenance["character_name"],
            "target_engine": target_engine,
            "meta": {
                "image": png_path.name,
                "format": "RGBA PNG",
                "size": {"w": atlas.width, "h": atlas.height},
                "cell": {"w": cell_size, "h": cell_size},
                "columns": cols,
                "rows": rows,
                "frame_count": len(rendered),
                "pivot": {"x": pivot[0], "y": pivot[1]},
                "pivot_px": pivot_meta["pivot_px"],
                "godot": pivot_meta["godot"],
                "file_hash": png_sha,
            },
            "frames": frames_meta,
            "animations": animations,
        }
    )
    json_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    json_path.write_bytes(json_bytes)
    return {
        "atlas_id": atlas_id,
        "png_path": str(png_path),
        "manifest_path": str(json_path),
        "png_sha256": png_sha,
        "manifest": manifest,
    }


def generate_vfx_overlay(
    *,
    out_dir: Path,
    project_id: str,
    skill_name: str,
    motif: str = "wave",
    primary_rgb: Tuple[int, int, int] = (92, 192, 220),
    accent_rgb: Tuple[int, int, int] = (255, 224, 140),
    size: int = 512,
    duration_seconds: float = 0.45,
) -> Dict[str, Any]:
    """Generate a standalone RGBA VFX overlay sprite + timing.json (detached from hero sprite)."""
    if motif not in {"wave", "drum", "ink", "slash", "burst"}:
        raise ValueError(f"Unsupported VFX motif: {motif!r}")
    base = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    solid = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(solid)
    cx, cy = size // 2, size // 2

    if motif in {"wave", "slash"}:
        for i in range(3):
            w = int(size * (0.26 + 0.05 * i))
            h = int(size * (0.10 + 0.04 * i))
            pts = [
                (cx + w * math.cos(math.radians(185 + t * 3.1)), cy + h * math.sin(math.radians(185 + t * 3.1)))
                for t in range(65)
            ]
            color = primary_rgb if i % 2 == 0 else accent_rgb
            draw.line(pts, fill=(*color, 190), width=6 + i * 2)
    elif motif == "drum":
        for i in range(3):
            rx = int(size * (0.22 + 0.07 * i))
            ry = int(size * (0.12 + 0.05 * i))
            draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), outline=(*accent_rgb, 185), width=4 + i)
    elif motif == "ink":
        for i in range(3):
            pts = [
                (cx - size * 0.25 + t * (size * 0.008), cy + math.sin(t * 0.18 + i) * (size * 0.08) + (i - 1) * 28)
                for t in range(60)
            ]
            draw.line(pts, fill=(*(primary_rgb if i % 2 == 0 else accent_rgb), 185), width=7 + i * 2)
    else:  # burst
        for k in range(12):
            ang = k * (math.pi / 6.0)
            r0 = size * 0.08
            r1 = size * (0.34 if k % 2 == 0 else 0.24)
            draw.line(
                [(cx + math.cos(ang) * r0, cy + math.sin(ang) * r0), (cx + math.cos(ang) * r1, cy + math.sin(ang) * r1)],
                fill=(*(accent_rgb if k % 2 == 0 else primary_rgb), 210),
                width=6,
            )

    halo = solid.filter(ImageFilter.GaussianBlur(radius=max(3, size // 64)))
    base.alpha_composite(halo)
    base.alpha_composite(solid)

    vfx_id = f"vfx_{uuid.uuid4().hex[:8]}"
    pkg_dir = out_dir / vfx_id
    pkg_dir.mkdir(parents=True, exist_ok=False)
    buf = io.BytesIO()
    base.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    png_sha = _sha(png_bytes)
    png_path = pkg_dir / f"{vfx_id}.png"
    timing_path = pkg_dir / "timing.json"
    png_path.write_bytes(png_bytes)

    timing = {
        "schema": "assetloom-vfx-v1",
        "vfx_id": vfx_id,
        "project_id": project_id,
        "skill_name": skill_name,
        "motif": motif,
        "file": png_path.name,
        "file_hash": png_sha,
        "size": {"w": size, "h": size},
        "duration_seconds": duration_seconds,
        "layer": "overlay",
    }
    timing_path.write_text(json.dumps(timing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "vfx_id": vfx_id,
        "png_path": str(png_path),
        "timing_path": str(timing_path),
        "png_sha256": png_sha,
        "timing": timing,
    }


def export_nine_slice_ui(
    *,
    out_dir: Path,
    project_id: str,
    source_png: bytes,
    left: int,
    right: int,
    top: int,
    bottom: int,
    preview_size: Tuple[int, int] = (480, 180),
) -> Dict[str, Any]:
    """Validate 9-slice margins, render a stretched preview, and emit engine 9-slice manifest."""
    im = Image.open(io.BytesIO(source_png)).convert("RGBA")
    w, h = im.size
    if left < 0 or right < 0 or top < 0 or bottom < 0:
        raise ValueError("9-slice margins must be >= 0")
    if left + right >= w or top + bottom >= h:
        raise ValueError(f"9-slice margins ({left},{right},{top},{bottom}) exceed image size {(w, h)}")

    pw, ph = preview_size
    if pw <= left + right or ph <= top + bottom:
        raise ValueError("preview_size must be larger than margins")

    mid_w = pw - left - right
    mid_h = ph - top - bottom

    out = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    # 9 regions: corners (1:1), edges (1D stretch), center (2D stretch)
    patches = [
        ((0, 0, left, top), (0, 0, left, top)),
        ((left, 0, w - right, top), (left, 0, mid_w, top)),
        ((w - right, 0, w, top), (pw - right, 0, right, top)),
        ((0, top, left, h - bottom), (0, top, left, mid_h)),
        ((left, top, w - right, h - bottom), (left, top, mid_w, mid_h)),
        ((w - right, top, w, h - bottom), (pw - right, top, right, mid_h)),
        ((0, h - bottom, left, h), (0, ph - bottom, left, bottom)),
        ((left, h - bottom, w - right, h), (left, ph - bottom, mid_w, bottom)),
        ((w - right, h - bottom, w, h), (pw - right, ph - bottom, right, bottom)),
    ]
    for (sx0, sy0, sx1, sy1), (dx, dy, dw, dh) in patches:
        if sx1 > sx0 and sy1 > sy0 and dw > 0 and dh > 0:
            crop = im.crop((sx0, sy0, sx1, sy1))
            if crop.size != (dw, dh):
                crop = crop.resize((dw, dh), Image.Resampling.LANCZOS)
            out.alpha_composite(crop, (dx, dy))

    slice_id = f"ui9_{uuid.uuid4().hex[:8]}"
    pkg_dir = out_dir / slice_id
    pkg_dir.mkdir(parents=True, exist_ok=False)
    src_path = pkg_dir / f"{slice_id}_source.png"
    prev_path = pkg_dir / f"{slice_id}_preview.png"
    json_path = pkg_dir / f"{slice_id}.json"

    src_buf = io.BytesIO()
    im.save(src_buf, format="PNG")
    src_bytes = src_buf.getvalue()
    prev_buf = io.BytesIO()
    out.save(prev_buf, format="PNG")
    prev_bytes = prev_buf.getvalue()

    src_path.write_bytes(src_bytes)
    prev_path.write_bytes(prev_bytes)

    manifest = {
        "schema": "assetloom-ui-9slice-v1",
        "slice_id": slice_id,
        "project_id": project_id,
        "source_size": {"w": w, "h": h},
        "margins": {"left": left, "right": right, "top": top, "bottom": bottom},
        "godot_stylebox_texture": {
            "texture_margin_left": left,
            "texture_margin_top": top,
            "texture_margin_right": right,
            "texture_margin_bottom": bottom,
        },
        "unity_sprite_border": [left, bottom, right, top],
        "source_file": src_path.name,
        "source_sha256": _sha(src_bytes),
        "preview_file": prev_path.name,
        "preview_sha256": _sha(prev_bytes),
    }
    json_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "slice_id": slice_id,
        "source_path": str(src_path),
        "preview_path": str(prev_path),
        "manifest_path": str(json_path),
        "manifest": manifest,
    }

"""Phase 4-6 Studio Tools: Animation Atlas Packer, VFX Overlay Generator, UI 9-Slice.

Generates engine-ready RGBA PNGs + JSON manifests compatible with Godot 4 and Unity
without touching any external live game repository.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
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


def export_godot_character_bundle(
    *,
    out_dir: Path,
    project_id: str,
    character_name: str,
    base_png: bytes,
    cell_size: int = 256,
    pivot: Tuple[float, float] = (0.5, 0.9375),
    fps: int = 12,
    clip_frames: Optional[Dict[str, List[bytes]]] = None,
) -> Dict[str, Any]:
    """Export a self-contained Godot 4 character bundle (RGBA atlas, .tres, .tscn, verify_import.gd).

    Reuses ``pack_animation_atlas`` so the Godot ``centered=true`` sprite offset
    matches the exact planted foot pivot coordinates. Never fabricates editor signoff.
    """
    bundle_root = Path(out_dir)
    bundle_root.mkdir(parents=True, exist_ok=True)
    atlas_res = pack_animation_atlas(
        out_dir=bundle_root,
        project_id=project_id,
        character_name=character_name,
        base_png=base_png,
        cell_size=cell_size,
        pivot=pivot,
        target_engine="Godot 4",
        fps=fps,
        clip_frames=clip_frames,
    )
    atlas_dir = Path(atlas_res["png_path"]).parent
    manifest = atlas_res["manifest"]
    atlas_png_path = atlas_dir / "atlas.png"
    atlas_json_path = atlas_dir / "atlas.json"
    shutil.copyfile(atlas_res["png_path"], atlas_png_path)
    atlas_json_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Build Godot 4 SpriteFrames (.tres) with AtlasTexture sub-resources per frame
    frames_dict: Dict[str, Dict[str, Any]] = manifest["frames"]
    anims_dict: Dict[str, Dict[str, Any]] = manifest["animations"]
    sub_resources: List[str] = []
    frame_sub_id: Dict[str, str] = {}
    for idx, (fid, fmeta) in enumerate(frames_dict.items()):
        sid = f"AtlasTexture_{idx:02d}"
        frame_sub_id[fid] = sid
        rect = fmeta["frame"]
        sub_resources.append(
            f'[sub_resource type="AtlasTexture" id="{sid}"]\n'
            'atlas = ExtResource("1_atlas")\n'
            f'region = Rect2({rect["x"]}, {rect["y"]}, {rect["w"]}, {rect["h"]})\n'
        )

    anim_blocks: List[str] = []
    for clip_name, ameta in anims_dict.items():
        frame_entries = ", ".join(
            f'{{\n"duration": 1.0,\n"texture": SubResource("{frame_sub_id[fid]}")\n}}'
            for fid in ameta["frames"]
        )
        loop_val = "true" if ameta.get("loop", False) else "false"
        speed_val = float(ameta.get("fps", fps))
        anim_blocks.append(
            "{\n"
            f'"frames": [{frame_entries}],\n'
            f'"loop": {loop_val},\n'
            f'"name": &"{clip_name}",\n'
            f'"speed": {speed_val}\n'
            "}"
        )

    load_steps = len(sub_resources) + 2
    tres_content = (
        f'[gd_resource type="SpriteFrames" load_steps={load_steps} format=3]\n\n'
        '[ext_resource type="Texture2D" path="res://atlas.png" id="1_atlas"]\n\n'
        + "\n".join(sub_resources)
        + "\n[resource]\nanimations = ["
        + ", ".join(anim_blocks)
        + "]\n"
    )
    tres_path = atlas_dir / "character_frames.tres"
    tres_path.write_text(tres_content, encoding="utf-8")

    # Build Godot 4 AnimatedSprite2D scene (.tscn) using exact planted foot offset
    godot_offset = manifest["meta"]["godot"]["offset"]
    offset_x = float(godot_offset["x"])
    offset_y = float(godot_offset["y"])
    default_anim = "idle" if "idle" in anims_dict else next(iter(anims_dict.keys()))
    tscn_content = (
        '[gd_scene load_steps=2 format=3]\n\n'
        '[ext_resource type="SpriteFrames" path="res://character_frames.tres" id="1_frames"]\n\n'
        f'[node name="{character_name}" type="AnimatedSprite2D"]\n'
        'centered = true\n'
        f'offset = Vector2({offset_x}, {offset_y})\n'
        'sprite_frames = ExtResource("1_frames")\n'
        f'animation = &"{default_anim}"\n'
    )
    tscn_path = atlas_dir / "character.tscn"
    tscn_path.write_text(tscn_content, encoding="utf-8")

    project_godot_path = atlas_dir / "project.godot"
    project_godot_path.write_text(
        '; Minimal AssetLoom Godot 4 import smoke project.\n'
        'config_version=5\n\n'
        '[application]\n'
        f'config/name="AssetLoomSmoke_{project_id}"\n'
        'run/main_scene="res://character.tscn"\n',
        encoding="utf-8",
    )

    verify_gd_path = atlas_dir / "verify_import.gd"
    expected_checks = json.dumps(
        {
            "offset_x": offset_x,
            "offset_y": offset_y,
            "clips": {
                k: {
                    "fps": float(v["fps"]),
                    "loop": bool(v["loop"]),
                    "frames": len(v["frames"]),
                    "frame_regions": [
                        [
                            int(frames_dict[fid]["frame"]["x"]),
                            int(frames_dict[fid]["frame"]["y"]),
                            int(frames_dict[fid]["frame"]["w"]),
                            int(frames_dict[fid]["frame"]["h"]),
                        ]
                        for fid in v["frames"]
                    ],
                }
                for k, v in anims_dict.items()
            },
        },
        ensure_ascii=False,
    )
    verify_gd_path.write_text(
        "extends SceneTree\n"
        f'const EXPECTED_JSON := {json.dumps(expected_checks)}\n\n'
        "func _fail(node: Node, msg: String) -> void:\n"
        "\tif node != null:\n"
        "\t\tnode.free()\n"
        "\tpush_error(msg)\n"
        "\tquit(1)\n\n"
        "func _init() -> void:\n"
        "\tvar expected: Dictionary = JSON.parse_string(EXPECTED_JSON)\n"
        '\tvar packed: PackedScene = load("res://character.tscn")\n'
        "\tif packed == null:\n"
        '\t\t_fail(null, "Failed to load res://character.tscn")\n'
        "\t\treturn\n"
        "\tvar node := packed.instantiate() as AnimatedSprite2D\n"
        "\tif node == null or not node.centered:\n"
        '\t\t_fail(node, "AnimatedSprite2D invalid or centered != true")\n'
        "\t\treturn\n"
        '\tif absf(node.offset.x - float(expected["offset_x"])) > 0.01 or absf(node.offset.y - float(expected["offset_y"])) > 0.01:\n'
        '\t\t_fail(node, "Pivot offset mismatch: %s" % [node.offset])\n'
        "\t\treturn\n"
        '\tvar tex: Texture2D = load("res://atlas.png")\n'
        "\tif tex == null:\n"
        '\t\t_fail(node, "Failed to load res://atlas.png")\n'
        "\t\treturn\n"
        "\tvar img: Image = tex.get_image()\n"
        "\tif img == null:\n"
        '\t\t_fail(node, "atlas.png returned null Image")\n'
        "\t\treturn\n"
        "\tvar alpha_mode: int = img.detect_alpha()\n"
        "\tif alpha_mode == Image.ALPHA_NONE:\n"
        '\t\t_fail(node, "atlas.png missing alpha channel")\n'
        "\t\treturn\n"
        '\tvar alpha_mode_name := "ALPHA_NONE"\n'
        "\tif alpha_mode == Image.ALPHA_BIT:\n"
        '\t\talpha_mode_name = "ALPHA_BIT"\n'
        "\telif alpha_mode == Image.ALPHA_BLEND:\n"
        '\t\talpha_mode_name = "ALPHA_BLEND"\n'
        "\tvar sf: SpriteFrames = node.sprite_frames\n"
        "\tif sf == null:\n"
        '\t\t_fail(node, "AnimatedSprite2D missing SpriteFrames")\n'
        "\t\treturn\n"
        '\tvar clips: Dictionary = expected["clips"]\n'
        "\tvar clips_evidence: Dictionary = {}\n"
        "\tfor clip_name in clips.keys():\n"
        "\t\tvar anim_sn := StringName(clip_name)\n"
        "\t\tif not sf.has_animation(anim_sn):\n"
        '\t\t\t_fail(node, "Missing animation: %s" % clip_name)\n'
        "\t\t\treturn\n"
        "\t\tvar cfg: Dictionary = clips[clip_name]\n"
        "\t\tvar actual_fps: float = sf.get_animation_speed(anim_sn)\n"
        '\t\tif absf(actual_fps - float(cfg["fps"])) > 0.01:\n'
        '\t\t\t_fail(node, "FPS mismatch for %s: got %s expected %s" % [clip_name, actual_fps, cfg["fps"]])\n'
        "\t\t\treturn\n"
        "\t\tvar actual_loop: bool = sf.get_animation_loop(anim_sn)\n"
        '\t\tif actual_loop != bool(cfg["loop"]):\n'
        '\t\t\t_fail(node, "Loop mismatch for %s: got %s expected %s" % [clip_name, actual_loop, cfg["loop"]])\n'
        "\t\t\treturn\n"
        "\t\tvar actual_count: int = sf.get_frame_count(anim_sn)\n"
        '\t\tif actual_count != int(cfg["frames"]):\n'
        '\t\t\t_fail(node, "Frame count mismatch for %s: got %d expected %d" % [clip_name, actual_count, int(cfg["frames"])])\n'
        "\t\t\treturn\n"
        '\t\tvar expected_regions: Array = cfg["frame_regions"]\n'
        "\t\tvar actual_regions: Array = []\n"
        "\t\tfor i in range(actual_count):\n"
        "\t\t\tvar frame_tex := sf.get_frame_texture(anim_sn, i) as AtlasTexture\n"
        "\t\t\tif frame_tex == null or frame_tex.atlas == null:\n"
        '\t\t\t\t_fail(node, "Invalid AtlasTexture for %s frame %d" % [clip_name, i])\n'
        "\t\t\t\treturn\n"
        "\t\t\tvar r: Rect2 = frame_tex.region\n"
        "\t\t\tvar exp_r: Array = expected_regions[i]\n"
        "\t\t\tif absf(r.position.x - float(exp_r[0])) > 0.01 or absf(r.position.y - float(exp_r[1])) > 0.01 or absf(r.size.x - float(exp_r[2])) > 0.01 or absf(r.size.y - float(exp_r[3])) > 0.01:\n"
        '\t\t\t\t_fail(node, "Frame region mismatch for %s frame %d: got %s expected %s" % [clip_name, i, r, exp_r])\n'
        "\t\t\t\treturn\n"
        "\t\t\tactual_regions.append([int(round(r.position.x)), int(round(r.position.y)), int(round(r.size.x)), int(round(r.size.y))])\n"
        "\t\tnode.play(anim_sn)\n"
        "\t\tvar playback_ok: bool = node.is_playing() and node.animation == anim_sn\n"
        "\t\tfor i in range(actual_count):\n"
        "\t\t\tnode.frame = i\n"
        "\t\t\tvar cur_tex := sf.get_frame_texture(node.animation, node.frame) as AtlasTexture\n"
        "\t\t\tif node.frame != i or cur_tex == null:\n"
        "\t\t\t\tplayback_ok = false\n"
        "\t\t\t\tbreak\n"
        "\t\t\tvar cr: Rect2 = cur_tex.region\n"
        "\t\t\tvar exp_cr: Array = expected_regions[i]\n"
        "\t\t\tif absf(cr.position.x - float(exp_cr[0])) > 0.01 or absf(cr.position.y - float(exp_cr[1])) > 0.01 or absf(cr.size.x - float(exp_cr[2])) > 0.01 or absf(cr.size.y - float(exp_cr[3])) > 0.01:\n"
        "\t\t\t\tplayback_ok = false\n"
        "\t\t\t\tbreak\n"
        "\t\tnode.stop()\n"
        "\t\tif not playback_ok:\n"
        '\t\t\t_fail(node, "Playback verification failed for %s" % clip_name)\n'
        "\t\t\treturn\n"
        "\t\tclips_evidence[clip_name] = {\n"
        '\t\t\t"fps": actual_fps,\n'
        '\t\t\t"loop": actual_loop,\n'
        '\t\t\t"frame_count": actual_count,\n'
        '\t\t\t"frame_regions": actual_regions,\n'
        '\t\t\t"playback_verified": playback_ok,\n'
        "\t\t}\n"
        "\tvar evidence: Dictionary = {\n"
        '\t\t"godot_version": str(Engine.get_version_info()["string"]),\n'
        '\t\t"centered": node.centered,\n'
        '\t\t"offset": [node.offset.x, node.offset.y],\n'
        '\t\t"alpha_detected": alpha_mode != Image.ALPHA_NONE,\n'
        '\t\t"alpha_mode": alpha_mode,\n'
        '\t\t"alpha_mode_name": alpha_mode_name,\n'
        '\t\t"atlas_size": [tex.get_width(), tex.get_height()],\n'
        '\t\t"clips": clips_evidence,\n'
        "\t}\n"
        "\tnode.free()\n"
        '\tprint("GODOT_IMPORT_EVIDENCE:" + JSON.stringify(evidence))\n'
        '\tprint("GODOT_IMPORT_SMOKE_OK")\n'
        "\tquit(0)\n",
        encoding="utf-8",
    )

    return {
        "atlas_id": atlas_res["atlas_id"],
        "bundle_dir": str(atlas_dir),
        "atlas_png": str(atlas_png_path),
        "atlas_json": str(atlas_json_path),
        "sprite_frames_tres": str(tres_path),
        "scene_tscn": str(tscn_path),
        "project_godot": str(project_godot_path),
        "verify_script": str(verify_gd_path),
        "png_sha256": atlas_res["png_sha256"],
        "manifest": manifest,
    }


def _find_godot_binary() -> Optional[str]:
    env_bin = os.environ.get("ASSETLOOM_GODOT_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for name in ("godot4", "godot", "godot4.exe", "godot.exe"):
        found = shutil.which(name)
        if found:
            return found
    return None


def run_godot_import_smoke(bundle_dir: Path, *, timeout_s: int = 30) -> Dict[str, Any]:
    """Validate a Godot 4 export bundle honestly (real headless import if binary exists)."""
    bdir = Path(bundle_dir)
    required = [
        "atlas.png",
        "atlas.json",
        "character_frames.tres",
        "character.tscn",
        "project.godot",
        "verify_import.gd",
    ]
    missing = [name for name in required if not (bdir / name).is_file()]
    static_ok = not missing
    has_alpha = False
    if (bdir / "atlas.png").is_file():
        with Image.open(bdir / "atlas.png") as im:
            im_rgba = im.convert("RGBA")
            extrema = im_rgba.getchannel("A").getextrema()
            has_alpha = extrema is not None and extrema[0] < 255 and extrema[1] > 0
            if not has_alpha:
                static_ok = False

    godot_bin = _find_godot_binary()
    if godot_bin is None:
        return {
            "static_bundle_valid": static_ok,
            "missing_files": missing,
            "has_transparent_alpha": has_alpha,
            "godot_binary_found": False,
            "godot_binary_path": None,
            "godot_editor_verified": False,
            "reason": "Godot 4 executable not found (checked ASSETLOOM_GODOT_BIN and PATH); no editor signoff fabricated.",
        }

    try:
        ver_info_proc = subprocess.run(
            [godot_bin, "--version"],
            capture_output=True,
            text=True,
            timeout=min(timeout_s, 15),
        )
        godot_version = (ver_info_proc.stdout or ver_info_proc.stderr).strip()
        imp_proc = subprocess.run(
            [godot_bin, "--headless", "--import", "--path", str(bdir)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        atlas_imported_file_exists = (bdir / "atlas.png.import").is_file()
        ver_proc = subprocess.run(
            [godot_bin, "--headless", "--path", str(bdir), "--script", "res://verify_import.gd"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        evidence: Optional[Dict[str, Any]] = None
        for line in ver_proc.stdout.splitlines():
            if line.startswith("GODOT_IMPORT_EVIDENCE:"):
                raw = line[len("GODOT_IMPORT_EVIDENCE:"):].strip()
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        evidence = parsed
                except json.JSONDecodeError:
                    evidence = None
                break
        verified = (
            static_ok
            and atlas_imported_file_exists
            and imp_proc.returncode == 0
            and ver_proc.returncode == 0
            and "GODOT_IMPORT_SMOKE_OK" in (ver_proc.stdout + ver_proc.stderr)
            and isinstance(evidence, dict)
        )
        return {
            "static_bundle_valid": static_ok,
            "missing_files": missing,
            "has_transparent_alpha": has_alpha,
            "godot_binary_found": True,
            "godot_binary_path": godot_bin,
            "godot_version": godot_version,
            "atlas_imported_file_exists": atlas_imported_file_exists,
            "godot_editor_verified": verified,
            "import_exit_code": imp_proc.returncode,
            "verify_exit_code": ver_proc.returncode,
            "evidence": evidence,
            "import_stdout": imp_proc.stdout.strip(),
            "import_stderr": imp_proc.stderr.strip(),
            "verify_stdout": ver_proc.stdout.strip(),
            "verify_stderr": ver_proc.stderr.strip(),
            "reason": "OK" if verified else "Godot headless import smoke failed; inspect import/verify stdout/stderr.",
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "static_bundle_valid": static_ok,
            "missing_files": missing,
            "has_transparent_alpha": has_alpha,
            "godot_binary_found": True,
            "godot_binary_path": godot_bin,
            "godot_editor_verified": False,
            "reason": f"Godot headless execution error: {exc}",
        }

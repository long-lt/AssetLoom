"""Pure image-processing utilities for AssetLoom (masking, infill, PNG provenance).

Inspired by InvokeAI Level-B design principles (clean-room implementation using
Pillow + NumPy; no upstream code copied):
- Supports both rectangular mask_box and freehand alpha/grayscale mask_png.
- Strict boundary clamping: every RGBA pixel outside (mask + feather_px) is
  guaranteed 100% bit-identical to the original image.
- Pre-inpaint infill to seed masked regions with smooth boundary colors.
- PNG tEXt chunk provenance embedding and extraction.
"""
from __future__ import annotations

from collections import deque
import io
import json
from pathlib import Path
import re
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, PngImagePlugin


PROVENANCE_PNG_KEY = "assetloom_provenance"
PROVENANCE_SCHEMA_V2 = "assetloom-provenance-v2"
PROVENANCE_SCHEMA_V1_LEGACY = "assetloom-provenance-v1-legacy"

_SENSITIVE_KEY_TOKENS = (
    "token",
    "secret",
    "password",
    "passwd",
    "api_key",
    "apikey",
    "authorization",
    "bearer",
    "cookie",
    "credential",
)
_SAFE_MODEL_EXTS = {".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".onnx", ".gguf"}
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-~+/=]{6,}")
_KNOWN_TOKEN_RE = re.compile(
    r"\b(?:hf_[A-Za-z0-9]{8,}|gh[pousr]_[A-Za-z0-9]{8,}|sk-[A-Za-z0-9_\-]{12,}|AIza[0-9A-Za-z\-_]{16,})\b"
)
_KV_SECRET_RE = re.compile(
    r"(?i)\b(api_key|apikey|token|secret|password|passwd|auth_token)\s*([:=])\s*([^\s,;\"']+)"
)
_FILE_URI_RE = re.compile(r"(?i)file://[^\s\"',;)\]}]+")
_WIN_ABS_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s\"',;)\]}]+")
_UNC_PATH_RE = re.compile(r"\\\\[A-Za-z0-9._-]+\\[^\s\"',;)\]}]+")
_POSIX_PRIVATE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_:/])/(?:Users|home|root|tmp|var|etc|opt|mnt|Volumes|private|proc|sys)/[^\s\"',;)\]}]+"
)


def _redact_path_match(match: re.Match[str]) -> str:
    raw = match.group(0)
    tail = raw.rstrip(".,;:)]}")
    suffix_punct = raw[len(tail) :]
    name = Path(tail.replace("\\", "/")).name
    if Path(name).suffix.lower() in _SAFE_MODEL_EXTS:
        return f"{name}{suffix_punct}"
    return f"[REDACTED_PATH]{suffix_punct}"


def sanitize_provenance_text(text: str) -> str:
    """Strip auth tokens and absolute private filesystem paths from provenance strings."""
    cleaned = _BEARER_RE.sub("Bearer [REDACTED]", text)
    cleaned = _KNOWN_TOKEN_RE.sub("[REDACTED]", cleaned)
    cleaned = _KV_SECRET_RE.sub(r"\1\2[REDACTED]", cleaned)
    cleaned = _FILE_URI_RE.sub("[REDACTED_PATH]", cleaned)
    cleaned = _UNC_PATH_RE.sub(_redact_path_match, cleaned)
    cleaned = _WIN_ABS_PATH_RE.sub(_redact_path_match, cleaned)
    cleaned = _POSIX_PRIVATE_PATH_RE.sub(_redact_path_match, cleaned)
    return cleaned


def sanitize_provenance_data(value: Any) -> Any:
    """Recursively sanitize provenance payloads so no tokens or absolute private paths leak."""
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            low = key_str.lower()
            if any(tok in low for tok in _SENSITIVE_KEY_TOKENS):
                continue
            out[key_str] = sanitize_provenance_data(v)
        return out
    if isinstance(value, list):
        return [sanitize_provenance_data(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_provenance_data(item) for item in value]
    if isinstance(value, Path):
        return sanitize_provenance_text(str(value))
    if isinstance(value, str):
        return sanitize_provenance_text(value)
    return value


def build_replay_provenance(
    *,
    prompt_raw: str,
    prompt_sent: str,
    negative_prompt: str = "",
    negative_prompt_raw: Optional[str] = None,
    seed: int = 0,
    sampler: Optional[str] = None,
    scheduler: Optional[str] = None,
    steps: Optional[int] = None,
    cfg: Optional[float] = None,
    width: int,
    height: int,
    model: str,
    provider: str,
    precision: Optional[str] = None,
    workflow_version: str = "assetloom_workflow_v1",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a versioned, privacy-sanitized v2 PNG provenance payload for generation replay.

    Explicitly distinguishes best-effort parameter replay from pixel-identical
    reproduction (cross-GPU/driver nondeterminism), and keeps original user
    prompts distinct from effective prompts sent to image models.
    """
    effective_prompts: Dict[str, Any] = {
        "prompt_raw": prompt_raw,
        "prompt_sent": prompt_sent,
        "negative_prompt": negative_prompt,
    }
    if negative_prompt_raw is not None:
        effective_prompts["negative_prompt_raw"] = negative_prompt_raw
    original_prompts: Dict[str, Any] = {
        "prompt_raw": prompt_raw,
        "negative_prompt_raw": negative_prompt_raw if negative_prompt_raw is not None else negative_prompt,
    }
    payload: Dict[str, Any] = {
        "schema_version": PROVENANCE_SCHEMA_V2,
        "reproducibility": {
            "mode": "replay_parameters",
            "pixel_identical_guaranteed": False,
            "note": (
                "Replay metadata records effective generation parameters for best-effort "
                "reproduction; hardware, driver, and runtime nondeterminism mean replay is "
                "not guaranteed to be pixel-identical to this exported image."
            ),
        },
        "original_prompts": original_prompts,
        "effective_prompts": effective_prompts,
        "generation": {
            "seed": int(seed),
            "sampler": sampler,
            "scheduler": scheduler,
            "steps": int(steps) if steps is not None else None,
            "cfg": float(cfg) if cfg is not None else None,
            "dimensions": {"width": int(width), "height": int(height)},
        },
        "model": {
            "id": model,
            "provider": provider,
            "precision": precision,
        },
        "workflow_version": workflow_version,
    }
    if extra:
        for k, v in extra.items():
            if k not in payload:
                payload[k] = v
    return sanitize_provenance_data(payload)


def _binary_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Fast box/square dilation by `radius` pixels using NumPy (no SciPy required)."""
    if radius <= 0:
        return mask.copy()
    h, w = mask.shape
    radius = min(radius, max(h, w))
    out = mask.copy()
    # Horizontal pass
    h_out = np.zeros_like(out)
    for dx in range(-radius, radius + 1):
        if dx < 0:
            h_out[:, :dx] |= out[:, -dx:]
        elif dx > 0:
            h_out[:, dx:] |= out[:, :-dx]
        else:
            h_out |= out
    # Vertical pass
    v_out = np.zeros_like(h_out)
    for dy in range(-radius, radius + 1):
        if dy < 0:
            v_out[:dy, :] |= h_out[-dy:, :]
        elif dy > 0:
            v_out[dy:, :] |= h_out[:-dy, :]
        else:
            v_out |= h_out
    return v_out


def build_mask(
    size: Tuple[int, int],
    *,
    mask_box: Optional[Tuple[int, int, int, int]] = None,
    mask_png: Optional[bytes] = None,
    feather_px: int = 0,
) -> Tuple[Image.Image, np.ndarray]:
    """Build a feathered L-mode mask and its strict boolean support region.

    Every pixel where `support` is False is guaranteed to have mask value == 0.
    """
    w, h = size
    if feather_px < 0 or feather_px > 128:
        raise ValueError("feather_px must be between 0 and 128")
    if mask_box is None and mask_png is None:
        raise ValueError("Either mask_box or mask_png is required")

    base = Image.new("L", (w, h), 0)
    if mask_png is not None:
        raw_mask = Image.open(io.BytesIO(mask_png))
        if raw_mask.mode == "RGBA":
            # Use alpha channel if it has variation, else luminance
            alpha = raw_mask.getchannel("A")
            arr_a = np.asarray(alpha)
            if arr_a.min() < 255 and arr_a.max() > 0:
                base = alpha
            else:
                base = raw_mask.convert("L")
        else:
            base = raw_mask.convert("L")
        if base.size != (w, h):
            base = base.resize((w, h), Image.Resampling.NEAREST)
    elif mask_box is not None:
        x0, y0, x1, y1 = mask_box
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError(f"mask_box {mask_box} out of bounds for {(w, h)}")
        ImageDraw.Draw(base).rectangle((x0, y0, x1 - 1, y1 - 1), fill=255)

    base_arr = np.asarray(base, dtype=np.uint8)
    raw_support = base_arr > 0
    if not raw_support.any():
        raise ValueError("Mask is empty")

    support = _binary_dilate(raw_support, feather_px)
    if feather_px > 0:
        soft = base.filter(ImageFilter.GaussianBlur(radius=max(0.5, feather_px / 2.0)))
        soft_arr = np.asarray(soft, dtype=np.uint8).copy()
        soft_arr[~support] = 0
        # Preserve full opacity inside core when not near edge
        soft = Image.fromarray(soft_arr, mode="L")
    else:
        soft = base

    return soft, support


def infill_masked_region(
    original_png: bytes,
    *,
    mask_box: Optional[Tuple[int, int, int, int]] = None,
    mask_png: Optional[bytes] = None,
    feather_px: int = 0,
    blur_radius: float = 16.0,
) -> bytes:
    """Fill the masked area with smooth context colors before diffusion inpainting.

    Pixels strictly outside the mask remain identical to the original image.
    """
    orig = Image.open(io.BytesIO(original_png)).convert("RGBA")
    soft_mask, _ = build_mask(
        orig.size, mask_box=mask_box, mask_png=mask_png, feather_px=feather_px
    )
    arr = np.asarray(orig, dtype=np.uint8).copy()
    mask_arr = np.asarray(soft_mask, dtype=np.uint8) > 0
    outside = ~mask_arr
    if outside.any():
        mean_rgba = np.round(arr[outside].mean(axis=0)).astype(np.uint8)
        arr[mask_arr] = mean_rgba
    seeded = Image.fromarray(arr, mode="RGBA").filter(
        ImageFilter.GaussianBlur(radius=max(1.0, blur_radius))
    )
    out_im = Image.composite(seeded, orig, soft_mask)
    buf = io.BytesIO()
    out_im.save(buf, format="PNG")
    return buf.getvalue()


def composite_with_mask(
    original_png: bytes,
    generated_png: bytes,
    *,
    mask_box: Optional[Tuple[int, int, int, int]] = None,
    mask_png: Optional[bytes] = None,
    feather_px: int = 0,
) -> bytes:
    """Composite generated pixels strictly within mask + feather_px."""
    orig = Image.open(io.BytesIO(original_png)).convert("RGBA")
    gen = Image.open(io.BytesIO(generated_png)).convert("RGBA")
    if gen.size != orig.size:
        gen = gen.resize(orig.size, Image.Resampling.LANCZOS)

    soft_mask, support = build_mask(
        orig.size, mask_box=mask_box, mask_png=mask_png, feather_px=feather_px
    )
    comp = Image.composite(gen, orig, soft_mask)
    # Guarantee bit-exact preservation outside support
    orig_arr = np.asarray(orig, dtype=np.uint8)
    comp_arr = np.asarray(comp, dtype=np.uint8).copy()
    comp_arr[~support] = orig_arr[~support]
    final_im = Image.fromarray(comp_arr, mode="RGBA")
    buf = io.BytesIO()
    final_im.save(buf, format="PNG")
    return buf.getvalue()


def verify_outside_mask_preserved(
    original_png: bytes,
    edited_png: bytes,
    *,
    mask_box: Optional[Tuple[int, int, int, int]] = None,
    mask_png: Optional[bytes] = None,
    feather_px: int = 0,
) -> bool:
    """Return True iff every RGBA pixel strictly outside mask + feather_px is identical."""
    orig = Image.open(io.BytesIO(original_png)).convert("RGBA")
    edited = Image.open(io.BytesIO(edited_png)).convert("RGBA")
    if orig.size != edited.size:
        return False
    _, support = build_mask(
        orig.size, mask_box=mask_box, mask_png=mask_png, feather_px=feather_px
    )
    orig_arr = np.asarray(orig, dtype=np.uint8)
    edit_arr = np.asarray(edited, dtype=np.uint8)
    outside = ~support
    return bool(np.array_equal(orig_arr[outside], edit_arr[outside]))


def embed_png_metadata(png_bytes: bytes, metadata: Dict[str, Any]) -> bytes:
    """Embed privacy-sanitized UTF-8 JSON provenance into PNG iTXt chunk without altering RGBA pixels."""
    im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    safe_meta = sanitize_provenance_data(metadata)
    serialized = json.dumps(safe_meta, ensure_ascii=False, sort_keys=True)
    pnginfo = PngImagePlugin.PngInfo()
    # Use PNG iTXt chunk for lossless UTF-8 round-trip (Vietnamese diacritics, etc.)
    pnginfo.add_itxt(PROVENANCE_PNG_KEY, serialized)
    buf = io.BytesIO()
    im.save(buf, format="PNG", pnginfo=pnginfo)
    return buf.getvalue()


def read_png_metadata(png_bytes: bytes) -> Optional[Dict[str, Any]]:
    """Extract embedded AssetLoom provenance JSON from PNG tEXt (v1) or iTXt (v2) chunk."""
    im = Image.open(io.BytesIO(png_bytes))
    raw = im.info.get(PROVENANCE_PNG_KEY)
    if not raw:
        return None
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def read_png_provenance(png_bytes: bytes) -> Optional[Dict[str, Any]]:
    """Read both legacy v1 (tEXt) and versioned v2 (iTXt) PNG provenance into a normalized view."""
    parsed = read_png_metadata(png_bytes)
    if parsed is None:
        return None
    version = parsed.get("schema_version")
    if version == PROVENANCE_SCHEMA_V2:
        out = dict(parsed)
        out["replay_capable"] = True
        return out
    # Legacy v1 provenance (written before versioned replay schema)
    prov = parsed.get("provenance") if isinstance(parsed.get("provenance"), dict) else {}
    return {
        "schema_version": PROVENANCE_SCHEMA_V1_LEGACY,
        "replay_capable": False,
        "reproducibility": {
            "mode": "legacy_v1_metadata_only",
            "pixel_identical_guaranteed": False,
            "note": "Legacy v1 PNG provenance without full replay sampler/scheduler/cfg metadata.",
        },
        "effective_prompts": {
            "prompt_raw": prov.get("prompt_raw", ""),
            "prompt_sent": prov.get("prompt_sent", ""),
            "negative_prompt": "",
        },
        "generation": {
            "seed": prov.get("seed"),
            "sampler": None,
            "scheduler": None,
            "steps": None,
            "cfg": None,
            "dimensions": None,
        },
        "model": {
            "id": prov.get("model"),
            "provider": prov.get("provider"),
            "precision": None,
        },
        "workflow_version": "legacy_v1",
        "legacy_raw": parsed,
    }


def _parse_hex_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(f"Invalid hex color: {hex_color!r}")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def recolor_by_palette(
    png_bytes: bytes,
    *,
    source_hex: str,
    target_hex: str,
    tolerance: float = 65.0,
    mask_box: Optional[Tuple[int, int, int, int]] = None,
    mask_png: Optional[bytes] = None,
    feather_px: int = 0,
) -> bytes:
    """Deterministic CPU code-based recolor (SPEC_V3 Phase 3).

    Shifts pixels whose RGB Euclidean distance to `source_hex` is within
    `tolerance` toward `target_hex` while preserving relative luminance shading
    and alpha. If a mask is provided, pixels outside `mask + feather_px` remain
    100% bit-identical to the original image.
    """
    if tolerance <= 0 or tolerance > 442:
        raise ValueError("tolerance must be in (0, 442]")
    src_rgb = np.array(_parse_hex_rgb(source_hex), dtype=np.float32)
    dst_rgb = np.array(_parse_hex_rgb(target_hex), dtype=np.float32)

    orig = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    arr = np.asarray(orig, dtype=np.uint8).copy()
    rgb = arr[:, :, :3].astype(np.float32)
    alpha = arr[:, :, 3]

    dist = np.linalg.norm(rgb - src_rgb[None, None, :], axis=2)
    # Smooth weight: 1.0 at exact match, tapering to 0.0 at tolerance boundary
    weight = np.clip(1.0 - (dist / float(tolerance)), 0.0, 1.0)
    weight = np.where(alpha > 0, weight, 0.0)

    support: Optional[np.ndarray] = None
    if mask_box is not None or mask_png is not None:
        soft_mask, support = build_mask(
            orig.size, mask_box=mask_box, mask_png=mask_png, feather_px=feather_px
        )
        mask_w = np.asarray(soft_mask, dtype=np.float32) / 255.0
        weight = np.where(support, weight * mask_w, 0.0)

    # Preserve pixel luminance ratio relative to source color so shading stays natural
    src_lum = max(1.0, float(0.299 * src_rgb[0] + 0.587 * src_rgb[1] + 0.114 * src_rgb[2]))
    pix_lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    lum_ratio = np.clip(pix_lum / src_lum, 0.25, 2.0)[:, :, None]
    recolored = np.clip(dst_rgb[None, None, :] * lum_ratio, 0.0, 255.0)

    w3 = weight[:, :, None]
    out_rgb = np.round(rgb * (1.0 - w3) + recolored * w3).astype(np.uint8)
    out_arr = arr.copy()
    out_arr[:, :, :3] = out_rgb

    if support is not None:
        out_arr[~support] = arr[~support]

    buf = io.BytesIO()
    Image.fromarray(out_arr, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _flood_fill_border_4conn(candidate: np.ndarray) -> np.ndarray:
    """Exact 4-connected border flood-fill using coarse-to-fine vectorized NumPy passes.

    Produces the 100% bit-identical connected component to pixel BFS while
    running an order of magnitude faster on 1024x1024 rasters without SciPy.
    """
    h, w = candidate.shape
    visited = np.zeros((h, w), dtype=bool)
    visited[0, :] = candidate[0, :]
    visited[h - 1, :] = candidate[h - 1, :]
    visited[:, 0] = candidate[:, 0]
    visited[:, w - 1] = candidate[:, w - 1]
    if not visited.any():
        return visited

    # Coarse acceleration over all-True 8x8 tiles (strictly sound for 4-connectivity)
    blk = 8
    bh, bw = h // blk, w // blk
    if bh >= 4 and bw >= 4:
        usable_h, usable_w = bh * blk, bw * blk
        tiles = candidate[:usable_h, :usable_w].reshape(bh, blk, bw, blk)
        all_true = tiles.all(axis=(1, 3))
        seed_tiles = visited[:usable_h, :usable_w].reshape(bh, blk, bw, blk).any(axis=(1, 3)) & all_true
        if seed_tiles.any():
            c_vis = seed_tiles
            while True:
                nxt = c_vis.copy()
                nxt[1:, :] |= c_vis[:-1, :]
                nxt[:-1, :] |= c_vis[1:, :]
                nxt[:, 1:] |= c_vis[:, :-1]
                nxt[:, :-1] |= c_vis[:, 1:]
                nxt &= all_true
                if np.array_equal(nxt, c_vis):
                    break
                c_vis = nxt
            visited[:usable_h, :usable_w] |= np.repeat(np.repeat(c_vis, blk, axis=0), blk, axis=1)

    # Exact full-resolution 4-neighbor fixed-point convergence
    while True:
        nxt = visited.copy()
        nxt[1:, :] |= visited[:-1, :]
        nxt[:-1, :] |= visited[1:, :]
        nxt[:, 1:] |= visited[:, :-1]
        nxt[:, :-1] |= visited[:, 1:]
        nxt &= candidate
        if np.array_equal(nxt, visited):
            break
        visited = nxt
    return visited


def cutout_solid_background(
    png_bytes: bytes,
    *,
    tolerance: float = 42.0,
    despill_green: bool = True,
) -> bytes:
    """Deterministic CPU border flood-fill background removal + optional green despill.

    Samples median border RGB as background key, flood-fills connected pixels
    from image edges within `tolerance`, and clears their alpha to 0 while
    preserving interior pixels of the same color.
    """
    if tolerance <= 0 or tolerance > 255:
        raise ValueError("tolerance must be in (0, 255]")
    im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    arr = np.asarray(im, dtype=np.uint8).copy()
    h, w, _ = arr.shape
    if h < 2 or w < 2:
        return png_bytes

    # Sample border pixels to estimate solid/studio background color
    border_pixels = np.concatenate(
        [arr[0, :, :3], arr[h - 1, :, :3], arr[:, 0, :3], arr[:, w - 1, :3]],
        axis=0,
    ).astype(np.float32)
    bg_rgb = np.median(border_pixels, axis=0)

    rgb_f = arr[:, :, :3].astype(np.float32)
    dist = np.linalg.norm(rgb_f - bg_rgb[None, None, :], axis=2)
    candidate = dist <= float(tolerance)

    visited = _flood_fill_border_4conn(candidate)
    arr[visited, 3] = 0

    # Clean tiny disconnected 1-16px VAE corner/border decoding speckles without
    # touching any real foreground silhouette connected to the image edge.
    max_speckle_px = 16
    fg_alpha = arr[:, :, 3] > 0
    border_checked = np.zeros((h, w), dtype=bool)
    border_coords = (
        [(0, x) for x in range(w)]
        + [(h - 1, x) for x in range(w)]
        + [(y, 0) for y in range(1, h - 1)]
        + [(y, w - 1) for y in range(1, h - 1)]
    )
    for by, bx in border_coords:
        if not fg_alpha[by, bx] or border_checked[by, bx]:
            continue
        comp: list[Tuple[int, int]] = []
        sq: deque[Tuple[int, int]] = deque([(by, bx)])
        border_checked[by, bx] = True
        too_large = False
        while sq:
            cy, cx = sq.popleft()
            comp.append((cy, cx))
            if len(comp) > max_speckle_px:
                too_large = True
                break
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and fg_alpha[ny, nx] and not border_checked[ny, nx]:
                        border_checked[ny, nx] = True
                        sq.append((ny, nx))
        if not too_large:
            for cy, cx in comp:
                arr[cy, cx, 3] = 0
                fg_alpha[cy, cx] = False

    if despill_green:
        r = arr[:, :, 0].astype(np.int16)
        g = arr[:, :, 1].astype(np.int16)
        b = arr[:, :, 2].astype(np.int16)
        a = arr[:, :, 3]
        spill = (g > r + 45) & (g > b + 45) & (g > 150) & (a > 0)
        if spill.any():
            arr[spill, 1] = np.maximum(r[spill], b[spill]).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


# COCO-18 style limb colors for deterministic OpenPose conditioning maps
_OPENPOSE_LIMB_COLORS = (
    (255, 0, 0),
    (255, 85, 0),
    (255, 170, 0),
    (255, 255, 0),
    (170, 255, 0),
    (85, 255, 0),
    (0, 255, 0),
    (0, 255, 85),
    (0, 255, 170),
    (0, 255, 255),
    (0, 170, 255),
    (0, 85, 255),
    (0, 0, 255),
    (85, 0, 255),
)


def render_openpose_skeleton(
    size: Tuple[int, int],
    action: str = "idle",
    pivot: Tuple[float, float] = (0.5, 0.90),
) -> bytes:
    """Render a deterministic COCO-style OpenPose RGB stick-figure PNG for ControlNet pose conditioning.

    Grounded relative to `pivot` with safe margins on all four sides so generated
    characters remain full-body and away from canvas borders.
    """
    w, h = size
    if w < 16 or h < 16:
        raise ValueError(f"Invalid skeleton canvas size: {size}")
    act = action.lower().strip()
    ax = float(w) * float(pivot[0])
    foot_y = min(float(h) * 0.90, float(h) * float(pivot[1]))
    fig_h = float(h) * 0.64

    # Normalized joint offsets (dx_frac_of_fig_h, dy_up_frac_of_fig_h_from_foot)
    if act in {"attack", "slash"}:
        joints = {
            "nose": (0.08, 0.92),
            "neck": (0.05, 0.80),
            "r_shoulder": (-0.06, 0.78),
            "r_elbow": (0.12, 0.86),
            "r_wrist": (0.28, 0.96),
            "l_shoulder": (0.14, 0.77),
            "l_elbow": (0.24, 0.66),
            "l_wrist": (0.32, 0.60),
            "r_hip": (-0.04, 0.46),
            "r_knee": (-0.14, 0.24),
            "r_ankle": (-0.22, 0.0),
            "l_hip": (0.08, 0.46),
            "l_knee": (0.18, 0.24),
            "l_ankle": (0.22, 0.0),
        }
    elif act in {"skill", "cast"}:
        joints = {
            "nose": (0.0, 0.96),
            "neck": (0.0, 0.83),
            "r_shoulder": (-0.12, 0.81),
            "r_elbow": (-0.22, 0.92),
            "r_wrist": (-0.18, 1.04),
            "l_shoulder": (0.12, 0.81),
            "l_elbow": (0.22, 0.92),
            "l_wrist": (0.18, 1.04),
            "r_hip": (-0.07, 0.48),
            "r_knee": (-0.10, 0.25),
            "r_ankle": (-0.12, 0.0),
            "l_hip": (0.07, 0.48),
            "l_knee": (0.10, 0.25),
            "l_ankle": (0.12, 0.0),
        }
    elif act in {"hit", "hurt", "stagger"}:
        joints = {
            "nose": (-0.10, 0.88),
            "neck": (-0.07, 0.76),
            "r_shoulder": (-0.18, 0.74),
            "r_elbow": (-0.24, 0.62),
            "r_wrist": (-0.18, 0.54),
            "l_shoulder": (0.04, 0.75),
            "l_elbow": (0.14, 0.68),
            "l_wrist": (0.20, 0.74),
            "r_hip": (-0.04, 0.45),
            "r_knee": (-0.12, 0.23),
            "r_ankle": (-0.16, 0.0),
            "l_hip": (0.06, 0.45),
            "l_knee": (0.10, 0.24),
            "l_ankle": (0.14, 0.0),
        }
    elif act == "victory":
        joints = {
            "nose": (0.0, 0.96),
            "neck": (0.0, 0.84),
            "r_shoulder": (-0.11, 0.82),
            "r_elbow": (-0.16, 0.96),
            "r_wrist": (-0.14, 1.08),
            "l_shoulder": (0.11, 0.82),
            "l_elbow": (0.15, 0.68),
            "l_wrist": (0.12, 0.56),
            "r_hip": (-0.06, 0.49),
            "r_knee": (-0.08, 0.25),
            "r_ankle": (-0.09, 0.0),
            "l_hip": (0.06, 0.49),
            "l_knee": (0.08, 0.25),
            "l_ankle": (0.09, 0.0),
        }
    elif act == "death":
        joints = {
            "nose": (-0.14, 0.58),
            "neck": (-0.08, 0.48),
            "r_shoulder": (-0.16, 0.46),
            "r_elbow": (-0.22, 0.30),
            "r_wrist": (-0.24, 0.14),
            "l_shoulder": (0.0, 0.46),
            "l_elbow": (0.08, 0.32),
            "l_wrist": (0.12, 0.16),
            "r_hip": (0.02, 0.24),
            "r_knee": (-0.06, 0.08),
            "r_ankle": (-0.16, 0.0),
            "l_hip": (0.10, 0.24),
            "l_knee": (0.18, 0.10),
            "l_ankle": (0.10, 0.0),
        }
    else:  # idle / default
        joints = {
            "nose": (0.0, 0.95),
            "neck": (0.0, 0.83),
            "r_shoulder": (-0.11, 0.81),
            "r_elbow": (-0.14, 0.65),
            "r_wrist": (-0.12, 0.50),
            "l_shoulder": (0.11, 0.81),
            "l_elbow": (0.14, 0.65),
            "l_wrist": (0.12, 0.50),
            "r_hip": (-0.06, 0.48),
            "r_knee": (-0.07, 0.24),
            "r_ankle": (-0.08, 0.0),
            "l_hip": (0.06, 0.48),
            "l_knee": (0.07, 0.24),
            "l_ankle": (0.08, 0.0),
        }

    margin = max(4.0, min(w, h) * 0.06)
    coords: Dict[str, Tuple[int, int]] = {}
    for name, (dx, dy_up) in joints.items():
        px = int(round(np.clip(ax + dx * fig_h, margin, w - margin)))
        py = int(round(np.clip(foot_y - dy_up * fig_h, margin, h - margin)))
        coords[name] = (px, py)

    limbs = [
        ("neck", "nose"),
        ("neck", "r_shoulder"),
        ("r_shoulder", "r_elbow"),
        ("r_elbow", "r_wrist"),
        ("neck", "l_shoulder"),
        ("l_shoulder", "l_elbow"),
        ("l_elbow", "l_wrist"),
        ("neck", "r_hip"),
        ("r_hip", "r_knee"),
        ("r_knee", "r_ankle"),
        ("neck", "l_hip"),
        ("l_hip", "l_knee"),
        ("l_knee", "l_ankle"),
        ("r_hip", "l_hip"),
    ]

    canvas = Image.new("RGB", (w, h), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    limb_w = max(2, min(w, h) // 85)
    joint_r = max(2, limb_w)
    for idx, (a_name, b_name) in enumerate(limbs):
        color = _OPENPOSE_LIMB_COLORS[idx % len(_OPENPOSE_LIMB_COLORS)]
        draw.line([coords[a_name], coords[b_name]], fill=color, width=limb_w)
    for idx, pt in enumerate(coords.values()):
        color = _OPENPOSE_LIMB_COLORS[idx % len(_OPENPOSE_LIMB_COLORS)]
        draw.ellipse((pt[0] - joint_r, pt[1] - joint_r, pt[0] + joint_r, pt[1] + joint_r), fill=color)

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


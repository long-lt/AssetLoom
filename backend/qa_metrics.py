"""CPU-only automatic QA diagnostics for AssetLoom (SPEC_V3 Phase 3).

Runs strictly on CPU (NumPy + Pillow) so it never competes with GPU VRAM.
Measures:
- Alpha coverage & bounding box grounding relative to target pivot.
- Visible green-screen / chroma key spill pixels.
- Silhouette IoU after anchor alignment against a reference image.
- Palette / color drift (mean Euclidean RGB distance) against a reference or
  locked hex palette.
"""
from __future__ import annotations

import io
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


def _load_rgba(png_bytes: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    return np.asarray(im, dtype=np.uint8)


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(f"Invalid hex color: {hex_color!r}")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _align_mask_to_anchor(mask: np.ndarray, pivot: Tuple[float, float]) -> np.ndarray:
    """Shift foreground silhouette so its bottom-center aligns to target pivot (SPEC_V3 2.4)."""
    h, w = mask.shape
    ys, xs = np.where(mask)
    if ys.size == 0:
        return mask
    cur_cx = int(round((int(xs.min()) + int(xs.max())) / 2.0))
    cur_bottom = int(ys.max())
    target_cx = int(round(pivot[0] * (w - 1)))
    target_bottom = int(round(pivot[1] * (h - 1)))
    dx = target_cx - cur_cx
    dy = target_bottom - cur_bottom
    if dx == 0 and dy == 0:
        return mask

    shifted = np.zeros_like(mask)
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_y0 = max(0, dy)
    dst_y1 = dst_y0 + (src_y1 - src_y0)
    dst_x0 = max(0, dx)
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    if src_y1 > src_y0 and src_x1 > src_x0:
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = mask[src_y0:src_y1, src_x0:src_x1]
    return shifted


def _compute_silhouette_iou(
    a: np.ndarray,
    b: np.ndarray,
    pivot: Tuple[float, float] = (0.5, 0.9375),
) -> float:
    mask_a = a[:, :, 3] > 16
    mask_b = b[:, :, 3] > 16
    if mask_a.shape != mask_b.shape:
        im_b = Image.fromarray((mask_b.astype(np.uint8) * 255), mode="L").resize(
            (mask_a.shape[1], mask_a.shape[0]), Image.Resampling.NEAREST
        )
        mask_b = np.asarray(im_b) > 127
    aligned_a = _align_mask_to_anchor(mask_a, pivot)
    aligned_b = _align_mask_to_anchor(mask_b, pivot)
    inter = int(np.logical_and(aligned_a, aligned_b).sum())
    union = int(np.logical_or(aligned_a, aligned_b).sum())
    return round(inter / union, 4) if union > 0 else 0.0


def _compute_palette_distance(arr: np.ndarray, palette_hex: List[str]) -> Optional[float]:
    if not palette_hex:
        return None
    fg = arr[arr[:, :, 3] > 127][:, :3].astype(np.float32)
    if fg.size == 0:
        return None
    # Sample up to 4000 foreground pixels for fast deterministic CPU scoring
    step = max(1, len(fg) // 4000)
    sample = fg[::step]
    pal = np.array([_hex_to_rgb(c) for c in palette_hex], dtype=np.float32)
    # Min RGB Euclidean distance from each pixel to nearest locked palette color
    dists = np.linalg.norm(sample[:, None, :] - pal[None, :, :], axis=2)
    min_dists = dists.min(axis=1)
    return round(float(min_dists.mean()), 2)


def evaluate_asset_qa(
    png_bytes: bytes,
    *,
    reference_png: Optional[bytes] = None,
    locked_palette_hex: Optional[List[str]] = None,
    pivot: Tuple[float, float] = (0.5, 0.9375),
) -> Dict[str, Any]:
    """Run deterministic CPU QA checks on a PNG asset."""
    arr = _load_rgba(png_bytes)
    h, w, _ = arr.shape
    r = arr[:, :, 0].astype(np.int16)
    g = arr[:, :, 1].astype(np.int16)
    b = arr[:, :, 2].astype(np.int16)
    a = arr[:, :, 3].astype(np.int16)

    fg_mask = a > 16
    fg_pixels = int(fg_mask.sum())
    total_pixels = w * h
    alpha_coverage = round(fg_pixels / total_pixels, 4) if total_pixels > 0 else 0.0

    issues: List[str] = []
    if fg_pixels == 0:
        issues.append("Ảnh hoàn toàn trong suốt (không có foreground).")
        bbox = None
        foot_offset_px = None
        touches_edge = False
    else:
        ys, xs = np.where(fg_mask)
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        bbox = [x0, y0, x1 + 1, y1 + 1]
        touches_edge = x0 == 0 or y0 == 0 or x1 == w - 1 or y1 == h - 1
        target_foot_y = round(pivot[1] * h) - 1
        foot_offset_px = int(y1 - target_foot_y)
        if touches_edge:
            issues.append(f"Hình bóng chạm sát biên khung hình ({bbox} trong {w}×{h}).")

    # Green chroma-key spill check (same heuristic used in SVHK technical QA)
    green_spill = int(((g > r + 55) & (g > b + 55) & (g > 170) & (a > 127)).sum())
    if green_spill > 60:
        issues.append(f"Phát hiện {green_spill} pixel viền xanh (chroma spill) cần làm sạch.")

    silhouette_iou: Optional[float] = None
    ref_mean_rgb_diff: Optional[float] = None
    if reference_png is not None:
        ref_arr = _load_rgba(reference_png)
        silhouette_iou = _compute_silhouette_iou(arr, ref_arr, pivot=pivot)
        if ref_arr.shape == arr.shape:
            both = (arr[:, :, 3] > 127) & (ref_arr[:, :, 3] > 127)
            if both.any():
                diff = np.linalg.norm(
                    arr[both][:, :3].astype(np.float32) - ref_arr[both][:, :3].astype(np.float32),
                    axis=1,
                )
                ref_mean_rgb_diff = round(float(diff.mean()), 2)

    palette_dist = _compute_palette_distance(arr, locked_palette_hex or [])
    if palette_dist is not None and palette_dist > 85.0:
        issues.append(f"Độ lệch bảng màu cao ({palette_dist} > 85.0) so với bảng màu khóa.")

    passed = len(issues) == 0 and fg_pixels > 0
    return {
        "schema": "assetloom-qa-v1",
        "passed": passed,
        "width": w,
        "height": h,
        "foreground_pixels": fg_pixels,
        "alpha_coverage": alpha_coverage,
        "bbox": bbox,
        "touches_edge": touches_edge,
        "foot_offset_px": foot_offset_px,
        "green_spill_pixels": green_spill,
        "silhouette_iou": silhouette_iou,
        "reference_rgb_diff": ref_mean_rgb_diff,
        "palette_distance": palette_dist,
        "issues": issues,
    }


def estimate_production_plan(
    *,
    expected_roster_size: int,
    actions: List[str],
    cell_size: int,
    gpu_hour_budget: float,
    review_hour_budget: float,
    seconds_per_keyframe_gpu: float = 18.0,
    minutes_per_character_review: float = 4.0,
) -> Dict[str, Any]:
    """Dynamic Phase 3 production planner (replaces static table in SPEC_V2 3.5)."""
    frames_per_action = 4
    total_actions = max(1, len(actions))
    # Concept + master + action keyframes
    keyframes_per_char = 2 + total_actions * frames_per_action
    total_keyframes = expected_roster_size * keyframes_per_char
    est_gpu_hours = round((total_keyframes * seconds_per_keyframe_gpu) / 3600.0, 2)
    est_review_hours = round((expected_roster_size * minutes_per_character_review) / 60.0, 2)
    # Approximate uncompressed RGBA atlas bytes per character based on action frame count
    atlas_frames = max(12, total_actions * frames_per_action)
    atlas_mb_per_char = round((atlas_frames * cell_size * cell_size * 4) / (1024 * 1024), 2)
    est_storage_gb = round((expected_roster_size * atlas_mb_per_char * 0.35) / 1024.0, 2)

    warnings: List[str] = []
    if gpu_hour_budget > 0 and est_gpu_hours > gpu_hour_budget:
        warnings.append(
            f"Dự kiến {est_gpu_hours} giờ GPU vượt trần ngân sách ({gpu_hour_budget} giờ)."
        )
    if review_hour_budget > 0 and est_review_hours > review_hour_budget:
        warnings.append(
            f"Dự kiến {est_review_hours} giờ duyệt tay vượt trần ngân sách ({review_hour_budget} giờ)."
        )

    return {
        "schema": "assetloom-production-plan-v1",
        "expected_roster_size": expected_roster_size,
        "actions_count": total_actions,
        "keyframes_per_character": keyframes_per_char,
        "total_keyframes": total_keyframes,
        "estimated_gpu_hours": est_gpu_hours,
        "estimated_review_hours": est_review_hours,
        "gpu_hour_budget": gpu_hour_budget,
        "review_hour_budget": review_hour_budget,
        "atlas_uncompressed_mb_per_character": atlas_mb_per_char,
        "estimated_png_storage_gb": est_storage_gb,
        "within_budget": len(warnings) == 0,
        "warnings": warnings,
    }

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

from backend.image_ops import build_mask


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


def _compute_cpu_embedding(arr: np.ndarray) -> np.ndarray:
    """Deterministic CPU-only 112-dim visual descriptor (spatial RGB + color hist + edge energy).

    Runs strictly on CPU without competing for GPU VRAM.
    """
    fg = arr[:, :, 3] > 16
    if fg.any():
        ys, xs = np.where(fg)
        crop = arr[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    else:
        crop = arr
    im = Image.fromarray(crop, mode="RGBA").resize((32, 32), Image.Resampling.BILINEAR)
    small = np.asarray(im, dtype=np.float32)
    rgb = small[:, :, :3] / 255.0
    alpha_w = (small[:, :, 3] > 16).astype(np.float32)

    # 4x4 spatial mean RGB (48 dims)
    spatial_feats: List[float] = []
    for gy in range(4):
        for gx in range(4):
            patch = rgb[gy * 8 : (gy + 1) * 8, gx * 8 : (gx + 1) * 8]
            w = alpha_w[gy * 8 : (gy + 1) * 8, gx * 8 : (gx + 1) * 8]
            denom = float(w.sum())
            if denom > 0:
                mean_c = (patch * w[:, :, None]).sum(axis=(0, 1)) / denom
            else:
                mean_c = np.zeros(3, dtype=np.float32)
            spatial_feats.extend(mean_c.tolist())

    # 16-bin RGB histograms over foreground (48 dims)
    fg_rgb = rgb[alpha_w > 0]
    if fg_rgb.size == 0:
        fg_rgb = rgb.reshape(-1, 3)
    hist_feats: List[float] = []
    for c in range(3):
        h, _ = np.histogram(fg_rgb[:, c], bins=16, range=(0.0, 1.0))
        h = h.astype(np.float32)
        h_sum = float(h.sum())
        if h_sum > 0:
            h /= h_sum
        hist_feats.extend(h.tolist())

    # 4x4 spatial luminance gradient energy (16 dims)
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    gx_arr = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    gy_arr = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
    grad = gx_arr + gy_arr
    grad_feats: List[float] = []
    for gy in range(4):
        for gx in range(4):
            grad_feats.append(float(grad[gy * 8 : (gy + 1) * 8, gx * 8 : (gx + 1) * 8].mean()))

    vec = np.array(spatial_feats + hist_feats + grad_feats, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


def _compute_embedding_similarity(a: np.ndarray, b: np.ndarray) -> Tuple[float, str]:
    va = _compute_cpu_embedding(a)
    vb = _compute_cpu_embedding(b)
    sim = float(np.clip(np.dot(va, vb), 0.0, 1.0))
    return round(sim, 4), "cpu_spatial_color_hist_v1"


def evaluate_asset_qa(
    png_bytes: bytes,
    *,
    reference_png: Optional[bytes] = None,
    locked_palette_hex: Optional[List[str]] = None,
    pivot: Tuple[float, float] = (0.5, 0.9375),
    mask_box: Optional[Tuple[int, int, int, int]] = None,
    mask_png: Optional[bytes] = None,
    feather_px: int = 0,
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
    embedding_similarity: Optional[float] = None
    embedding_method: Optional[str] = None
    outside_mask_rgb_diff: Optional[float] = None
    outside_mask_preserved: Optional[bool] = None
    if reference_png is not None:
        ref_arr = _load_rgba(reference_png)
        silhouette_iou = _compute_silhouette_iou(arr, ref_arr, pivot=pivot)
        embedding_similarity, embedding_method = _compute_embedding_similarity(arr, ref_arr)
        if ref_arr.shape == arr.shape:
            both = (arr[:, :, 3] > 127) & (ref_arr[:, :, 3] > 127)
            if both.any():
                diff = np.linalg.norm(
                    arr[both][:, :3].astype(np.float32) - ref_arr[both][:, :3].astype(np.float32),
                    axis=1,
                )
                ref_mean_rgb_diff = round(float(diff.mean()), 2)
            if mask_box is not None or mask_png is not None:
                _, support = build_mask(
                    (w, h), mask_box=mask_box, mask_png=mask_png, feather_px=feather_px
                )
                outside = ~support
                outside_mask_preserved = bool(np.array_equal(arr[outside], ref_arr[outside]))
                if outside.any():
                    out_diff = np.linalg.norm(
                        arr[outside][:, :3].astype(np.float32) - ref_arr[outside][:, :3].astype(np.float32),
                        axis=1,
                    )
                    outside_mask_rgb_diff = round(float(out_diff.mean()), 4)
                else:
                    outside_mask_rgb_diff = 0.0
                if not outside_mask_preserved:
                    issues.append(
                        f"Phát hiện sai lệch pixel ngoài vùng mask + feather ({outside_mask_rgb_diff} RGB diff)."
                    )

    palette_dist = _compute_palette_distance(arr, locked_palette_hex or [])
    if palette_dist is not None and palette_dist > 85.0:
        issues.append(f"Độ lệch bảng màu cao ({palette_dist} > 85.0) so với bảng màu khóa.")

    advisory_notes: List[str] = []
    if silhouette_iou is not None:
        if silhouette_iou < 0.55:
            advisory_notes.append(
                f"Large silhouette change (silhouette_iou={silhouette_iou}); "
                "advisory only — inspect pose and character identity at target resolution."
            )
        elif silhouette_iou >= 0.85:
            advisory_notes.append(
                f"High silhouette overlap (silhouette_iou={silhouette_iou}); "
                "silhouette match alone does not confirm character identity."
            )
    if ref_mean_rgb_diff is not None and ref_mean_rgb_diff > 45.0:
        advisory_notes.append(
            f"Notable foreground color shift (reference_rgb_diff={ref_mean_rgb_diff}); "
            "verify outfit/accessory identity manually."
        )
    if embedding_similarity is not None and embedding_similarity < 0.85:
        advisory_notes.append(
            f"Lower CPU appearance similarity (embedding_similarity={embedding_similarity}); "
            "requires human visual identity check."
        )

    technical_passed = len(issues) == 0 and fg_pixels > 0
    return {
        "schema": "assetloom-qa-v1",
        "passed": technical_passed,
        "technical_passed": technical_passed,
        "technical_issues": list(issues),
        "identity_approved": False,
        "requires_human_identity_review": True,
        "identity_signoff": {
            "status": "pending_human_review",
            "approved": False,
            "approved_by": None,
            "required_reviewer": "human",
            "reason": (
                "CPU technical QA never grants character identity approval; "
                "final visual signoff at target resolution requires human review."
            ),
        },
        "identity_diagnostics": {
            "advisory_only": True,
            "silhouette_is_hard_pass": False,
            "silhouette_iou": silhouette_iou,
            "embedding_similarity": embedding_similarity,
            "embedding_method": embedding_method,
            "reference_rgb_diff": ref_mean_rgb_diff,
            "palette_distance": palette_dist,
            "advisory_notes": advisory_notes,
        },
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
        "embedding_similarity": embedding_similarity,
        "embedding_method": embedding_method,
        "outside_mask_rgb_diff": outside_mask_rgb_diff,
        "outside_mask_preserved": outside_mask_preserved,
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

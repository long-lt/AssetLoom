"""Phase 0 D4 Real-Measurement Pilot Benchmark Harness (SPEC_V3 §4).

Runs the 3 mandatory D4 styles (cel_shading, painterly, chibi) against a live
AssetLoom GPU Worker HTTP server through the full G0 chain:
  1. /generate/concept -> Character Master (full + 256px preview + CPU cutout QA)
  2. /generate/inpaint -> Masked edit (verifies 100% pixel preservation outside mask + feather)
  3. /generate/pose    -> Action pose bound to master (256px preview + IoU & embedding QA)

Strict G0 Gate Contract (SPEC_V3 §4):
  - Render success alone NEVER passes G0.
  - Auto-QA NEVER passes edge failures (`touches_edge`), outside-mask drift,
    or static/frozen poses (`silhouette_iou > max_pose_iou`) or identity collapse.
  - Human visual review at 256px target size MUST be explicitly recorded as
    `approved` for all 3 styles before `g0_gate_verdict == "PASS"` (exit 0).
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.image_ops import cutout_solid_background, verify_outside_mask_preserved  # noqa: E402
from backend.prompt_policy import enforce_english_model_prompts  # noqa: E402
from backend.qa_metrics import evaluate_asset_qa  # noqa: E402


VALID_HUMAN_VERDICTS = {"pending", "approved", "rejected"}

D4_NEGATIVE_PROMPT = (
    "backdrop, circle behind character, aura, halo, ground shadow, cast shadow, drop shadow, "
    "pedestal, platform, floor, card frame, border, UI frame, decorative frame, arch, scenery, "
    "complex background, cropped legs, cut off feet, close up, waist up, portrait, zoomed in, "
    "multiple characters, text, watermark, signature, blurry, lowres, deformed"
)

D4_BENCHMARK_CASES: List[Dict[str, str]] = [
    {
        "style": "cel_shading",
        "label": "Cartoon Cel-Shading (viền dày)",
        "prompt": (
            "wide shot, small isolated full-body 2D mobile game character sprite centered inside a vast empty pure white background, "
            "large blank white margin on all four sides, head to toe with boots fully visible, no backdrop, no ground shadow, "
            "knight hero in silver and red armor holding sword, bold black ink outline, flat cel-shaded colors"
        ),
        "inpaint_prompt": "glowing golden emblem on chest armor, bold black ink outline, flat cel-shaded colors",
        "pose_action": "attack",
    },
    {
        "style": "painterly",
        "label": "Vẽ tay Painterly (viền mảnh, bóng mềm)",
        "prompt": (
            "wide shot, small isolated full-body 2D mobile game character sprite centered inside a vast empty pure white background, "
            "large blank white margin on all four sides, head to toe with boots fully visible, no backdrop, no ground shadow, "
            "Vietnamese historical general in teal and bronze armor holding sword, hand-painted painterly illustration, fine linework, soft lighting"
        ),
        "inpaint_prompt": "ornate golden dragon crest on chest armor, hand-painted painterly style",
        "pose_action": "attack",
    },
    {
        "style": "chibi",
        "label": "Chibi (tỉ lệ 2-3 đầu)",
        "prompt": (
            "wide shot, small isolated full-body 2D mobile game character sprite centered inside a vast empty pure white background, "
            "large blank white margin on all four sides, head to toe with small boots fully visible, no backdrop, no ground shadow, "
            "2-head chibi archer heroine holding compact bow, oversized head, cute expressive eyes, clean readable silhouette"
        ),
        "inpaint_prompt": "bright emerald gem brooch on chest tunic, chibi 2D game art style",
        "pose_action": "attack",
    },
]


def _http_json(url: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 600.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _save_thumbnail(png_bytes: bytes, path: Path, target_cell_px: int) -> str:
    im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    im.thumbnail((target_cell_px, target_cell_px), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    thumb_bytes = buf.getvalue()
    path.write_bytes(thumb_bytes)
    return hashlib.sha256(thumb_bytes).hexdigest()


def _parse_human_review(
    style: str,
    review_verdicts: Optional[Dict[str, Any]],
    expected_binding: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    raw = (review_verdicts or {}).get(style)
    if isinstance(raw, str):
        verdict = raw.strip().lower()
        reviewer = None
        notes = ""
        provided: Dict[str, Any] = {}
    elif isinstance(raw, dict):
        verdict = str(raw.get("verdict", "pending")).strip().lower()
        reviewer = raw.get("reviewer")
        notes = str(raw.get("notes", ""))
        provided = raw
    else:
        verdict = "pending"
        reviewer = None
        notes = "Chờ duyệt bằng mắt ở kích thước đích 256px theo SPEC_V3 §4."
        provided = {}
    if verdict not in VALID_HUMAN_VERDICTS:
        raise ValueError(f"Invalid human review verdict for {style}: {verdict!r}")

    if verdict == "pending":
        return {
            "verdict": "pending",
            "reviewer": reviewer,
            "notes": notes,
            "bound": False,
            "stale": False,
            "binding": expected_binding,
        }

    # Fail-closed binding: non-pending verdict MUST match exact preview digests & target_cell_px
    mismatches: List[str] = []
    if not expected_binding:
        mismatches.append("missing rendered preview binding")
    else:
        raw_size = provided.get("target_cell_px")
        if not isinstance(raw_size, int) or isinstance(raw_size, bool) or raw_size != expected_binding["target_cell_px"]:
            mismatches.append(
                f"target_cell_px mismatch (review={raw_size!r}, actual={expected_binding['target_cell_px']!r})"
            )
        for key in ("master_preview_sha256", "inpaint_preview_sha256", "pose_preview_sha256"):
            got = provided.get(key)
            got_norm = got.strip().lower() if isinstance(got, str) else None
            exp = expected_binding[key]
            if got_norm != exp:
                mismatches.append(f"{key} mismatch")

    if mismatches:
        reason = "; ".join(mismatches)
        return {
            "verdict": "pending",
            "original_verdict": verdict,
            "reviewer": reviewer,
            "notes": f"Duyệt mắt cũ/không khớp preview ({reason}); đặt lại về pending.",
            "bound": False,
            "stale": True,
            "binding": expected_binding,
        }

    return {
        "verdict": verdict,
        "reviewer": reviewer,
        "notes": notes,
        "bound": True,
        "stale": False,
        "binding": expected_binding,
    }


def evaluate_g0_case_verdict(
    *,
    qa_master: Dict[str, Any],
    qa_pose: Dict[str, Any],
    outside_mask_preserved: bool,
    outside_mask_rgb_diff: Optional[float],
    min_pose_iou: float = 0.25,
    max_pose_iou: float = 0.90,
    min_pose_embedding: float = 0.70,
) -> Dict[str, Any]:
    """Compute strict Auto-QA verdict for one D4 style. Never passes edge or pose failures."""
    failures: List[str] = []

    if not outside_mask_preserved or (outside_mask_rgb_diff is not None and outside_mask_rgb_diff > 0.0):
        failures.append(
            f"Inpaint làm thay đổi pixel ngoài vùng mask + feather (rgb_diff={outside_mask_rgb_diff})."
        )

    if qa_master.get("touches_edge"):
        failures.append(f"Master chạm biên khung hình (bbox={qa_master.get('bbox')}).")
    if not qa_master.get("passed"):
        for iss in qa_master.get("issues") or ["Master không đạt CPU Auto-QA."]:
            if iss not in failures:
                failures.append(f"Master QA: {iss}")

    if qa_pose.get("touches_edge"):
        failures.append(f"Pose chạm biên khung hình (bbox={qa_pose.get('bbox')}).")
    if not qa_pose.get("passed"):
        for iss in qa_pose.get("issues") or ["Pose không đạt CPU Auto-QA."]:
            if iss not in failures:
                failures.append(f"Pose QA: {iss}")

    iou = qa_pose.get("silhouette_iou")
    if iou is None:
        failures.append("Thiếu chỉ số silhouette_iou cho Pose.")
    elif iou > max_pose_iou:
        failures.append(
            f"Pose thất bại: gần như đứng yên so với Master (silhouette_iou={iou} > {max_pose_iou}); "
            "cần ControlNet/OpenPose để tạo tư thế hành động thật."
        )
    elif iou < min_pose_iou:
        failures.append(
            f"Pose thất bại: hình bóng sai lệch quá lớn so với Master (silhouette_iou={iou} < {min_pose_iou})."
        )

    emb = qa_pose.get("embedding_similarity")
    if emb is None:
        failures.append("Thiếu chỉ số embedding_similarity cho Pose.")
    elif emb < min_pose_embedding:
        failures.append(
            f"Pose thất bại: suy giảm nhận diện nhân vật (embedding_similarity={emb} < {min_pose_embedding})."
        )

    return {
        "verdict": "pass" if not failures else "fail",
        "passed": len(failures) == 0,
        "failure_reasons": failures,
    }


def run_d4_benchmark(
    *,
    worker_url: str,
    out_dir: Path,
    target_cell_px: int = 256,
    seed: int = 101,
    model_id: Optional[str] = None,
    width: Optional[int] = 1024,
    height: Optional[int] = 1024,
    pose_strength: float = 0.72,
    min_pose_iou: float = 0.25,
    max_pose_iou: float = 0.90,
    min_pose_embedding: float = 0.70,
    review_verdicts: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_url = worker_url.rstrip("/")

    health = _http_json(f"{base_url}/health", timeout=10.0)
    results: List[Dict[str, Any]] = []
    render_succeeded = True
    all_auto_qa_passed = True
    blockers: List[str] = []

    for case in D4_BENCHMARK_CASES:
        # Enforce English-only boundary on all batch prompts & negative prompts before dispatch
        enforce_english_model_prompts(
            prompt=case["prompt"],
            negative_prompt=D4_NEGATIVE_PROMPT,
            context=f"batch_concept:{case['style']}",
        )
        enforce_english_model_prompts(
            prompt=f"{case['inpaint_prompt']}, {case['prompt']}",
            negative_prompt=D4_NEGATIVE_PROMPT,
            context=f"batch_inpaint:{case['style']}",
        )
        style = case["style"]
        expected_binding: Optional[Dict[str, Any]] = None
        entry: Dict[str, Any] = {
            "style": style,
            "label": case["label"],
            "prompt": case["prompt"],
            "seed": seed,
            "status": "pending",
            "auto_qa_verdict": "fail",
            "qa_failure_reasons": [],
            "review_binding": None,
            "human_review": _parse_human_review(style, None, None),
        }
        try:
            # 1. Concept Master
            c_payload: Dict[str, Any] = {
                "prompt": case["prompt"],
                "negative_prompt": D4_NEGATIVE_PROMPT,
                "style": style,
                "seed": seed,
            }
            if width is not None:
                c_payload["width"] = int(width)
            if height is not None:
                c_payload["height"] = int(height)
            if model_id:
                c_payload["model_id"] = model_id
            res = _http_json(f"{base_url}/generate/concept", c_payload)
            png_bytes = base64.b64decode(res["image_b64"])
            full_path = out_dir / f"d4_{style}_full.png"
            thumb_path = out_dir / f"d4_{style}_{target_cell_px}px.png"
            full_path.write_bytes(png_bytes)
            master_thumb_sha = _save_thumbnail(png_bytes, thumb_path, target_cell_px)

            master_im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
            w, h = master_im.size
            if style == "chibi":
                mask_box = (int(w * 0.36), int(h * 0.50), int(w * 0.64), int(h * 0.72))
            else:
                mask_box = (int(w * 0.36), int(h * 0.28), int(w * 0.64), int(h * 0.52))

            # 2. Masked Inpaint Edit (strict outside-mask preservation check)
            inp_payload: Dict[str, Any] = {
                "image_b64": res["image_b64"],
                "mask_box": list(mask_box),
                "feather_px": 4,
                "prompt": f"{case['inpaint_prompt']}, {case['prompt']}",
                "negative_prompt": D4_NEGATIVE_PROMPT,
                "style": style,
                "seed": seed + 1,
            }
            if model_id:
                inp_payload["model_id"] = model_id
            inp_res = _http_json(f"{base_url}/generate/inpaint", inp_payload)
            inp_bytes = base64.b64decode(inp_res["image_b64"])
            inp_thumb = out_dir / f"d4_{style}_inpaint_{target_cell_px}px.png"
            (out_dir / f"d4_{style}_inpaint.png").write_bytes(inp_bytes)
            inpaint_thumb_sha = _save_thumbnail(inp_bytes, inp_thumb, target_cell_px)
            outside_ok = verify_outside_mask_preserved(
                png_bytes, inp_bytes, mask_box=mask_box, feather_px=4
            )
            qa_edit = evaluate_asset_qa(
                inp_bytes, reference_png=png_bytes, mask_box=mask_box, feather_px=4
            )

            # 3. Pose Generation bound to Master
            pose_payload: Dict[str, Any] = {
                "master_image_b64": res["image_b64"],
                "action": case["pose_action"],
                "prompt": case["prompt"],
                "negative_prompt": D4_NEGATIVE_PROMPT,
                "style": style,
                "seed": seed + 2,
                "strength": float(pose_strength),
            }
            if model_id:
                pose_payload["model_id"] = model_id
            pose_res = _http_json(f"{base_url}/generate/pose", pose_payload)
            pose_bytes = base64.b64decode(pose_res["image_b64"])
            pose_thumb = out_dir / f"d4_{style}_pose_{target_cell_px}px.png"
            (out_dir / f"d4_{style}_pose.png").write_bytes(pose_bytes)
            pose_thumb_sha = _save_thumbnail(pose_bytes, pose_thumb, target_cell_px)

            expected_binding = {
                "target_cell_px": int(target_cell_px),
                "master_preview_sha256": master_thumb_sha,
                "inpaint_preview_sha256": inpaint_thumb_sha,
                "pose_preview_sha256": pose_thumb_sha,
            }

            # 4. CPU Cutout + Strict Auto-QA Verdict
            master_cut = cutout_solid_background(png_bytes, tolerance=42.0, despill_green=True)
            pose_cut = cutout_solid_background(pose_bytes, tolerance=42.0, despill_green=True)
            qa_master = evaluate_asset_qa(master_cut)
            qa_pose = evaluate_asset_qa(pose_cut, reference_png=master_cut)
            qa_gate = evaluate_g0_case_verdict(
                qa_master=qa_master,
                qa_pose=qa_pose,
                outside_mask_preserved=outside_ok,
                outside_mask_rgb_diff=qa_edit.get("outside_mask_rgb_diff"),
                min_pose_iou=min_pose_iou,
                max_pose_iou=max_pose_iou,
                min_pose_embedding=min_pose_embedding,
            )
            if not qa_gate["passed"]:
                all_auto_qa_passed = False
                for reason in qa_gate["failure_reasons"]:
                    blockers.append(f"[{style}] {reason}")

            entry.update(
                {
                    "status": "succeeded",
                    "provider": res.get("provider"),
                    "model": res.get("model"),
                    "precision": res.get("precision"),
                    "device": res.get("device"),
                    "width": res.get("width"),
                    "height": res.get("height"),
                    "steps": res.get("steps"),
                    "load_s": res.get("load_s"),
                    "generation_s": res.get("generation_s"),
                    "peak_vram_mib": res.get("peak_vram_mib"),
                    "sha256": res.get("sha256"),
                    "inpaint_s": inp_res.get("generation_s"),
                    "outside_mask_preserved": outside_ok,
                    "outside_mask_rgb_diff": qa_edit.get("outside_mask_rgb_diff"),
                    "pose_s": pose_res.get("generation_s"),
                    "qa_master_passed": qa_master.get("passed"),
                    "qa_master_touches_edge": qa_master.get("touches_edge"),
                    "qa_master_alpha": qa_master.get("alpha_coverage"),
                    "qa_master_issues": qa_master.get("issues"),
                    "qa_pose_passed": qa_pose.get("passed"),
                    "qa_pose_touches_edge": qa_pose.get("touches_edge"),
                    "qa_pose_silhouette_iou": qa_pose.get("silhouette_iou"),
                    "qa_pose_embedding_sim": qa_pose.get("embedding_similarity"),
                    "qa_pose_issues": qa_pose.get("issues"),
                    "auto_qa_verdict": qa_gate["verdict"],
                    "qa_failure_reasons": qa_gate["failure_reasons"],
                    "full_image": full_path.name,
                    "preview_256px": thumb_path.name,
                    "inpaint_preview_256px": inp_thumb.name,
                    "pose_preview_256px": pose_thumb.name,
                    "review_binding": expected_binding,
                }
            )
        except HTTPError as exc:
            render_succeeded = False
            all_auto_qa_passed = False
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                err_msg = json.loads(raw).get("error", raw)
            except json.JSONDecodeError:
                err_msg = raw
            entry["status"] = "blocked_runtime" if exc.code == 503 else "failed"
            entry["http_status"] = exc.code
            entry["error"] = err_msg
            entry["qa_failure_reasons"] = [err_msg]
            blockers.append(f"[{style}] Runtime HTTP {exc.code}: {err_msg}")
        except URLError as exc:
            render_succeeded = False
            all_auto_qa_passed = False
            entry["status"] = "unreachable"
            entry["error"] = str(exc.reason)
            entry["qa_failure_reasons"] = [str(exc.reason)]
            blockers.append(f"[{style}] Worker unreachable: {exc.reason}")

        human = _parse_human_review(style, review_verdicts, expected_binding)
        entry["human_review"] = human
        if human["verdict"] == "rejected":
            blockers.append(f"[{style}] Duyệt bằng mắt TỪ CHỐI: {human['notes'] or 'rejected'}")
        elif human["verdict"] == "pending":
            if human.get("stale"):
                blockers.append(f"[{style}] {human['notes']}")
            else:
                blockers.append(f"[{style}] Chưa có xác nhận duyệt bằng mắt ở {target_cell_px}px (pending).")
        results.append(entry)

    human_verdicts = [r["human_review"]["verdict"] for r in results]
    if any(v == "rejected" for v in human_verdicts):
        human_review_status = "rejected"
    elif all(v == "approved" for v in human_verdicts):
        human_review_status = "approved"
    else:
        human_review_status = "pending"

    auto_qa_passed = render_succeeded and all_auto_qa_passed
    if not render_succeeded or not auto_qa_passed or human_review_status == "rejected":
        g0_gate_verdict = "FAIL"
    elif human_review_status == "approved":
        g0_gate_verdict = "PASS"
    else:
        g0_gate_verdict = "PENDING_HUMAN_REVIEW"

    report = {
        "schema": "assetloom-g0-d4-benchmark-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "worker_url": base_url,
        "target_cell_px": target_cell_px,
        "hardware": health.get("hardware"),
        "runtime": health.get("runtime"),
        "all_styles_succeeded": render_succeeded,
        "render_succeeded": render_succeeded,
        "auto_qa_passed": auto_qa_passed,
        "human_review_status": human_review_status,
        "g0_gate_verdict": g0_gate_verdict,
        "g0_gate_passed": g0_gate_verdict == "PASS",
        "blockers": blockers,
        "cases": results,
    }
    json_path = out_dir / "g0_d4_report.json"
    md_path = out_dir / "g0_d4_report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Biên bản Benchmark Phase 0 — 3 Phong cách D4 (G0)",
        "",
        f"- Thời gian: `{report['generated_at']}`",
        f"- Worker: `{base_url}`",
        f"- Kết quả sinh ảnh (`render_succeeded`): **{'OK' if render_succeeded else 'FAIL'}**",
        f"- Kết quả Auto-QA (`auto_qa_passed`): **{'PASS' if auto_qa_passed else 'FAIL'}**",
        f"- Duyệt bằng mắt 256px (`human_review_status`): **{human_review_status.upper()}**",
        f"- **PHÁN QUYẾT CỔNG G0 (`g0_gate_verdict`): `{g0_gate_verdict}`**",
        "",
        "| Phong cách | Render | Auto-QA | Duyệt mắt 256px | Concept (s) | Inpaint / Ngoài mask | Pose / IoU / Emb | Lý do rớt / Ghi chú |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in results:
        if r["status"] == "succeeded":
            inp_col = f"{r.get('inpaint_s', 'N/A')}s / {'OK' if r.get('outside_mask_preserved') else 'FAIL'}"
            pose_col = (
                f"{r.get('pose_s', 'N/A')}s / {r.get('qa_pose_silhouette_iou', 'N/A')} / "
                f"{r.get('qa_pose_embedding_sim', 'N/A')}"
            )
            notes = "; ".join(r.get("qa_failure_reasons") or []) or r["human_review"].get("notes", "")
        else:
            inp_col = "N/A"
            pose_col = "N/A"
            notes = r.get("error", "")
        lines.append(
            f"| {r['style']} | {r['status']} | {r['auto_qa_verdict'].upper()} | "
            f"{r['human_review']['verdict'].upper()} | {r.get('generation_s', 'N/A')} | "
            f"{inp_col} | {pose_col} | {notes} |"
        )
    if blockers:
        lines.extend(["", "## Danh sách Blockers cần sửa trước khi qua G0", ""])
        for b in blockers:
            lines.append(f"- {b}")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def verify_existing_d4_benchmark(
    *,
    out_dir: Path,
    target_cell_px: int = 256,
    min_pose_iou: float = 0.25,
    max_pose_iou: float = 0.90,
    min_pose_embedding: float = 0.70,
    review_verdicts: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Re-verify rendered D4 PNG artifacts on disk and apply fail-closed human review bindings."""
    out_dir = Path(out_dir)
    report_path = out_dir / "g0_d4_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Existing G0 report not found: {report_path}")
    prior = json.loads(report_path.read_text(encoding="utf-8"))
    prior_by_style = {str(c.get("style")): c for c in prior.get("cases", []) if isinstance(c, dict)}

    results: List[Dict[str, Any]] = []
    render_succeeded = True
    all_auto_qa_passed = True
    blockers: List[str] = []

    for case in D4_BENCHMARK_CASES:
        # Enforce English-only boundary on all batch prompts & negative prompts before dispatch
        enforce_english_model_prompts(
            prompt=case["prompt"],
            negative_prompt=D4_NEGATIVE_PROMPT,
            context=f"batch_concept:{case['style']}",
        )
        enforce_english_model_prompts(
            prompt=f"{case['inpaint_prompt']}, {case['prompt']}",
            negative_prompt=D4_NEGATIVE_PROMPT,
            context=f"batch_inpaint:{case['style']}",
        )
        style = case["style"]
        prev_entry = dict(prior_by_style.get(style) or {})
        full_path = out_dir / f"d4_{style}_full.png"
        inp_path = out_dir / f"d4_{style}_inpaint.png"
        pose_path = out_dir / f"d4_{style}_pose.png"
        thumb_path = out_dir / f"d4_{style}_{target_cell_px}px.png"
        inp_thumb = out_dir / f"d4_{style}_inpaint_{target_cell_px}px.png"
        pose_thumb = out_dir / f"d4_{style}_pose_{target_cell_px}px.png"

        required_files = [full_path, inp_path, pose_path, thumb_path, inp_thumb, pose_thumb]
        missing_files = [p.name for p in required_files if not p.is_file()]
        if missing_files:
            render_succeeded = False
            all_auto_qa_passed = False
            msg = f"Missing rendered artifact(s): {', '.join(missing_files)}"
            blockers.append(f"[{style}] {msg}")
            results.append(
                {
                    "style": style,
                    "label": case["label"],
                    "status": "failed",
                    "error": msg,
                    "auto_qa_verdict": "fail",
                    "qa_failure_reasons": [msg],
                    "review_binding": None,
                    "human_review": _parse_human_review(style, review_verdicts, None),
                }
            )
            continue

        png_bytes = full_path.read_bytes()
        inp_bytes = inp_path.read_bytes()
        pose_bytes = pose_path.read_bytes()

        expected_binding = {
            "target_cell_px": int(target_cell_px),
            "master_preview_sha256": hashlib.sha256(thumb_path.read_bytes()).hexdigest(),
            "inpaint_preview_sha256": hashlib.sha256(inp_thumb.read_bytes()).hexdigest(),
            "pose_preview_sha256": hashlib.sha256(pose_thumb.read_bytes()).hexdigest(),
        }

        master_im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
        w, h = master_im.size
        if style == "chibi":
            mask_box = (int(w * 0.36), int(h * 0.50), int(w * 0.64), int(h * 0.72))
        else:
            mask_box = (int(w * 0.36), int(h * 0.28), int(w * 0.64), int(h * 0.52))

        outside_ok = verify_outside_mask_preserved(png_bytes, inp_bytes, mask_box=mask_box, feather_px=4)
        qa_edit = evaluate_asset_qa(inp_bytes, reference_png=png_bytes, mask_box=mask_box, feather_px=4)
        master_cut = cutout_solid_background(png_bytes, tolerance=42.0, despill_green=True)
        pose_cut = cutout_solid_background(pose_bytes, tolerance=42.0, despill_green=True)
        qa_master = evaluate_asset_qa(master_cut)
        qa_pose = evaluate_asset_qa(pose_cut, reference_png=master_cut)
        qa_gate = evaluate_g0_case_verdict(
            qa_master=qa_master,
            qa_pose=qa_pose,
            outside_mask_preserved=outside_ok,
            outside_mask_rgb_diff=qa_edit.get("outside_mask_rgb_diff"),
            min_pose_iou=min_pose_iou,
            max_pose_iou=max_pose_iou,
            min_pose_embedding=min_pose_embedding,
        )
        if not qa_gate["passed"]:
            all_auto_qa_passed = False
            for reason in qa_gate["failure_reasons"]:
                blockers.append(f"[{style}] {reason}")

        human = _parse_human_review(style, review_verdicts, expected_binding)
        if human["verdict"] == "rejected":
            blockers.append(f"[{style}] Duyệt bằng mắt TỪ CHỐI: {human['notes'] or 'rejected'}")
        elif human["verdict"] == "pending":
            if human.get("stale"):
                blockers.append(f"[{style}] {human['notes']}")
            else:
                blockers.append(f"[{style}] Chưa có xác nhận duyệt bằng mắt ở {target_cell_px}px (pending).")

        prev_entry.update(
            {
                "style": style,
                "label": case["label"],
                "status": "succeeded",
                "sha256": hashlib.sha256(png_bytes).hexdigest(),
                "outside_mask_preserved": outside_ok,
                "outside_mask_rgb_diff": qa_edit.get("outside_mask_rgb_diff"),
                "qa_master_passed": qa_master.get("passed"),
                "qa_master_touches_edge": qa_master.get("touches_edge"),
                "qa_master_alpha": qa_master.get("alpha_coverage"),
                "qa_master_issues": qa_master.get("issues"),
                "qa_pose_passed": qa_pose.get("passed"),
                "qa_pose_touches_edge": qa_pose.get("touches_edge"),
                "qa_pose_silhouette_iou": qa_pose.get("silhouette_iou"),
                "qa_pose_embedding_sim": qa_pose.get("embedding_similarity"),
                "qa_pose_issues": qa_pose.get("issues"),
                "auto_qa_verdict": qa_gate["verdict"],
                "qa_failure_reasons": qa_gate["failure_reasons"],
                "full_image": full_path.name,
                "preview_256px": thumb_path.name,
                "inpaint_preview_256px": inp_thumb.name,
                "pose_preview_256px": pose_thumb.name,
                "review_binding": expected_binding,
                "human_review": human,
            }
        )
        results.append(prev_entry)

    human_verdicts = [r["human_review"]["verdict"] for r in results]
    if any(v == "rejected" for v in human_verdicts):
        human_review_status = "rejected"
    elif all(v == "approved" for v in human_verdicts):
        human_review_status = "approved"
    else:
        human_review_status = "pending"

    auto_qa_passed = render_succeeded and all_auto_qa_passed
    if not render_succeeded or not auto_qa_passed or human_review_status == "rejected":
        g0_gate_verdict = "FAIL"
    elif human_review_status == "approved":
        g0_gate_verdict = "PASS"
    else:
        g0_gate_verdict = "PENDING_HUMAN_REVIEW"

    report = {
        "schema": "assetloom-g0-d4-benchmark-v1",
        "generated_at": prior.get("generated_at") or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reviewed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "worker_url": prior.get("worker_url", "verified_existing_artifacts"),
        "target_cell_px": target_cell_px,
        "hardware": prior.get("hardware"),
        "runtime": prior.get("runtime"),
        "all_styles_succeeded": render_succeeded,
        "render_succeeded": render_succeeded,
        "auto_qa_passed": auto_qa_passed,
        "human_review_status": human_review_status,
        "g0_gate_verdict": g0_gate_verdict,
        "g0_gate_passed": g0_gate_verdict == "PASS",
        "blockers": blockers,
        "cases": results,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md_path = out_dir / "g0_d4_report.md"
    lines = [
        "# Biên bản Benchmark Phase 0 — 3 Phong cách D4 (G0)",
        "",
        f"- Thời gian render: `{report['generated_at']}`",
        f"- Thời gian đối soát/duyệt: `{report['reviewed_at']}`",
        f"- Worker: `{report['worker_url']}`",
        f"- Kết quả sinh ảnh (`render_succeeded`): **{'OK' if render_succeeded else 'FAIL'}**",
        f"- Kết quả Auto-QA (`auto_qa_passed`): **{'PASS' if auto_qa_passed else 'FAIL'}**",
        f"- Duyệt bằng mắt {target_cell_px}px (`human_review_status`): **{human_review_status.upper()}**",
        f"- **PHÁN QUYẾT CỔNG G0 (`g0_gate_verdict`): `{g0_gate_verdict}`**",
        "",
        f"| Phong cách | Render | Auto-QA | Duyệt mắt {target_cell_px}px | Concept (s) | Inpaint / Ngoài mask | Pose / IoU / Emb | Lý do rớt / Ghi chú |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in results:
        if r["status"] == "succeeded":
            inp_col = f"{r.get('inpaint_s', 'N/A')}s / {'OK' if r.get('outside_mask_preserved') else 'FAIL'}"
            pose_col = (
                f"{r.get('pose_s', 'N/A')}s / {r.get('qa_pose_silhouette_iou', 'N/A')} / "
                f"{r.get('qa_pose_embedding_sim', 'N/A')}"
            )
            notes = "; ".join(r.get("qa_failure_reasons") or []) or r["human_review"].get("notes", "")
        else:
            inp_col = "N/A"
            pose_col = "N/A"
            notes = r.get("error", "")
        lines.append(
            f"| {r['style']} | {r['status']} | {r['auto_qa_verdict'].upper()} | "
            f"{r['human_review']['verdict'].upper()} | {r.get('generation_s', 'N/A')} | "
            f"{inp_col} | {pose_col} | {notes} |"
        )
    if blockers:
        lines.extend(["", "## Danh sách Blockers cần sửa trước khi qua G0", ""])
        for b in blockers:
            lines.append(f"- {b}")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 0 D4 real benchmark against GPU Worker.")
    parser.add_argument("--worker-url", default="http://127.0.0.1:18770")
    parser.add_argument("--out-dir", type=Path, default=Path(".local-reference/g0-d4-benchmark"))
    parser.add_argument("--cell-px", type=int, default=256)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--pose-strength", type=float, default=0.72)
    parser.add_argument("--max-pose-iou", type=float, default=0.90)
    parser.add_argument("--min-pose-iou", type=float, default=0.25)
    parser.add_argument("--min-pose-embedding", type=float, default=0.70)
    parser.add_argument(
        "--review-file",
        type=Path,
        default=None,
        help="Optional JSON file with explicit human visual review verdicts at 256px per D4 style.",
    )
    parser.add_argument(
        "--verify-existing",
        action="store_true",
        help="Verify rendered PNG artifacts and apply human review bindings in --out-dir without re-rendering.",
    )
    args = parser.parse_args(argv)
    review_verdicts: Optional[Dict[str, Any]] = None
    if args.review_file is not None:
        review_verdicts = json.loads(args.review_file.read_text(encoding="utf-8"))
    if args.verify_existing:
        report = verify_existing_d4_benchmark(
            out_dir=args.out_dir,
            target_cell_px=args.cell_px,
            min_pose_iou=args.min_pose_iou,
            max_pose_iou=args.max_pose_iou,
            min_pose_embedding=args.min_pose_embedding,
            review_verdicts=review_verdicts,
        )
    else:
        report = run_d4_benchmark(
            worker_url=args.worker_url,
            out_dir=args.out_dir,
            target_cell_px=args.cell_px,
            seed=args.seed,
            model_id=args.model_id,
            width=args.width,
            height=args.height,
            pose_strength=args.pose_strength,
            min_pose_iou=args.min_pose_iou,
            max_pose_iou=args.max_pose_iou,
            min_pose_embedding=args.min_pose_embedding,
            review_verdicts=review_verdicts,
        )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["g0_gate_verdict"] == "PASS":
        return 0
    if report["g0_gate_verdict"] == "PENDING_HUMAN_REVIEW":
        return 3
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

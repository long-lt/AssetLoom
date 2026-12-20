"""Phase 0 D4 Real-Measurement Pilot Benchmark Harness (SPEC_V3 §4).

Runs the 3 mandatory D4 styles (cel_shading, painterly, chibi) against a live
AssetLoom GPU Worker HTTP server through the full G0 chain:
  1. /generate/concept -> Character Master (full + 256px preview + CPU cutout QA)
  2. /generate/inpaint -> Masked edit (verifies 100% pixel preservation outside mask + feather)
  3. /generate/pose    -> Action pose bound to master (256px preview + IoU & embedding QA)

Strictly Zero Mock Data: if the GPU worker lacks a ready runtime (HTTP 503) or
is unreachable, records the exact real failure and never fabricates metrics.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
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
from backend.qa_metrics import evaluate_asset_qa  # noqa: E402


D4_NEGATIVE_PROMPT = (
    "card frame, border, UI frame, decorative frame, arch, scenery, complex background, "
    "cropped legs, cut off feet, close up, waist up, portrait, multiple characters, "
    "text, watermark, signature, blurry, lowres, deformed"
)

D4_BENCHMARK_CASES: List[Dict[str, str]] = [
    {
        "style": "cel_shading",
        "label": "Cartoon Cel-Shading (viền dày)",
        "prompt": (
            "isolated 2D mobile game character sprite, full body head to toe with boots visible, "
            "centered with generous empty white margin around entire figure, knight hero in silver and red armor, "
            "bold black ink outline, flat cel-shaded colors, plain solid pure white background"
        ),
        "inpaint_prompt": "glowing golden emblem on chest armor, bold black ink outline, flat cel-shaded colors",
        "pose_action": "attack",
    },
    {
        "style": "painterly",
        "label": "Vẽ tay Painterly (viền mảnh, bóng mềm)",
        "prompt": (
            "isolated 2D mobile game character sprite, full body head to toe with boots and feet fully visible, "
            "centered with generous empty white margin around entire figure, Vietnamese historical general in teal and bronze armor holding sword, "
            "hand-painted painterly illustration, fine linework, soft lighting, plain solid pure white background"
        ),
        "inpaint_prompt": "ornate golden dragon crest on chest armor, hand-painted painterly style",
        "pose_action": "attack",
    },
    {
        "style": "chibi",
        "label": "Chibi (tỉ lệ 2-3 đầu)",
        "prompt": (
            "isolated 2D mobile game character sprite, full body head to toe with small boots fully visible, "
            "centered with generous empty white margin around entire figure, 2-head chibi archer heroine holding bow, "
            "oversized head, cute expressive eyes, clean readable silhouette, plain solid pure white background"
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


def _save_thumbnail(png_bytes: bytes, path: Path, target_cell_px: int) -> None:
    im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    im.thumbnail((target_cell_px, target_cell_px), Image.Resampling.LANCZOS)
    im.save(path, format="PNG")


def run_d4_benchmark(
    *,
    worker_url: str,
    out_dir: Path,
    target_cell_px: int = 256,
    seed: int = 101,
    model_id: Optional[str] = None,
    pose_strength: float = 0.68,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_url = worker_url.rstrip("/")

    health = _http_json(f"{base_url}/health", timeout=10.0)
    results: List[Dict[str, Any]] = []
    all_passed = True

    for case in D4_BENCHMARK_CASES:
        style = case["style"]
        entry: Dict[str, Any] = {
            "style": style,
            "label": case["label"],
            "prompt": case["prompt"],
            "seed": seed,
            "status": "pending",
        }
        try:
            # 1. Concept Master
            c_payload: Dict[str, Any] = {
                "prompt": case["prompt"],
                "negative_prompt": D4_NEGATIVE_PROMPT,
                "style": style,
                "seed": seed,
            }
            if model_id:
                c_payload["model_id"] = model_id
            res = _http_json(f"{base_url}/generate/concept", c_payload)
            png_bytes = base64.b64decode(res["image_b64"])
            full_path = out_dir / f"d4_{style}_full.png"
            thumb_path = out_dir / f"d4_{style}_{target_cell_px}px.png"
            full_path.write_bytes(png_bytes)
            _save_thumbnail(png_bytes, thumb_path, target_cell_px)

            master_im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
            w, h = master_im.size
            mask_box = (int(w * 0.28), int(h * 0.30), int(w * 0.72), int(h * 0.60))

            # 2. Masked Inpaint Edit (strict outside-mask preservation check)
            inp_payload: Dict[str, Any] = {
                "image_b64": res["image_b64"],
                "mask_box": list(mask_box),
                "feather_px": 4,
                "prompt": f"{case['prompt']}, {case['inpaint_prompt']}",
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
            _save_thumbnail(inp_bytes, inp_thumb, target_cell_px)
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
            _save_thumbnail(pose_bytes, pose_thumb, target_cell_px)

            # 4. CPU Cutout + Auto-QA
            master_cut = cutout_solid_background(png_bytes, tolerance=42.0, despill_green=True)
            pose_cut = cutout_solid_background(pose_bytes, tolerance=42.0, despill_green=True)
            qa_master = evaluate_asset_qa(master_cut)
            qa_pose = evaluate_asset_qa(pose_cut, reference_png=master_cut)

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
                    "qa_master_alpha": qa_master.get("alpha_coverage"),
                    "qa_master_issues": qa_master.get("issues"),
                    "qa_pose_passed": qa_pose.get("passed"),
                    "qa_pose_silhouette_iou": qa_pose.get("silhouette_iou"),
                    "qa_pose_embedding_sim": qa_pose.get("embedding_similarity"),
                    "qa_pose_issues": qa_pose.get("issues"),
                    "full_image": full_path.name,
                    "preview_256px": thumb_path.name,
                    "inpaint_preview_256px": inp_thumb.name,
                    "pose_preview_256px": pose_thumb.name,
                }
            )
            if not outside_ok:
                all_passed = False
        except HTTPError as exc:
            all_passed = False
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                err_msg = json.loads(raw).get("error", raw)
            except json.JSONDecodeError:
                err_msg = raw
            entry["status"] = "blocked_runtime" if exc.code == 503 else "failed"
            entry["http_status"] = exc.code
            entry["error"] = err_msg
        except URLError as exc:
            all_passed = False
            entry["status"] = "unreachable"
            entry["error"] = str(exc.reason)
        results.append(entry)

    report = {
        "schema": "assetloom-g0-d4-benchmark-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "worker_url": base_url,
        "target_cell_px": target_cell_px,
        "hardware": health.get("hardware"),
        "runtime": health.get("runtime"),
        "all_styles_succeeded": all_passed,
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
        f"- Kết quả sinh ảnh & kiểm tra mask: **{'ĐẠT (đủ 3 phong cách)' if all_passed else 'CHƯA QUA CỔNG (thiếu runtime hoặc lỗi)'}**",
        "",
        "| Phong cách | Trạng thái | Model | Concept (s) | Inpaint (s) / Ngoài mask | Pose (s) / IoU / Emb | QA Master | Peak VRAM (MiB) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        if r["status"] == "succeeded":
            inp_col = f"{r.get('inpaint_s', 'N/A')}s / {'OK' if r.get('outside_mask_preserved') else 'FAIL'}"
            pose_col = f"{r.get('pose_s', 'N/A')}s / {r.get('qa_pose_silhouette_iou', 'N/A')} / {r.get('qa_pose_embedding_sim', 'N/A')}"
            qa_col = "PASS" if r.get("qa_master_passed") else "; ".join(r.get("qa_master_issues") or ["FAIL"])
        else:
            inp_col = r.get("error", "")
            pose_col = "N/A"
            qa_col = "N/A"
        lines.append(
            f"| {r['style']} | {r['status']} | {r.get('model', 'N/A')} | "
            f"{r.get('generation_s', 'N/A')} | {inp_col} | {pose_col} | {qa_col} | {r.get('peak_vram_mib', 'N/A')} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 0 D4 real benchmark against GPU Worker.")
    parser.add_argument("--worker-url", default="http://127.0.0.1:18770")
    parser.add_argument("--out-dir", type=Path, default=Path(".local-reference/g0-d4-benchmark"))
    parser.add_argument("--cell-px", type=int, default=256)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--pose-strength", type=float, default=0.68)
    args = parser.parse_args(argv)
    report = run_d4_benchmark(
        worker_url=args.worker_url,
        out_dir=args.out_dir,
        target_cell_px=args.cell_px,
        seed=args.seed,
        model_id=args.model_id,
        pose_strength=args.pose_strength,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["all_styles_succeeded"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

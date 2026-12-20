"""Phase 0 D4 Real-Measurement Pilot Benchmark Harness (SPEC_V3 §4).

Runs the 3 mandatory D4 styles (cel_shading, painterly, chibi) against a live
AssetLoom GPU Worker HTTP server, records real cold-load latency, warm
generation latency, peak VRAM, saves 256px mobile target-cell previews, and
emits a structured G0 JSON + Markdown report.

Strictly Zero Mock Data: if the GPU worker lacks torch/diffusers (HTTP 503) or
is unreachable, records the exact real failure and never fabricates metrics.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image


D4_BENCHMARK_CASES: List[Dict[str, str]] = [
    {
        "style": "cel_shading",
        "label": "Cartoon Cel-Shading (viền dày)",
        "prompt": "full body 2D mobile game knight hero, bold ink outline, flat cel-shaded colors, clean neutral background",
    },
    {
        "style": "painterly",
        "label": "Vẽ tay Painterly (viền mảnh, bóng mềm)",
        "prompt": "full body Vietnamese historical general, painterly hand-painted 2D mobile game art, teal armor, bronze sword, soft studio lighting",
    },
    {
        "style": "chibi",
        "label": "Chibi (tỉ lệ 2-3 đầu)",
        "prompt": "full body 2-head chibi archer heroine, oversized head, simple readable silhouette, clean 2D game sprite, neutral background",
    },
]


def _http_json(url: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 600.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_d4_benchmark(
    *,
    worker_url: str,
    out_dir: Path,
    target_cell_px: int = 256,
    seed: int = 101,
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
            res = _http_json(
                f"{base_url}/generate/concept",
                {"prompt": case["prompt"], "style": style, "seed": seed},
            )
            png_bytes = base64.b64decode(res["image_b64"])
            full_path = out_dir / f"d4_{style}_full.png"
            thumb_path = out_dir / f"d4_{style}_{target_cell_px}px.png"
            full_path.write_bytes(png_bytes)

            im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
            im.thumbnail((target_cell_px, target_cell_px), Image.Resampling.LANCZOS)
            im.save(thumb_path, format="PNG")

            entry.update(
                {
                    "status": "succeeded",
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
                    "full_image": full_path.name,
                    "preview_256px": thumb_path.name,
                }
            )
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
        f"- Kết quả tổng: **{'ĐẠT (đủ 3 phong cách)' if all_passed else 'CHƯA QUA CỔNG (thiếu runtime hoặc lỗi sinh ảnh)'}**",
        "",
        "| Phong cách | Trạng thái | Model | Load (s) | Gen (s) | Peak VRAM (MiB) | Ghi chú |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :--- |",
    ]
    for r in results:
        lines.append(
            f"| {r['style']} | {r['status']} | {r.get('model', 'N/A')} | "
            f"{r.get('load_s', 'N/A')} | {r.get('generation_s', 'N/A')} | "
            f"{r.get('peak_vram_mib', 'N/A')} | {r.get('error', r.get('preview_256px', ''))} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 0 D4 real benchmark against GPU Worker.")
    parser.add_argument("--worker-url", default="http://127.0.0.1:18770")
    parser.add_argument("--out-dir", type=Path, default=Path(".local-reference/g0-d4-benchmark"))
    parser.add_argument("--cell-px", type=int, default=256)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args(argv)
    report = run_d4_benchmark(
        worker_url=args.worker_url,
        out_dir=args.out_dir,
        target_cell_px=args.cell_px,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["all_styles_succeeded"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

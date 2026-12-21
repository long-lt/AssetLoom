"""Unit tests for Windows GPU Worker local SDXL / ComfyUI HTTP backend."""
from __future__ import annotations

import base64
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import threading
import unittest
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw

from backend.image_ops import cutout_solid_background, verify_outside_mask_preserved
from backend.qa_metrics import evaluate_asset_qa
from workers.benchmark_d4_pilot import evaluate_g0_case_verdict, main as g0_main, run_d4_benchmark
from workers.gpu_worker import GPUWorkerHTTPServer


def _make_png(size=(64, 64), color=(50, 120, 200, 255)) -> bytes:
    im = Image.new("RGBA", size, color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _make_centered_sprite(size=(64, 64), box=(18, 12, 46, 52), color=(45, 95, 160, 255)) -> bytes:
    im = Image.new("RGBA", size, (255, 255, 255, 255))
    ImageDraw.Draw(im).rectangle(box, fill=color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


class _FakeComfyHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def _json(self, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/system_stats":
            self._json(
                {
                    "system": {"comfyui_version": "0.48.0", "pytorch_version": "2.11.0+cu128"},
                    "devices": [{"type": "cuda", "name": "RTX 3060"}],
                }
            )
            return
        if parsed.path == "/object_info/CheckpointLoaderSimple":
            self._json(
                {
                    "CheckpointLoaderSimple": {
                        "input": {"required": {"ckpt_name": [["sd_xl_base_1.0.safetensors"]]}}
                    }
                }
            )
            return
        if parsed.path.startswith("/history/"):
            pid = parsed.path.split("/")[-1]
            self._json(
                {
                    pid: {
                        "status": {"status_str": "success"},
                        "outputs": {
                            "7": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}
                        },
                    }
                }
            )
            return
        if parsed.path == "/view":
            png = _make_png((64, 64), (210, 80, 60, 255))
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(png)))
            self.end_headers()
            self.wfile.write(png)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        parsed = urlparse(self.path)
        if parsed.path == "/upload/image":
            self._json({"name": "uploaded.png"})
            return
        if parsed.path == "/prompt":
            self._json({"prompt_id": "pid_test_1"})
            return
        self.send_error(HTTPStatus.NOT_FOUND)


class TestGPUWorkerLocalSDXL(unittest.TestCase):
    def test_comfyui_local_engine_concept_inpaint_and_pose(self) -> None:
        fake_comfy = ThreadingHTTPServer(("127.0.0.1", 0), _FakeComfyHandler)
        comfy_port = fake_comfy.server_address[1]
        t_comfy = threading.Thread(target=fake_comfy.serve_forever, daemon=True)
        t_comfy.start()

        worker = GPUWorkerHTTPServer(
            ("127.0.0.1", 0),
            comfyui_url=f"http://127.0.0.1:{comfy_port}",
            local_checkpoint="sd_xl_base_1.0.safetensors",
        )
        w_port = worker.server_address[1]
        t_worker = threading.Thread(target=worker.serve_forever, daemon=True)
        t_worker.start()

        try:
            with urlopen(f"http://127.0.0.1:{w_port}/health", timeout=5) as resp:
                health = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(health["runtime"]["runtime_ready"])
            self.assertEqual(health["runtime"]["backend_engine"], "comfyui_local")
            self.assertEqual(health["default_plan"]["model_id"], "sd_xl_base_1.0.safetensors")

            # Concept
            req_c = Request(
                f"http://127.0.0.1:{w_port}/generate/concept",
                data=json.dumps({"prompt": "knight hero", "style": "cel_shading", "seed": 11}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_c, timeout=5) as resp:
                c_res = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(c_res["model"], "sd_xl_base_1.0.safetensors")
            self.assertTrue(c_res["provider"].startswith("comfyui_"))

            # Inpaint must preserve 100% pixels outside mask + feather_px
            orig_png = _make_png((64, 64), (20, 40, 80, 255))
            box = [16, 16, 48, 48]
            req_i = Request(
                f"http://127.0.0.1:{w_port}/generate/inpaint",
                data=json.dumps(
                    {
                        "image_b64": base64.b64encode(orig_png).decode("ascii"),
                        "mask_box": box,
                        "feather_px": 2,
                        "prompt": "gold emblem",
                        "seed": 12,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_i, timeout=5) as resp:
                i_res = json.loads(resp.read().decode("utf-8"))
            edited_png = base64.b64decode(i_res["image_b64"])
            self.assertTrue(verify_outside_mask_preserved(orig_png, edited_png, mask_box=tuple(box), feather_px=2))

            # Pose
            req_p = Request(
                f"http://127.0.0.1:{w_port}/generate/pose",
                data=json.dumps(
                    {
                        "master_image_b64": base64.b64encode(orig_png).decode("ascii"),
                        "action": "attack",
                        "prompt": "knight hero",
                        "seed": 13,
                        "strength": 0.65,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_p, timeout=5) as resp:
                p_res = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(p_res["action"], "attack")
            self.assertEqual(p_res["model"], "sd_xl_base_1.0.safetensors")

            # Full G0 D4 runner end-to-end against local worker:
            # Because fake ComfyUI returns a solid edge-touching square for both master and pose,
            # render succeeds, but Auto-QA MUST FAIL (touches_edge + frozen pose) and gate MUST FAIL.
            from pathlib import Path
            import tempfile

            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp)
                report = run_d4_benchmark(
                    worker_url=f"http://127.0.0.1:{w_port}",
                    out_dir=out_dir,
                    target_cell_px=64,
                    model_id="sd_xl_base_1.0.safetensors",
                )
                self.assertTrue(report["render_succeeded"])
                self.assertFalse(report["auto_qa_passed"])
                self.assertEqual(report["human_review_status"], "pending")
                self.assertEqual(report["g0_gate_verdict"], "FAIL")
                self.assertFalse(report["g0_gate_passed"])
                self.assertGreater(len(report["blockers"]), 0)
                self.assertEqual(len(report["cases"]), 3)
                for case in report["cases"]:
                    self.assertEqual(case["status"], "succeeded")
                    self.assertEqual(case["auto_qa_verdict"], "fail")
                    self.assertTrue(case["outside_mask_preserved"])
                    self.assertEqual(case["outside_mask_rgb_diff"], 0.0)
                    self.assertTrue((out_dir / case["preview_256px"]).is_file())
                    self.assertTrue((out_dir / case["inpaint_preview_256px"]).is_file())
                    self.assertTrue((out_dir / case["pose_preview_256px"]).is_file())
        finally:
            worker.shutdown()
            worker.server_close()
            fake_comfy.shutdown()
            fake_comfy.server_close()

    def test_g0_verdict_never_passes_edge_or_pose_failures_and_requires_human_review(self) -> None:
        # 1. Edge failure on master -> FAIL
        v_edge = evaluate_g0_case_verdict(
            qa_master={"passed": False, "touches_edge": True, "bbox": [0, 0, 64, 64], "issues": ["chạm biên"]},
            qa_pose={"passed": True, "touches_edge": False, "silhouette_iou": 0.65, "embedding_similarity": 0.90, "issues": []},
            outside_mask_preserved=True,
            outside_mask_rgb_diff=0.0,
        )
        self.assertFalse(v_edge["passed"])
        self.assertEqual(v_edge["verdict"], "fail")

        # 2. Static/frozen pose (IoU > 0.90) -> FAIL even when master & pose pass cutout QA
        v_frozen = evaluate_g0_case_verdict(
            qa_master={"passed": True, "touches_edge": False, "bbox": [16, 12, 48, 56], "issues": []},
            qa_pose={"passed": True, "touches_edge": False, "silhouette_iou": 0.96, "embedding_similarity": 0.99, "issues": []},
            outside_mask_preserved=True,
            outside_mask_rgb_diff=0.0,
        )
        self.assertFalse(v_frozen["passed"])
        self.assertEqual(v_frozen["verdict"], "fail")
        self.assertTrue(any("đứng yên" in r for r in v_frozen["failure_reasons"]))

        # 3. Clean master + genuinely moved pose (0.25 <= IoU <= 0.90, emb >= 0.70) -> Auto-QA PASS
        v_ok = evaluate_g0_case_verdict(
            qa_master={"passed": True, "touches_edge": False, "bbox": [16, 12, 48, 56], "issues": []},
            qa_pose={"passed": True, "touches_edge": False, "silhouette_iou": 0.68, "embedding_similarity": 0.88, "issues": []},
            outside_mask_preserved=True,
            outside_mask_rgb_diff=0.0,
        )
        self.assertTrue(v_ok["passed"])
        self.assertEqual(v_ok["verdict"], "pass")

        # 4. End-to-end CLI exit codes: PENDING_HUMAN_REVIEW -> 3, rejected -> 2, approved -> 0
        from pathlib import Path
        import tempfile

        call_counter = {"n": 0}

        class _CleanMotionComfyHandler(_FakeComfyHandler):
            def do_GET(self) -> None:
                if urlparse(self.path).path == "/view":
                    idx = call_counter["n"] % 3
                    call_counter["n"] += 1
                    # 0=concept, 1=inpaint, 2=pose (wider swinging silhouette, no edge touch, same color identity)
                    if idx == 2:
                        png = _make_centered_sprite(box=(10, 14, 54, 52))
                    else:
                        png = _make_centered_sprite(box=(20, 12, 44, 52))
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(png)))
                    self.end_headers()
                    self.wfile.write(png)
                    return
                super().do_GET()

        fake_comfy = ThreadingHTTPServer(("127.0.0.1", 0), _CleanMotionComfyHandler)
        comfy_port = fake_comfy.server_address[1]
        threading.Thread(target=fake_comfy.serve_forever, daemon=True).start()

        worker = GPUWorkerHTTPServer(
            ("127.0.0.1", 0),
            comfyui_url=f"http://127.0.0.1:{comfy_port}",
            local_checkpoint="sd_xl_base_1.0.safetensors",
        )
        w_port = worker.server_address[1]
        threading.Thread(target=worker.serve_forever, daemon=True).start()

        try:
            with tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                # Without human review -> exit 3 (PENDING_HUMAN_REVIEW), NEVER exit 0
                rc_pending = g0_main(
                    ["--worker-url", f"http://127.0.0.1:{w_port}", "--out-dir", str(base / "pending"), "--cell-px", "64"]
                )
                self.assertEqual(rc_pending, 3)
                rep_p = json.loads((base / "pending" / "g0_d4_report.json").read_text(encoding="utf-8"))
                self.assertTrue(rep_p["auto_qa_passed"])
                self.assertEqual(rep_p["g0_gate_verdict"], "PENDING_HUMAN_REVIEW")
                self.assertFalse(rep_p["g0_gate_passed"])

                # Extract exact preview bindings produced by this run
                bindings = {c["style"]: c["review_binding"] for c in rep_p["cases"]}
                for st, b in bindings.items():
                    self.assertEqual(b["target_cell_px"], 64)
                    self.assertEqual(len(b["master_preview_sha256"]), 64)
                    self.assertEqual(len(b["inpaint_preview_sha256"]), 64)
                    self.assertEqual(len(b["pose_preview_sha256"]), 64)

                # Unbound / missing-digest approval MUST be downgraded to pending (exit 3), NEVER exit 0
                unbound_file = base / "unbound_approve.json"
                unbound_file.write_text(
                    json.dumps(
                        {
                            "cel_shading": {"verdict": "approved", "reviewer": "lead"},
                            "painterly": {"verdict": "approved", "reviewer": "lead"},
                            "chibi": {"verdict": "approved", "reviewer": "lead"},
                        }
                    ),
                    encoding="utf-8",
                )
                rc_unbound = g0_main(
                    [
                        "--worker-url",
                        f"http://127.0.0.1:{w_port}",
                        "--out-dir",
                        str(base / "unbound"),
                        "--cell-px",
                        "64",
                        "--review-file",
                        str(unbound_file),
                    ]
                )
                self.assertEqual(rc_unbound, 3)
                rep_u = json.loads((base / "unbound" / "g0_d4_report.json").read_text(encoding="utf-8"))
                self.assertEqual(rep_u["g0_gate_verdict"], "PENDING_HUMAN_REVIEW")
                self.assertTrue(all(c["human_review"]["stale"] for c in rep_u["cases"]))
                self.assertTrue(all(c["human_review"]["verdict"] == "pending" for c in rep_u["cases"]))

                # Wrong target_cell_px or wrong digest on one style -> downgraded to pending (exit 3)
                wrong_size_file = base / "wrong_size.json"
                wrong_size_file.write_text(
                    json.dumps(
                        {
                            "cel_shading": {"verdict": "approved", "reviewer": "lead", **bindings["cel_shading"], "target_cell_px": 256},
                            "painterly": {"verdict": "approved", "reviewer": "lead", **bindings["painterly"], "pose_preview_sha256": "0" * 64},
                            "chibi": {"verdict": "approved", "reviewer": "lead", **bindings["chibi"]},
                        }
                    ),
                    encoding="utf-8",
                )
                rc_wrong = g0_main(
                    [
                        "--worker-url",
                        f"http://127.0.0.1:{w_port}",
                        "--out-dir",
                        str(base / "wrong_bind"),
                        "--cell-px",
                        "64",
                        "--review-file",
                        str(wrong_size_file),
                    ]
                )
                self.assertEqual(rc_wrong, 3)
                rep_w = json.loads((base / "wrong_bind" / "g0_d4_report.json").read_text(encoding="utf-8"))
                by_style = {c["style"]: c["human_review"] for c in rep_w["cases"]}
                self.assertEqual(by_style["cel_shading"]["verdict"], "pending")
                self.assertTrue(by_style["cel_shading"]["stale"])
                self.assertEqual(by_style["painterly"]["verdict"], "pending")
                self.assertTrue(by_style["painterly"]["stale"])
                self.assertEqual(by_style["chibi"]["verdict"], "approved")
                self.assertTrue(by_style["chibi"]["bound"])

                # Bound human review rejecting one style -> exit 2 (FAIL)
                rej_file = base / "reject.json"
                rej_file.write_text(
                    json.dumps(
                        {
                            "cel_shading": {"verdict": "approved", "reviewer": "lead", **bindings["cel_shading"]},
                            "painterly": {"verdict": "rejected", "reviewer": "lead", "notes": "sword blur", **bindings["painterly"]},
                            "chibi": {"verdict": "approved", "reviewer": "lead", **bindings["chibi"]},
                        }
                    ),
                    encoding="utf-8",
                )
                rc_rej = g0_main(
                    [
                        "--worker-url",
                        f"http://127.0.0.1:{w_port}",
                        "--out-dir",
                        str(base / "rejected"),
                        "--cell-px",
                        "64",
                        "--review-file",
                        str(rej_file),
                    ]
                )
                self.assertEqual(rc_rej, 2)

                # Bound human review approving all 3 styles with exact digests & size -> exit 0 (PASS)
                app_file = base / "approve.json"
                app_file.write_text(
                    json.dumps(
                        {
                            "cel_shading": {"verdict": "approved", "reviewer": "lead", **bindings["cel_shading"]},
                            "painterly": {"verdict": "approved", "reviewer": "lead", **bindings["painterly"]},
                            "chibi": {"verdict": "approved", "reviewer": "lead", **bindings["chibi"]},
                        }
                    ),
                    encoding="utf-8",
                )
                rc_pass = g0_main(
                    [
                        "--worker-url",
                        f"http://127.0.0.1:{w_port}",
                        "--out-dir",
                        str(base / "approved"),
                        "--cell-px",
                        "64",
                        "--review-file",
                        str(app_file),
                    ]
                )
                self.assertEqual(rc_pass, 0)
                rep_ok = json.loads((base / "approved" / "g0_d4_report.json").read_text(encoding="utf-8"))
                self.assertEqual(rep_ok["g0_gate_verdict"], "PASS")
                self.assertTrue(rep_ok["g0_gate_passed"])
                self.assertTrue(all(c["human_review"]["bound"] for c in rep_ok["cases"]))
        finally:
            worker.shutdown()
            worker.server_close()
            fake_comfy.shutdown()
            fake_comfy.server_close()

    def test_cutout_cleans_vae_corner_speckle_but_preserves_real_edge_touch(self) -> None:
        # 1. Centered sprite with 2px disconnected VAE corner speckle at (0, 63) & (1, 63)
        im_speckle = Image.new("RGBA", (64, 64), (255, 255, 255, 255))
        ImageDraw.Draw(im_speckle).rectangle((18, 12, 46, 52), fill=(45, 95, 160, 255))
        im_speckle.putpixel((0, 63), (155, 255, 245, 255))
        im_speckle.putpixel((1, 63), (155, 255, 245, 255))
        buf1 = io.BytesIO()
        im_speckle.save(buf1, format="PNG")
        cut1 = cutout_solid_background(buf1.getvalue(), tolerance=42.0, despill_green=True)
        qa1 = evaluate_asset_qa(cut1)
        self.assertFalse(qa1["touches_edge"])
        self.assertTrue(qa1["passed"])

        # 2. Real sprite touching the left edge MUST still fail strict edge QA
        im_edge = Image.new("RGBA", (64, 64), (255, 255, 255, 255))
        ImageDraw.Draw(im_edge).rectangle((0, 12, 46, 52), fill=(45, 95, 160, 255))
        buf2 = io.BytesIO()
        im_edge.save(buf2, format="PNG")
        cut2 = cutout_solid_background(buf2.getvalue(), tolerance=42.0, despill_green=True)
        qa2 = evaluate_asset_qa(cut2)
        self.assertTrue(qa2["touches_edge"])
        self.assertFalse(qa2["passed"])


if __name__ == "__main__":
    unittest.main()

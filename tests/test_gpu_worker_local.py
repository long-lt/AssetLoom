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

from PIL import Image

from backend.image_ops import verify_outside_mask_preserved
from workers.gpu_worker import GPUWorkerHTTPServer


def _make_png(size=(64, 64), color=(50, 120, 200, 255)) -> bytes:
    im = Image.new("RGBA", size, color)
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

            # Full G0 D4 runner end-to-end against local worker
            from pathlib import Path
            import tempfile
            from workers.benchmark_d4_pilot import run_d4_benchmark

            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp)
                report = run_d4_benchmark(
                    worker_url=f"http://127.0.0.1:{w_port}",
                    out_dir=out_dir,
                    target_cell_px=64,
                    model_id="sd_xl_base_1.0.safetensors",
                )
                self.assertTrue(report["all_styles_succeeded"])
                self.assertEqual(len(report["cases"]), 3)
                for case in report["cases"]:
                    self.assertEqual(case["status"], "succeeded")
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


if __name__ == "__main__":
    unittest.main()

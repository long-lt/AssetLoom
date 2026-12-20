"""Unit and HTTP integration tests for prototype.hardware_advisor."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from prototype.hardware_advisor import (
    HardwareProfile,
    probe_hardware,
    recommend_models,
    style_from_profile_id,
)
from prototype.webapp import AssetLoomHTTPServer


class TestHardwareAdvisor(unittest.TestCase):
    def test_real_host_probe_and_recommendation(self) -> None:
        hw = probe_hardware()
        self.assertTrue(hw.os_name)
        self.assertGreaterEqual(hw.cpu_cores, 1)
        self.assertGreater(hw.free_disk_gb, 0.0)
        self.assertIn(hw.backend, {"cuda", "mps", "rocm", "cpu"})
        report = recommend_models(hw, style="painterly")
        self.assertEqual(report["schema"], "assetloom-hardware-recommendation-v1")
        self.assertEqual(report["style"]["id"], "painterly")
        self.assertGreaterEqual(len(report["recommendations"]), 1)
        for rec in report["recommendations"]:
            self.assertTrue(rec["model_id"])
            self.assertTrue(rec["commercial_license"])
            self.assertEqual(len(rec["resolution"]), 2)

    def test_cuda_tiers_and_warnings(self) -> None:
        rtx4090 = HardwareProfile(
            os_name="Windows", os_version="11", arch="AMD64",
            cpu_name="Ryzen 9", cpu_cores=16, ram_gb=64.0, free_disk_gb=200.0,
            backend="cuda", gpu_name="NVIDIA GeForce RTX 4090", vram_gb=24.0,
        )
        r4090 = recommend_models(rtx4090, style="cel_shading")
        self.assertEqual(r4090["tier"]["id"], "high_gpu")
        self.assertEqual(r4090["recommendations"][0]["resolution"], [1024, 1024])
        self.assertEqual(r4090["recommendations"][1]["precision"], "bf16")

        rtx3060 = HardwareProfile(
            os_name="Windows", os_version="11", arch="AMD64",
            cpu_name="Core i5", cpu_cores=12, ram_gb=32.0, free_disk_gb=120.0,
            backend="cuda", gpu_name="NVIDIA GeForce RTX 3060", vram_gb=12.0,
        )
        r3060 = recommend_models(rtx3060, style="painterly")
        self.assertEqual(r3060["tier"]["id"], "mid_gpu")
        self.assertEqual(r3060["recommendations"][0]["model_id"], "stabilityai/stable-diffusion-xl-base-1.0")
        self.assertIn("enable_model_cpu_offload", r3060["recommendations"][0]["memory_flags"])

        gtx1660 = HardwareProfile(
            os_name="Windows", os_version="10", arch="AMD64",
            cpu_name="Core i5", cpu_cores=6, ram_gb=16.0, free_disk_gb=50.0,
            backend="cuda", gpu_name="NVIDIA GeForce GTX 1660", vram_gb=6.0,
        )
        r1660 = recommend_models(gtx1660, style="chibi")
        self.assertEqual(r1660["tier"]["id"], "entry_gpu")
        self.assertEqual(r1660["recommendations"][0]["model_id"], "stable-diffusion-v1-5/stable-diffusion-v1-5")

        low_disk = HardwareProfile(
            os_name="Linux", os_version="6.8", arch="x86_64",
            cpu_name="Xeon", cpu_cores=8, ram_gb=8.0, free_disk_gb=3.0,
            backend="cpu", gpu_name=None, vram_gb=None,
        )
        r_cpu = recommend_models(low_disk, style="pixel_art")
        self.assertEqual(r_cpu["tier"]["id"], "cpu_only")
        self.assertEqual(r_cpu["recommendations"][0]["tier_fit"], "fallback")
        self.assertTrue(any("RAM" in w for w in r_cpu["warnings"]))
        self.assertTrue(any("ổ trống" in w for w in r_cpu["warnings"]))

    def test_apple_mps_tiers(self) -> None:
        m3_16 = HardwareProfile(
            os_name="Darwin", os_version="25.0", arch="arm64",
            cpu_name="Apple M3", cpu_cores=8, ram_gb=16.0, free_disk_gb=40.0,
            backend="mps", gpu_name="Apple M3 (10-core GPU)", vram_gb=16.0,
            is_unified_memory=True,
        )
        self.assertEqual(recommend_models(m3_16, style="painterly")["tier"]["id"], "apple_mid")

        m1_8 = HardwareProfile(
            os_name="Darwin", os_version="24.0", arch="arm64",
            cpu_name="Apple M1", cpu_cores=8, ram_gb=8.0, free_disk_gb=40.0,
            backend="mps", gpu_name="Apple M1", vram_gb=8.0,
            is_unified_memory=True,
        )
        res_m1 = recommend_models(m1_8, style="chibi")
        self.assertEqual(res_m1["tier"]["id"], "apple_low")
        self.assertEqual(res_m1["recommendations"][0]["model_id"], "stable-diffusion-v1-5/stable-diffusion-v1-5")

    def test_invalid_style_rejected_and_profile_mapping(self) -> None:
        hw = probe_hardware()
        with self.assertRaises(ValueError):
            recommend_models(hw, style="nonexistent_style")
        self.assertEqual(style_from_profile_id("proj_cel"), "cel_shading")
        self.assertEqual(style_from_profile_id("proj_chibi"), "chibi")
        self.assertEqual(style_from_profile_id("svhk_2d"), "painterly")

    def test_webapp_hardware_endpoint_and_host_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server = AssetLoomHTTPServer(("127.0.0.1", 0), data_dir=Path(tmp))
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                url = f"http://127.0.0.1:{port}/api/hardware-recommendation?project_id=proj_chibi"
                with urlopen(url, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["style"]["id"], "chibi")
                self.assertGreaterEqual(len(payload["recommendations"]), 1)

                bad_style = f"http://127.0.0.1:{port}/api/hardware-recommendation?style=invalid"
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(bad_style, timeout=5)
                self.assertEqual(ctx.exception.code, 400)

                bad_host = Request(
                    f"http://127.0.0.1:{port}/api/hardware-recommendation",
                    headers={"Host": "evil.example.com"},
                )
                with self.assertRaises(HTTPError) as ctx2:
                    urlopen(bad_host, timeout=5)
                self.assertEqual(ctx2.exception.code, 403)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()

"""P1-1 tests: Godot 4 character export bundle and honest import smoke verification.

Uses synthetic RGBA PNG fixtures in a disposable temp directory only (no live data,
no GPU). Never fabricates Godot editor signoff when no Godot 4 binary is installed.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from backend.phase4_6 import export_godot_character_bundle, run_godot_import_smoke


def _make_hero_png(color=(45, 95, 160, 255), size=128) -> bytes:
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse((44, 16, 84, 52), fill=(232, 198, 170, 255))
    d.rectangle((40, 52, 88, 96), fill=color)
    d.rectangle((44, 96, 58, 118), fill=color)
    d.rectangle((70, 96, 84, 118), fill=color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


class TestGodotCharacterExport(unittest.TestCase):
    def test_exports_complete_godot_bundle_with_pivot_alpha_and_fps(self) -> None:
        master_png = _make_hero_png(color=(45, 95, 160, 255))
        attack_png = _make_hero_png(color=(180, 50, 40, 255))
        with tempfile.TemporaryDirectory() as tmp:
            bundle = export_godot_character_bundle(
                out_dir=Path(tmp) / "godot_exports",
                project_id="proj_godot_smoke",
                character_name="HeroSmoke",
                base_png=master_png,
                cell_size=256,
                pivot=(0.5, 0.9375),
                fps=12,
                clip_frames={"idle": [master_png], "attack": [attack_png, master_png]},
            )
            bdir = Path(bundle["bundle_dir"])
            for rel in (
                "atlas.png",
                "atlas.json",
                "character_frames.tres",
                "character.tscn",
                "project.godot",
                "verify_import.gd",
            ):
                self.assertTrue((bdir / rel).is_file(), f"Missing {rel}")

            # Verify RGBA transparency & opaque sprite pixels
            with Image.open(bdir / "atlas.png") as im:
                self.assertEqual(im.mode, "RGBA")
                min_a, max_a = im.getchannel("A").getextrema()
                self.assertEqual(min_a, 0)
                self.assertGreater(max_a, 200)

            # Verify manifest pivot, Godot centered=true offset, FPS, and loop
            manifest = json.loads((bdir / "atlas.json").read_text(encoding="utf-8"))
            godot_offset = manifest["meta"]["godot"]["offset"]
            self.assertEqual(godot_offset, {"x": 0.0, "y": -112.0})
            self.assertEqual(manifest["animations"]["idle"]["fps"], 8)
            self.assertTrue(manifest["animations"]["idle"]["loop"])
            self.assertEqual(manifest["animations"]["attack"]["fps"], 16)
            self.assertFalse(manifest["animations"]["attack"]["loop"])

            # Verify SpriteFrames .tres & AnimatedSprite2D .tscn reflect exact FPS/loop/offset
            tres = (bdir / "character_frames.tres").read_text(encoding="utf-8")
            self.assertIn('type="SpriteFrames"', tres)
            self.assertIn('type="AtlasTexture"', tres)
            self.assertIn('"name": &"idle"', tres)
            self.assertIn('"speed": 8.0', tres)
            self.assertIn('"loop": true', tres)
            self.assertIn('"name": &"attack"', tres)
            self.assertIn('"speed": 16.0', tres)
            self.assertIn('"loop": false', tres)

            tscn = (bdir / "character.tscn").read_text(encoding="utf-8")
            self.assertIn("centered = true", tscn)
            self.assertIn("offset = Vector2(0.0, -112.0)", tscn)
            self.assertIn('animation = &"idle"', tscn)

            # Run honest import smoke: real headless Godot if installed, else honest False (no fabricated signoff)
            smoke = run_godot_import_smoke(bdir)
            self.assertTrue(smoke["static_bundle_valid"])
            self.assertTrue(smoke["has_transparent_alpha"])
            self.assertEqual(smoke["missing_files"], [])
            if os.environ.get("ASSETLOOM_REQUIRE_GODOT_SMOKE", "").strip() == "1":
                self.assertTrue(
                    smoke["godot_binary_found"],
                    msg="ASSETLOOM_REQUIRE_GODOT_SMOKE=1 but Godot binary not found",
                )
            if not smoke["godot_binary_found"]:
                self.assertFalse(smoke["godot_editor_verified"])
                self.assertIn("no editor signoff fabricated", smoke["reason"].lower())
            else:
                self.assertTrue(smoke["godot_editor_verified"], msg=str(smoke))
                self.assertTrue(smoke["atlas_imported_file_exists"])
                self.assertTrue(bool(smoke["godot_version"]))
                self.assertEqual(smoke["import_exit_code"], 0)
                self.assertEqual(smoke["verify_exit_code"], 0)
                evidence = smoke["evidence"]
                self.assertIsInstance(evidence, dict)
                self.assertTrue(evidence["alpha_detected"])
                self.assertTrue(evidence["centered"])
                self.assertEqual(evidence["offset"], [0.0, -112.0])
                idle_ev = evidence["clips"]["idle"]
                self.assertEqual(idle_ev["fps"], 8.0)
                self.assertTrue(idle_ev["loop"])
                self.assertEqual(idle_ev["frame_count"], 1)
                self.assertTrue(idle_ev["playback_verified"])
                self.assertEqual(len(idle_ev["frame_regions"]), 1)
                attack_ev = evidence["clips"]["attack"]
                self.assertEqual(attack_ev["fps"], 16.0)
                self.assertFalse(attack_ev["loop"])
                self.assertEqual(attack_ev["frame_count"], 2)
                self.assertTrue(attack_ev["playback_verified"])
                self.assertEqual(len(attack_ev["frame_regions"]), 2)
                self.assertNotEqual(attack_ev["frame_regions"][0], attack_ev["frame_regions"][1])

    def test_godot_import_smoke_uses_import_flag_and_parses_evidence(self) -> None:
        master_png = _make_hero_png()
        with tempfile.TemporaryDirectory() as tmp:
            bundle = export_godot_character_bundle(
                out_dir=Path(tmp) / "godot_exports",
                project_id="proj_mock_godot",
                character_name="HeroMock",
                base_png=master_png,
                cell_size=256,
                pivot=(0.5, 0.9375),
                fps=12,
            )
            bdir = Path(bundle["bundle_dir"])
            calls: list[list[str]] = []
            sample_evidence = {
                "godot_version": "4.8-stable (official)",
                "centered": True,
                "offset": [0.0, -112.0],
                "alpha_detected": True,
                "alpha_mode": 1,
                "alpha_mode_name": "ALPHA_BIT",
                "atlas_size": [256, 256],
                "clips": {
                    "idle": {
                        "fps": 8.0,
                        "loop": True,
                        "frame_count": 1,
                        "frame_regions": [[0, 0, 256, 256]],
                        "playback_verified": True,
                    }
                },
            }

            def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                calls.append(cmd)
                if "--version" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="4.8.stable.official.6b1d9928d\n", stderr="")
                if "--import" in cmd:
                    (bdir / "atlas.png.import").write_text("[remap]\n", encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, stdout="imported\n", stderr="")
                if "--script" in cmd:
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout=f"GODOT_IMPORT_EVIDENCE:{json.dumps(sample_evidence)}\nGODOT_IMPORT_SMOKE_OK\n",
                        stderr="",
                    )
                raise AssertionError(f"Unexpected command: {cmd}")

            with patch("backend.phase4_6._find_godot_binary", return_value="fake_godot"), patch(
                "backend.phase4_6.subprocess.run", side_effect=fake_run
            ):
                smoke = run_godot_import_smoke(bdir)

            self.assertEqual(len(calls), 3)
            self.assertEqual(calls[0], ["fake_godot", "--version"])
            self.assertEqual(calls[1], ["fake_godot", "--headless", "--import", "--path", str(bdir)])
            self.assertEqual(calls[2], ["fake_godot", "--headless", "--path", str(bdir), "--script", "res://verify_import.gd"])
            self.assertTrue(smoke["godot_editor_verified"])
            self.assertTrue(smoke["atlas_imported_file_exists"])
            self.assertEqual(smoke["godot_version"], "4.8.stable.official.6b1d9928d")
            self.assertEqual(smoke["evidence"], sample_evidence)

            # Missing atlas.png.import must fail verification honestly even if exit codes are 0.
            (bdir / "atlas.png.import").unlink()

            def fake_run_no_import_file(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                if "--version" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="4.8.stable.official.6b1d9928d\n", stderr="")
                if "--import" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=f"GODOT_IMPORT_EVIDENCE:{json.dumps(sample_evidence)}\nGODOT_IMPORT_SMOKE_OK\n",
                    stderr="",
                )

            with patch("backend.phase4_6._find_godot_binary", return_value="fake_godot"), patch(
                "backend.phase4_6.subprocess.run", side_effect=fake_run_no_import_file
            ):
                smoke_missing = run_godot_import_smoke(bdir)

            self.assertFalse(smoke_missing["atlas_imported_file_exists"])
            self.assertFalse(smoke_missing["godot_editor_verified"])

    def test_missing_godot_binary_never_fabricates_editor_signoff(self) -> None:
        master_png = _make_hero_png()
        with tempfile.TemporaryDirectory() as tmp:
            bundle = export_godot_character_bundle(
                out_dir=Path(tmp) / "godot_exports",
                project_id="proj_no_godot",
                character_name="HeroNoGodot",
                base_png=master_png,
                cell_size=256,
                pivot=(0.5, 0.9375),
                fps=12,
            )
            with patch("backend.phase4_6._find_godot_binary", return_value=None):
                smoke = run_godot_import_smoke(Path(bundle["bundle_dir"]))
            self.assertTrue(smoke["static_bundle_valid"])
            self.assertFalse(smoke["godot_binary_found"])
            self.assertFalse(smoke["godot_editor_verified"])


if __name__ == "__main__":
    unittest.main()

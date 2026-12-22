"""P1-1 tests: Godot 4 character export bundle and honest import smoke verification.

Uses synthetic RGBA PNG fixtures in a disposable temp directory only (no live data,
no GPU). Never fabricates Godot editor signoff when no Godot 4 binary is installed.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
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
            if not smoke["godot_binary_found"]:
                self.assertFalse(smoke["godot_editor_verified"])
                self.assertIn("no editor signoff fabricated", smoke["reason"].lower())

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

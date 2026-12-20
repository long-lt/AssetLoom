"""Unit tests for AssetLoom Phase 0 offline deterministic mock CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from prototype.core import AssetPipeline, ProductionProfile, sha256_file
from prototype.demo import run_demo


class TestAssetLoomPrototype(unittest.TestCase):
    def _make_profile(
        self,
        project_id: str = "proj_a",
        style_name: str = "cartoon_cel",
        target_engine: str = "Godot 4",
        cell_size: int = 128,
        expected_roster_size: int = 10,
    ) -> ProductionProfile:
        return ProductionProfile(
            project_id=project_id,
            style_name=style_name,
            style_keywords="clean 2D outline",
            target_engine=target_engine,
            cell_size=cell_size,
            fps=12,
            expected_roster_size=expected_roster_size,
        )

    def test_edit_preserves_pixels_outside_mask(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = AssetPipeline(Path(tmp) / "ws")
            pipe.register_profile(self._make_profile(cell_size=64))
            draft = pipe.create_draft_from_prompt("proj_a", "knight hero", seed=1)
            master = pipe.approve_asset(draft.asset_id)

            mask_box = (16, 16, 40, 40)
            edited = pipe.edit_in_mask(master.asset_id, mask_box, "change armor tint", seed=2)

            orig_img = Image.open(master.image_path).convert("RGBA")
            edit_img = Image.open(edited.image_path).convert("RGBA")
            self.assertEqual(orig_img.size, edit_img.size)

            orig_px = orig_img.load()
            edit_px = edit_img.load()
            inside_changed = 0
            x0, y0, x1, y1 = mask_box
            for y in range(orig_img.height):
                for x in range(orig_img.width):
                    if x0 <= x < x1 and y0 <= y < y1:
                        if orig_px[x, y] != edit_px[x, y]:
                            inside_changed += 1
                    else:
                        self.assertEqual(
                            orig_px[x, y],
                            edit_px[x, y],
                            f"Pixel outside mask modified at ({x}, {y})",
                        )
            self.assertGreater(inside_changed, 0)

    def test_pose_binds_immutable_approved_master_even_after_edit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = AssetPipeline(Path(tmp) / "ws")
            pipe.register_profile(self._make_profile(cell_size=64))
            draft = pipe.create_draft_from_prompt("proj_a", "mage hero", seed=7)
            master = pipe.approve_asset(draft.asset_id)
            master_sha_before = sha256_file(Path(master.image_path))

            edited = pipe.edit_in_mask(master.asset_id, (10, 10, 30, 30), "edit robe", seed=8)
            pose = pipe.generate_pose(
                master_asset_id=master.asset_id,
                action="attack",
                prompt="cast spell",
                seed=9,
                prev_frame_id=edited.asset_id,
            )

            self.assertEqual(sha256_file(Path(master.image_path)), master_sha_before)
            self.assertEqual(pose.master_id, master.asset_id)
            self.assertEqual(pose.master_rev, master.master_rev)
            self.assertEqual(pose.master_sha256, master.master_sha256)
            self.assertEqual(pose.reference_frame_id, edited.asset_id)
            self.assertEqual(pose.status, "draft")

    def test_rejects_draft_export_and_unapproved_master_pose(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = AssetPipeline(Path(tmp) / "ws")
            pipe.register_profile(self._make_profile(cell_size=64))
            draft = pipe.create_draft_from_prompt("proj_a", "rogue hero", seed=3)

            with self.assertRaises(ValueError):
                pipe.export_sprite(draft.asset_id, Path(tmp) / "out")

            with self.assertRaises(ValueError):
                pipe.generate_pose(draft.asset_id, "attack", "slash", seed=4)

            master = pipe.approve_asset(draft.asset_id)
            pose_draft = pipe.generate_pose(master.asset_id, "attack", "slash", seed=4)
            with self.assertRaises(ValueError):
                pipe.export_sprite(pose_draft.asset_id, Path(tmp) / "out")

    def test_changed_approved_blob_is_not_a_master_or_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = AssetPipeline(Path(tmp) / "ws")
            pipe.register_profile(self._make_profile(cell_size=64))
            draft = pipe.create_draft_from_prompt("proj_a", "hero", seed=7)
            master = pipe.approve_asset(draft.asset_id)
            Image.new("RGBA", (64, 64), (255, 0, 0, 255)).save(master.image_path)
            with self.assertRaisesRegex(ValueError, "hash"):
                pipe.generate_pose(master.asset_id, "attack", "slash", seed=9)
            out = Path(tmp) / "out"
            with self.assertRaisesRegex(ValueError, "hash"):
                pipe.export_sprite(master.asset_id, out)
            self.assertFalse(list(out.glob("*")))

    def test_export_png_rgba_manifest_hash_size_alpha_and_no_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = AssetPipeline(Path(tmp) / "ws")
            pipe.register_profile(self._make_profile(cell_size=96))
            draft = pipe.create_draft_from_prompt("proj_a", "archer", seed=11, pivot=(48, 84))
            master = pipe.approve_asset(draft.asset_id)
            pose_draft = pipe.generate_pose(master.asset_id, "attack", "shoot bow", seed=12)
            pose_approved = pipe.approve_asset(pose_draft.asset_id)

            export_dir = Path(tmp) / "exports"
            result = pipe.export_sprite(pose_approved.asset_id, export_dir, filename_prefix="archer_atk_001")
            png_path = Path(result["png_path"])
            manifest_path = Path(result["manifest_path"])

            self.assertTrue(png_path.exists())
            self.assertTrue(manifest_path.exists())

            img = Image.open(png_path)
            self.assertEqual(img.mode, "RGBA")
            self.assertEqual(img.size, (96, 96))
            alpha_min, alpha_max = img.getchannel("A").getextrema()
            self.assertEqual(alpha_min, 0)
            self.assertEqual(alpha_max, 255)

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["sprite"]["file_sha256"], sha256_file(png_path))
            self.assertEqual(manifest["sprite"]["width"], 96)
            self.assertEqual(manifest["sprite"]["height"], 96)
            self.assertEqual(manifest["sprite"]["pivot"], {"x": 48, "y": 84})
            self.assertEqual(manifest["master_rev"], master.master_rev)
            self.assertEqual(manifest["master_sha256"], master.master_sha256)

            with self.assertRaises(FileExistsError):
                pipe.export_sprite(pose_approved.asset_id, export_dir, filename_prefix="archer_atk_001")

    def test_two_profiles_do_not_lock_roster_or_style(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "demo_out"
            summary = run_demo(out_dir)
            self.assertEqual(len(summary["profiles"]), 2)
            p1, p2 = summary["profiles"]
            self.assertNotEqual(p1["style_name"], p2["style_name"])
            self.assertNotEqual(p1["expected_roster_size"], p2["expected_roster_size"])
            self.assertNotEqual(p1["expected_roster_size"], 166)
            self.assertNotEqual(p2["expected_roster_size"], 166)
            self.assertNotEqual(p1["cell_size"], p2["cell_size"])
            self.assertTrue(p1["draft_export_blocked"])
            self.assertTrue(p1["unapproved_pose_blocked"])
            self.assertTrue(Path(p1["exported_png"]).exists())
            self.assertTrue(Path(p2["exported_manifest"]).exists())

            with self.assertRaises(FileExistsError):
                run_demo(out_dir)


if __name__ == "__main__":
    unittest.main()

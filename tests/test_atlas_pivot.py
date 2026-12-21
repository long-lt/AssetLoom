"""Verify atlas sprite pivot alignment with an explicit foot marker.

Mirrors Godot 4 Sprite2D/AnimatedSprite2D drawing semantics:
- `centered = true`: destination rect top-left = offset - frame_size / 2.
- To put the pivot pixel at the node origin, offset = frame_size * (0.5 - pivot).
"""
from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from backend.phase4_6 import _place_on_cell, pack_animation_atlas

CELL_SIZE = 320
PIVOT = (0.5, 0.9375)
PIVOT_PX = (round(CELL_SIZE * PIVOT[0]), round(CELL_SIZE * PIVOT[1]))
FOOT_MARKER = (255, 0, 255, 255)  # magenta, unique to the boot


def _make_marked_sprite(
    *,
    width: int = 180,
    height: int = 220,
    body_x: tuple[int, int] = (50, 89),
    cape_x: tuple[int, int] = (110, 170),
) -> bytes:
    """Asymmetric sprite: right-side cape shifts bbox center away from feet."""
    im = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    draw.rectangle((cape_x[0], 40, cape_x[1], 170), fill=(40, 110, 200, 255))
    draw.rectangle((body_x[0], 20, body_x[1], height - 1), fill=(40, 110, 200, 255))
    mid_x = (body_x[0] + body_x[1] + 1) // 2
    draw.rectangle((mid_x - 7, height - 12, mid_x + 6, height - 1), fill=FOOT_MARKER)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _alpha_bbox(im: Image.Image) -> tuple[int, int, int, int]:
    alpha = im.getchannel("A")
    box = alpha.getbbox()
    assert box is not None, "frame has no visible pixels"
    return box


def _marker_bbox(im: Image.Image) -> tuple[int, int, int, int]:
    pixels = im.load()
    xs: list[int] = []
    ys: list[int] = []
    for y in range(im.height):
        for x in range(im.width):
            r, g, b, a = pixels[x, y]
            if a > 128 and r > 170 and b > 170 and g < 110:
                xs.append(x)
                ys.append(y)
    assert xs, "foot marker missing from packed frame"
    return min(xs), min(ys), max(xs) + 1, max(ys) + 1


class TestAtlasPivotFootMarker(unittest.TestCase):
    def test_place_on_cell_aligns_foot_marker_to_pivot(self) -> None:
        sprite = Image.open(io.BytesIO(_make_marked_sprite())).convert("RGBA")
        placed = _place_on_cell(sprite, CELL_SIZE, PIVOT)

        alpha_box = _alpha_bbox(placed)
        self.assertEqual(alpha_box[3], PIVOT_PX[1], "sprite must stand on the pivot line")
        self.assertEqual(alpha_box[3] - 1, PIVOT_PX[1] - 1)

        mx0, _my0, mx1, my1 = _marker_bbox(placed)
        foot_center = (mx0 + mx1) / 2
        self.assertAlmostEqual(foot_center, PIVOT_PX[0], delta=1.5)
        self.assertGreaterEqual(my1, PIVOT_PX[1] - 2)
        self.assertLessEqual(my1, PIVOT_PX[1])

    def test_packed_atlas_pivot_lands_on_foot_marker_in_godot_coords(self) -> None:
        sprite_png = _make_marked_sprite()
        with tempfile.TemporaryDirectory() as tmp:
            res = pack_animation_atlas(
                out_dir=Path(tmp),
                project_id="svhk_pivot",
                character_name="VN-029",
                base_png=sprite_png,
                cell_size=CELL_SIZE,
                pivot=PIVOT,
                clip_frames={"idle": [sprite_png]},
            )
            manifest = res["manifest"]
            frame_id = manifest["animations"]["idle"]["frames"][0]
            frame_meta = manifest["frames"][frame_id]

            self.assertEqual(manifest["meta"]["pivot"], {"x": 0.5, "y": 0.9375})
            self.assertEqual(manifest["meta"]["pivot_px"], {"x": 160, "y": 300})
            self.assertEqual(
                manifest["meta"]["godot"],
                {
                    "centered": True,
                    "offset": {"x": 0.0, "y": -140.0},
                },
            )
            self.assertEqual(frame_meta["pivot_px"], {"x": 160, "y": 300})

            atlas = Image.open(res["png_path"]).convert("RGBA")
            frame = frame_meta["frame"]
            cell = atlas.crop(
                (frame["x"], frame["y"], frame["x"] + frame["w"], frame["y"] + frame["h"])
            )

            # Godot Sprite2D/AnimatedSprite2D with centered=true:
            # dest_top_left = offset - frame_size / 2.
            cell_w = manifest["meta"]["cell"]["w"]
            cell_h = manifest["meta"]["cell"]["h"]
            pivot = frame_meta["pivot"]
            offset_x = cell_w * (0.5 - pivot["x"])
            offset_y = cell_h * (0.5 - pivot["y"])
            dest_left = offset_x - cell_w / 2
            dest_top = offset_y - cell_h / 2

            mx0, _my0, mx1, my1 = _marker_bbox(cell)
            foot_center_godot = (mx0 + mx1) / 2 + dest_left
            foot_bottom_godot = my1 + dest_top

            self.assertAlmostEqual(foot_center_godot, 0.0, delta=1.5)
            self.assertAlmostEqual(foot_bottom_godot, 0.0, delta=1.0)

            # The foot must sit directly above the pivot line, not clipped by it.
            self.assertEqual(_alpha_bbox(cell)[3], PIVOT_PX[1])


if __name__ == "__main__":
    unittest.main()

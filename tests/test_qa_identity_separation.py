"""P0-3 tests: separate technical QA from human identity signoff.

Defines four labeled synthetic 256x256 RGBA fixtures (no live data, no GPU):
1. ``same_hero_extreme_pose`` — same hero, extreme crouching/lunging pose, clean margin.
2. ``lookalike_wrong_hero`` — different hero palette, exact same silhouette, clean margin.
3. ``accessory_drift`` — same hero body/stance, altered signature accessories/headgear.
4. ``same_hero_clipped`` — same hero cropped against frame boundary.

Proves:
- ``silhouette_iou`` is strictly advisory (never a hard pass or hard fail).
- CPU technical QA NEVER grants human identity approval (even on a pixel-identical
  self-match with ``silhouette_iou == 1.0`` and ``embedding_similarity == 1.0``),
  both directly via ``evaluate_asset_qa`` and via ``POST /api/assets/{id}/qa``.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import io
from pathlib import Path
import tempfile
import unittest
from typing import Dict, List, Tuple

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app import create_app
from backend.qa_metrics import evaluate_asset_qa

TARGET_PX = 256
HERO_LOCKED_PALETTE = ["#2D5FA0", "#B43228", "#D9A441"]


@dataclass(frozen=True)
class QAFixtureCase:
    label: str
    same_identity: bool
    expected_technical_pass: bool
    png_bytes: bytes


def _png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _draw_standing_silhouette(
    *,
    armor: Tuple[int, int, int, int],
    sash: Tuple[int, int, int, int],
    accent: Tuple[int, int, int, int],
    skin: Tuple[int, int, int, int] = (232, 198, 170, 255),
    accessory_drift: bool = False,
    offset_xy: Tuple[int, int] = (0, 0),
) -> bytes:
    ox, oy = offset_xy
    im = Image.new("RGBA", (TARGET_PX, TARGET_PX), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)

    # Cape / sash behind torso
    d.rectangle((92 + ox, 84 + oy, 164 + ox, 188 + oy), fill=sash)
    # Torso armor
    d.rectangle((100 + ox, 84 + oy, 156 + ox, 158 + oy), fill=armor)
    # Head
    d.ellipse((106 + ox, 34 + oy, 150 + ox, 78 + oy), fill=skin)
    # Legs
    d.rectangle((104 + ox, 158 + oy, 124 + ox, 232 + oy), fill=armor)
    d.rectangle((132 + ox, 158 + oy, 152 + ox, 232 + oy), fill=armor)
    # Arms
    d.rectangle((80 + ox, 90 + oy, 100 + ox, 152 + oy), fill=armor)
    d.rectangle((156 + ox, 90 + oy, 176 + ox, 152 + oy), fill=armor)

    if accessory_drift:
        # Altered headgear (tall magenta/cyan horns) + replaced crest & weapon
        d.polygon([(104 + ox, 40 + oy), (90 + ox, 14 + oy), (118 + ox, 34 + oy)], fill=(210, 40, 190, 255))
        d.polygon([(152 + ox, 40 + oy), (166 + ox, 14 + oy), (138 + ox, 34 + oy)], fill=(210, 40, 190, 255))
        d.rectangle((112 + ox, 104 + oy, 144 + ox, 134 + oy), fill=(30, 210, 220, 255))
        d.rectangle((176 + ox, 60 + oy, 192 + ox, 160 + oy), fill=(210, 40, 190, 255))
    else:
        # Signature crest & weapon hilt
        d.rectangle((116 + ox, 22 + oy, 140 + ox, 36 + oy), fill=accent)
        d.rectangle((118 + ox, 108 + oy, 138 + ox, 126 + oy), fill=accent)
        d.rectangle((176 + ox, 72 + oy, 186 + ox, 156 + oy), fill=accent)
    return _png_bytes(im)


def _draw_extreme_lunging_pose() -> bytes:
    """Same hero palette in a wide horizontal lunging pose with clean margin."""
    im = Image.new("RGBA", (TARGET_PX, TARGET_PX), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    armor = (45, 95, 160, 255)
    sash = (180, 50, 40, 255)
    accent = (217, 164, 65, 255)
    skin = (232, 198, 170, 255)

    # Trailing cape stretched horizontally
    d.polygon([(24, 150), (140, 126), (132, 186), (34, 206)], fill=sash)
    # Leaning torso (low & wide)
    d.polygon([(98, 134), (178, 124), (170, 188), (94, 190)], fill=armor)
    # Extended front/back legs
    d.rectangle((48, 186, 108, 226), fill=armor)
    d.rectangle((146, 182, 206, 228), fill=armor)
    # Head leaning forward
    d.ellipse((150, 92, 194, 136), fill=skin)
    d.rectangle((160, 82, 184, 94), fill=accent)
    # Extended sword arm & blade (still inside margin)
    d.rectangle((176, 132, 226, 152), fill=armor)
    d.rectangle((216, 118, 236, 166), fill=accent)
    return _png_bytes(im)


def build_qa_fixtures() -> Tuple[bytes, Dict[str, QAFixtureCase]]:
    reference = _draw_standing_silhouette(
        armor=(45, 95, 160, 255),
        sash=(180, 50, 40, 255),
        accent=(217, 164, 65, 255),
    )
    cases = {
        "same_hero_extreme_pose": QAFixtureCase(
            label="same_hero_extreme_pose",
            same_identity=True,
            expected_technical_pass=True,
            png_bytes=_draw_extreme_lunging_pose(),
        ),
        "lookalike_wrong_hero": QAFixtureCase(
            label="lookalike_wrong_hero",
            same_identity=False,
            expected_technical_pass=True,
            png_bytes=_draw_standing_silhouette(
                # Deep violet + slate-emerald + bright silver: no green-spill trigger,
                # exact same silhouette, large RGB/palette drift from hero.
                armor=(150, 20, 155, 255),
                sash=(15, 15, 20, 255),
                accent=(10, 235, 240, 255),
                skin=(185, 210, 245, 255),
            ),
        ),
        "accessory_drift": QAFixtureCase(
            label="accessory_drift",
            same_identity=False,
            expected_technical_pass=True,
            png_bytes=_draw_standing_silhouette(
                armor=(45, 95, 160, 255),
                sash=(180, 50, 40, 255),
                accent=(217, 164, 65, 255),
                accessory_drift=True,
            ),
        ),
        "same_hero_clipped": QAFixtureCase(
            label="same_hero_clipped",
            same_identity=True,
            expected_technical_pass=False,
            png_bytes=_draw_standing_silhouette(
                armor=(45, 95, 160, 255),
                sash=(180, 50, 40, 255),
                accent=(217, 164, 65, 255),
                offset_xy=(-95, -18),
            ),
        ),
    }
    return reference, cases


class TestQAIdentitySeparation(unittest.TestCase):
    def setUp(self) -> None:
        self.reference_png, self.fixtures = build_qa_fixtures()

    def _assert_never_grants_human_identity_approval(self, res: Dict) -> None:
        self.assertIs(res["identity_approved"], False)
        self.assertIs(res["requires_human_identity_review"], True)
        signoff = res["identity_signoff"]
        self.assertEqual(signoff["status"], "pending_human_review")
        self.assertIs(signoff["approved"], False)
        self.assertIsNone(signoff["approved_by"])
        self.assertEqual(signoff["required_reviewer"], "human")
        diag = res["identity_diagnostics"]
        self.assertIs(diag["advisory_only"], True)
        self.assertIs(diag["silhouette_is_hard_pass"], False)
        self.assertEqual(res["technical_passed"], res["passed"])
        self.assertEqual(res["technical_issues"], res["issues"])

    def test_four_labeled_fixtures_at_target_resolution(self) -> None:
        self.assertEqual(
            set(self.fixtures.keys()),
            {
                "same_hero_extreme_pose",
                "lookalike_wrong_hero",
                "accessory_drift",
                "same_hero_clipped",
            },
        )

        # 1. same_hero_extreme_pose: low silhouette_iou must NOT fail technical QA
        pose = evaluate_asset_qa(
            self.fixtures["same_hero_extreme_pose"].png_bytes,
            reference_png=self.reference_png,
        )
        self._assert_never_grants_human_identity_approval(pose)
        self.assertTrue(pose["technical_passed"])
        self.assertFalse(pose["touches_edge"])
        self.assertLess(pose["silhouette_iou"], 0.55)
        self.assertTrue(pose["identity_diagnostics"]["advisory_notes"])

        # 2. lookalike_wrong_hero: high silhouette_iou must NOT hard-pass identity
        lookalike = evaluate_asset_qa(
            self.fixtures["lookalike_wrong_hero"].png_bytes,
            reference_png=self.reference_png,
        )
        self._assert_never_grants_human_identity_approval(lookalike)
        self.assertTrue(lookalike["technical_passed"])
        self.assertGreaterEqual(lookalike["silhouette_iou"], 0.90)
        self.assertGreater(lookalike["reference_rgb_diff"], 40.0)
        self.assertLess(lookalike["embedding_similarity"], 0.92)
        lookalike_locked = evaluate_asset_qa(
            self.fixtures["lookalike_wrong_hero"].png_bytes,
            reference_png=self.reference_png,
            locked_palette_hex=HERO_LOCKED_PALETTE,
        )
        self._assert_never_grants_human_identity_approval(lookalike_locked)
        self.assertGreater(lookalike_locked["palette_distance"], 85.0)
        self.assertFalse(lookalike_locked["technical_passed"])

        # 3. accessory_drift: technical QA passes, identity still pending human review
        drift = evaluate_asset_qa(
            self.fixtures["accessory_drift"].png_bytes,
            reference_png=self.reference_png,
        )
        self._assert_never_grants_human_identity_approval(drift)
        self.assertTrue(drift["technical_passed"])
        self.assertGreater(drift["reference_rgb_diff"], 0.0)

        # 4. same_hero_clipped: technical QA fails edge touch, identity still unapproved
        clipped = evaluate_asset_qa(
            self.fixtures["same_hero_clipped"].png_bytes,
            reference_png=self.reference_png,
        )
        self._assert_never_grants_human_identity_approval(clipped)
        self.assertTrue(clipped["touches_edge"])
        self.assertFalse(clipped["technical_passed"])
        self.assertFalse(clipped["passed"])
        self.assertGreaterEqual(len(clipped["technical_issues"]), 1)

    def test_pixel_identical_self_match_never_grants_human_identity_approval(self) -> None:
        res = evaluate_asset_qa(
            self.reference_png,
            reference_png=self.reference_png,
            locked_palette_hex=HERO_LOCKED_PALETTE,
        )
        self.assertTrue(res["technical_passed"])
        self.assertEqual(res["silhouette_iou"], 1.0)
        self.assertEqual(res["embedding_similarity"], 1.0)
        self._assert_never_grants_human_identity_approval(res)

    def test_api_qa_endpoint_never_grants_identity_approval_for_all_fixtures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(data_dir=Path(tmp))
            with TestClient(app) as client:
                r_proj = client.post(
                    "/api/projects",
                    json={
                        "project_id": "proj_qa",
                        "name": "QA Separation",
                        "style_guide_id": "sg_qa",
                        "cell_size": TARGET_PX,
                        "fps": 12,
                    },
                )
                self.assertEqual(r_proj.status_code, 201)

                r_ref = client.post(
                    "/api/projects/proj_qa/assets/import",
                    json={
                        "kind": "concept",
                        "character_id": "HERO_FIXTURE",
                        "image_b64": base64.b64encode(self.reference_png).decode("ascii"),
                        "prompt_raw": "synthetic reference",
                    },
                )
                self.assertEqual(r_ref.status_code, 201)
                ref_id = r_ref.json()["asset_id"]

                all_cases: List[QAFixtureCase] = list(self.fixtures.values()) + [
                    QAFixtureCase(
                        label="pixel_identical_self",
                        same_identity=True,
                        expected_technical_pass=True,
                        png_bytes=self.reference_png,
                    )
                ]
                for case in all_cases:
                    with self.subTest(case=case.label):
                        r_imp = client.post(
                            "/api/projects/proj_qa/assets/import",
                            json={
                                "kind": "pose",
                                "character_id": "HERO_FIXTURE",
                                "image_b64": base64.b64encode(case.png_bytes).decode("ascii"),
                                "prompt_raw": case.label,
                            },
                        )
                        self.assertEqual(r_imp.status_code, 201)
                        aid = r_imp.json()["asset_id"]
                        r_qa = client.post(
                            f"/api/assets/{aid}/qa",
                            json={"reference_asset_id": ref_id},
                        )
                        self.assertEqual(r_qa.status_code, 200, r_qa.text)
                        body = r_qa.json()
                        self.assertEqual(body["technical_passed"], case.expected_technical_pass)
                        self._assert_never_grants_human_identity_approval(body)


if __name__ == "__main__":
    unittest.main()

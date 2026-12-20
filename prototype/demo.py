"""Single-command offline Phase 0 mock CLI demo: python -m prototype.demo OUTPUT_DIR."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

from PIL import Image

from prototype.core import AssetPipeline, ProductionProfile


def _assert_outside_mask_identical(
    original_path: Path,
    edited_path: Path,
    mask_box: tuple[int, int, int, int],
) -> None:
    orig = Image.open(original_path).convert("RGBA")
    edit = Image.open(edited_path).convert("RGBA")
    if orig.size != edit.size:
        raise AssertionError("Image sizes differ after masked edit")
    x0, y0, x1, y1 = mask_box
    orig_px = orig.load()
    edit_px = edit.load()
    for y in range(orig.height):
        for x in range(orig.width):
            if not (x0 <= x < x1 and y0 <= y < y1):
                if orig_px[x, y] != edit_px[x, y]:
                    raise AssertionError(f"Pixel outside mask changed at ({x}, {y})")


def run_demo(output_dir: Path) -> Dict[str, object]:
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory {output_dir} already exists and is not empty; refusing to overwrite."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    profiles: List[ProductionProfile] = [
        ProductionProfile(
            project_id="proj_cel",
            style_name="cartoon_cel_thick_outline",
            style_keywords="2D HD cartoon, thick outline, clean cel shading",
            target_engine="Godot 4",
            cell_size=256,
            fps=12,
            expected_roster_size=12,
            actions=("idle", "attack"),
        ),
        ProductionProfile(
            project_id="proj_chibi",
            style_name="chibi_soft_painterly",
            style_keywords="chibi 2-head ratio, soft painterly shading",
            target_engine="Unity",
            cell_size=128,
            fps=10,
            expected_roster_size=5,
            actions=("idle", "skill"),
        ),
    ]

    pipeline = AssetPipeline(workspace_dir=output_dir / "workspace")
    summary: Dict[str, object] = {
        "output_dir": str(output_dir),
        "profiles": [],
    }

    for idx, profile in enumerate(profiles, start=1):
        pipeline.register_profile(profile)
        export_dir = output_dir / "exports" / profile.project_id

        # 1. Draft from prompt
        master_draft = pipeline.create_draft_from_prompt(
            project_id=profile.project_id,
            prompt=f"hero character {idx}, neutral front pose",
            seed=100 + idx,
        )

        # 2. Verify draft export is blocked
        draft_export_blocked = False
        try:
            pipeline.export_sprite(master_draft.asset_id, export_dir, filename_prefix="should_fail")
        except ValueError:
            draft_export_blocked = True

        # 3. Verify pose from unapproved master is blocked
        unapproved_pose_blocked = False
        try:
            pipeline.generate_pose(
                master_asset_id=master_draft.asset_id,
                action=profile.actions[1],
                prompt="attack swing",
                seed=200 + idx,
            )
        except ValueError:
            unapproved_pose_blocked = True

        # 4. Approve Character Master (locks immutable rev + sha256)
        master_approved = pipeline.approve_asset(master_draft.asset_id)

        # 5. Masked edit (must keep pixels outside mask identical; master stays immutable)
        box_start = profile.cell_size // 4
        box_end = profile.cell_size // 2
        mask_box = (box_start, box_start, box_end, box_end)
        edited_draft = pipeline.edit_in_mask(
            source_asset_id=master_approved.asset_id,
            mask_box=mask_box,
            prompt="recolor chest emblem",
            seed=300 + idx,
        )
        _assert_outside_mask_identical(
            Path(master_approved.image_path),
            Path(edited_draft.image_path),
            mask_box,
        )

        # 6. Generate pose bound to immutable approved master (even after edit)
        pose_draft = pipeline.generate_pose(
            master_asset_id=master_approved.asset_id,
            action=profile.actions[1],
            prompt="dynamic strike pose",
            seed=400 + idx,
            prev_frame_id=edited_draft.asset_id,
        )
        assert pose_draft.master_rev == master_approved.master_rev
        assert pose_draft.master_sha256 == master_approved.master_sha256

        # 7. Approve pose separately and export PNG RGBA + manifest
        pose_approved = pipeline.approve_asset(pose_draft.asset_id)
        exported = pipeline.export_sprite(
            pose_approved.asset_id,
            export_dir=export_dir,
            filename_prefix=f"{profile.project_id}_{profile.actions[1]}_001",
        )

        summary["profiles"].append(
            {
                "project_id": profile.project_id,
                "style_name": profile.style_name,
                "target_engine": profile.target_engine,
                "cell_size": profile.cell_size,
                "expected_roster_size": profile.expected_roster_size,
                "draft_export_blocked": draft_export_blocked,
                "unapproved_pose_blocked": unapproved_pose_blocked,
                "master_id": master_approved.asset_id,
                "master_rev": master_approved.master_rev,
                "master_sha256": master_approved.master_sha256,
                "edit_id": edited_draft.asset_id,
                "pose_approved_id": pose_approved.asset_id,
                "exported_png": exported["png_path"],
                "exported_manifest": exported["manifest_path"],
            }
        )

    summary_path = output_dir / "demo_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: List[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        print("Usage: python -m prototype.demo OUTPUT_DIR", file=sys.stderr)
        return 2
    summary = run_demo(Path(args[0]))
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

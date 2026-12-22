"""Contract tests for CI workflow and dependency/model license documentation."""
from __future__ import annotations

from pathlib import Path
import re
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
CI_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
COVERAGERC_PATH = REPO_ROOT / ".coveragerc"
README_PATH = REPO_ROOT / "README.md"
THIRD_PARTY_PATH = REPO_ROOT / "docs" / "THIRD_PARTY.md"


class TestCIAndLicenseDocs(unittest.TestCase):
    def test_ci_workflow_covers_backend_frontend_coverage_and_windows_smoke(self) -> None:
        self.assertTrue(CI_PATH.is_file(), ".github/workflows/ci.yml missing")
        self.assertTrue(COVERAGERC_PATH.is_file(), ".coveragerc missing")
        cov_rc = COVERAGERC_PATH.read_text(encoding="utf-8")
        self.assertIn("relative_files = True", cov_rc)
        self.assertIn("workers/pilots/*", cov_rc)

        yml = CI_PATH.read_text(encoding="utf-8")
        # Backend tests + relative coverage artifact
        self.assertIn("backend-tests-coverage:", yml)
        self.assertIn("coverage run --rcfile=.coveragerc", yml)
        self.assertIn("backend-coverage.xml", yml)
        self.assertIn("<source>.</source>", yml)
        self.assertIn("actions/upload-artifact@v4", yml)
        # Frontend tests + relative LCOV coverage (repo-root base SF:frontend/...) + build
        self.assertIn("frontend-tests-build:", yml)
        self.assertIn("npm ci", yml)
        self.assertIn("frontend-coverage.lcov", yml)
        self.assertIn("path.relative(root,abs)", yml)
        self.assertIn("npm run build", yml)
        # Windows bootstrap smoke with temp dir, UTF-8 env & safe rerun
        self.assertIn("windows-bootstrap-smoke:", yml)
        self.assertIn("runs-on: windows-latest", yml)
        self.assertIn('PYTHONUTF8: "1"', yml)
        self.assertIn("assetloom.cmd -SmokeOnly", yml)
        self.assertIn("RUNNER_TEMP", yml)
        # Explicit browser E2E & pinned Godot 4.8 job that fails if any required check is skipped
        self.assertIn("browser-e2e-and-godot-smoke:", yml)
        self.assertIn('GODOT_VERSION: "4.8-stable"', yml)
        self.assertIn('ASSETLOOM_REQUIRE_BROWSER_E2E: "1"', yml)
        self.assertIn('ASSETLOOM_REQUIRE_GODOT_SMOKE: "1"', yml)
        self.assertIn("tests.test_godot_character_export", yml)
        self.assertIn("tests.test_browser_e2e", yml)
        self.assertIn("len(result.skipped) > 0", yml)

        readme = README_PATH.read_text(encoding="utf-8")
        self.assertIn("Phạm vi coverage Backend", readme)
        self.assertIn("Phạm vi coverage Frontend", readme)
        self.assertIn("PYTHONUTF8=1", readme)
        self.assertIn("iTXt", readme)

    def test_third_party_documents_dependencies_models_and_pending_project_license(self) -> None:
        self.assertTrue(THIRD_PARTY_PATH.is_file())
        doc = THIRD_PARTY_PATH.read_text(encoding="utf-8")
        self.assertIn("Owner decision pending", doc)
        # No unauthorized LICENSE file added to repo root
        self.assertFalse((REPO_ROOT / "LICENSE").exists())
        self.assertFalse((REPO_ROOT / "LICENSE.md").exists())
        # Key code dependencies & model weight licenses documented with sources
        for marker in (
            "fastapi",
            "pillow",
            "react",
            "konva",
            "zustand",
            "stable-diffusion-xl-base-1.0",
            "FLUX.1-schnell",
            "CreativeML Open RAIL++-M",
            "Apache-2.0",
            "ComfyUI",
        ):
            self.assertIn(marker, doc)

    def test_readme_doc_links_resolve_and_neutral_defaults_and_lock_documented(self) -> None:
        readme = README_PATH.read_text(encoding="utf-8")
        doc_links = re.findall(r"\((docs/[^)#]+\.md)\)", readme)
        self.assertGreaterEqual(len(doc_links), 3)
        for rel in doc_links:
            target = REPO_ROOT / rel
            self.assertTrue(target.is_file(), f"Broken doc link in README.md: {rel}")

        self.assertIn("mặc định tạo dự án trung tính", readme)
        self.assertIn("opt-in", readme)
        self.assertIn("khóa phiên bản xác định", readme)
        third_party = THIRD_PARTY_PATH.read_text(encoding="utf-8")
        self.assertIn("khóa phiên bản xác định", third_party)


if __name__ == "__main__":
    unittest.main()

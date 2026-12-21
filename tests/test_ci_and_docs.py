"""Contract tests for CI workflow and dependency/model license documentation."""
from __future__ import annotations

from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
CI_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
THIRD_PARTY_PATH = REPO_ROOT / "docs" / "THIRD_PARTY.md"


class TestCIAndLicenseDocs(unittest.TestCase):
    def test_ci_workflow_covers_backend_frontend_coverage_and_windows_smoke(self) -> None:
        self.assertTrue(CI_PATH.is_file(), ".github/workflows/ci.yml missing")
        yml = CI_PATH.read_text(encoding="utf-8")
        # Backend tests + coverage artifact
        self.assertIn("backend-tests-coverage:", yml)
        self.assertIn("coverage run", yml)
        self.assertIn("backend-coverage.xml", yml)
        self.assertIn("actions/upload-artifact@v4", yml)
        # Frontend tests + coverage + build
        self.assertIn("frontend-tests-build:", yml)
        self.assertIn("npm ci", yml)
        self.assertIn("frontend-coverage.lcov", yml)
        self.assertIn("npm run build", yml)
        # Windows bootstrap smoke with temp dir & safe rerun
        self.assertIn("windows-bootstrap-smoke:", yml)
        self.assertIn("runs-on: windows-latest", yml)
        self.assertIn("assetloom.cmd -SmokeOnly", yml)
        self.assertIn("RUNNER_TEMP", yml)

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


if __name__ == "__main__":
    unittest.main()

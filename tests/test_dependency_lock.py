"""Contract tests for deterministic Python runtime dependency locking."""
from __future__ import annotations

import importlib.metadata
from pathlib import Path
import re
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
REQ_PATH = REPO_ROOT / "requirements.txt"

PIN_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9][A-Za-z0-9._+-]*)$")
DIRECT_CORE = {"fastapi", "uvicorn", "pydantic", "pillow", "numpy", "httpx"}
FORBIDDEN_IN_CPU_CORE = {
    "torch",
    "torchvision",
    "torchaudio",
    "diffusers",
    "transformers",
    "accelerate",
    "scipy",
    "pywin32",
    "uvloop",
    "colorama",
}


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


class TestDependencyLock(unittest.TestCase):
    def _parse_pins(self) -> dict[str, str]:
        self.assertTrue(REQ_PATH.is_file(), "requirements.txt missing")
        pins: dict[str, str] = {}
        for lineno, raw in enumerate(REQ_PATH.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            m = PIN_RE.fullmatch(line)
            self.assertIsNotNone(m, f"Line {lineno} in requirements.txt is not strictly pinned with ==: {raw!r}")
            pkg = _norm(m.group(1))
            ver = m.group(2)
            self.assertNotIn(pkg, pins, f"Duplicate package pin in requirements.txt: {pkg}")
            pins[pkg] = ver
        return pins

    def test_all_requirements_are_strictly_pinned_cross_platform_cpu_core(self) -> None:
        pins = self._parse_pins()
        missing_core = DIRECT_CORE - set(pins)
        self.assertEqual(missing_core, set(), f"Missing core dependencies: {sorted(missing_core)}")

        forbidden = FORBIDDEN_IN_CPU_CORE & set(pins)
        self.assertEqual(forbidden, set(), f"Unexpected GPU/OS-only packages in CPU core lock: {sorted(forbidden)}")

        # Transitive closure of direct core packages must be pinned and satisfy installed constraints
        self.assertIn("opentelemetry-api", pins)
        self.assertIn("starlette", pins)
        self.assertIn("pydantic-core", pins)
        self.assertIn("httpcore", pins)

        # Ensure every pinned version matches the verified local runtime venv
        for pkg, pinned_ver in pins.items():
            try:
                installed_ver = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                self.fail(f"Pinned package {pkg}=={pinned_ver} is not installed in test environment")
            self.assertEqual(
                installed_ver,
                pinned_ver,
                f"Version mismatch for {pkg}: requirements.txt pins {pinned_ver}, venv has {installed_ver}",
            )


if __name__ == "__main__":
    unittest.main()

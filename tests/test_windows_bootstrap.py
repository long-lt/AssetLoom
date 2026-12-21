"""Contract and syntax tests for the Windows one-command bootstrap & launch script."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "assetloom-win.ps1"
CMD_PATH = REPO_ROOT / "assetloom.cmd"


class TestWindowsBootstrapScript(unittest.TestCase):
    def test_bootstrap_files_exist_and_enforce_safety_contracts(self) -> None:
        self.assertTrue(SCRIPT_PATH.is_file(), "scripts/assetloom-win.ps1 missing")
        self.assertTrue(CMD_PATH.is_file(), "assetloom.cmd missing")
        src = SCRIPT_PATH.read_text(encoding="utf-8")
        # Loopback default & guard
        self.assertIn('[string]$BindHost = "127.0.0.1"', src)
        self.assertIn("Refusing to bind non-loopback host", src)
        # Zero automatic model download policy
        self.assertIn('$env:HF_HUB_OFFLINE = "1"', src)
        self.assertIn('$env:TRANSFORMERS_OFFLINE = "1"', src)
        # Safe reruns & data reuse
        self.assertIn(".assetloom-req.sha256", src)
        self.assertIn("reused_existing_db", src)

    @unittest.skipUnless(sys.platform == "win32", "Windows PowerShell parser check")
    def test_powershell_syntax_and_non_loopback_rejection(self) -> None:
        ps = shutil.which("powershell") or shutil.which("pwsh")
        if not ps:
            self.skipTest("PowerShell executable not found")
        parse_cmd = (
            "$errs = $null; "
            f"[void][System.Management.Automation.Language.Parser]::ParseFile('{SCRIPT_PATH}', [ref]$null, [ref]$errs); "
            "if ($errs.Count -gt 0) { $errs | ForEach-Object { Write-Error $_.Message }; exit 1 }"
        )
        proc = subprocess.run([ps, "-NoProfile", "-Command", parse_cmd], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

        # Refuses non-loopback host without -AllowRemote
        reject = subprocess.run(
            [
                ps,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(SCRIPT_PATH),
                "-BindHost",
                "0.0.0.0",
                "-SmokeOnly",
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(reject.returncode, 0)
        self.assertIn("non-loopback", (reject.stderr + reject.stdout).lower())


if __name__ == "__main__":
    unittest.main()

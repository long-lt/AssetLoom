"""Contract and syntax tests for the Windows one-command bootstrap & launch script."""
from __future__ import annotations

from pathlib import Path
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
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
        self.assertIn(".assetloom-lock.sha256", src)
        self.assertIn("reused_existing_db", src)
        # Built-in .NET streaming SHA-256 (must not depend on Get-FileHash module autoloading)
        self.assertNotIn("Get-FileHash", src)
        self.assertIn("[System.Security.Cryptography.SHA256]::Create()", src)
        self.assertIn("[System.IO.File]::OpenRead(", src)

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

    @unittest.skipUnless(sys.platform == "win32", "Windows reused venv validation check")
    def test_broken_reused_venv_fails_clearly_without_deleting_data(self) -> None:
        import tempfile

        ps = shutil.which("powershell") or shutil.which("pwsh")
        if not ps:
            self.skipTest("PowerShell executable not found")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Use a deliberately long nested path (>120 chars) to exercise PowerShell 5.1 80-col error wrapping
            long_parent = root / "opencode_long_worktree_segment_alpha" / "nested_worktree_segment_beta_0123456789"
            data_dir = long_parent / "studio-data"
            data_dir.mkdir(parents=True)
            sentinel_db = data_dir / "assetloom.sqlite3"
            sentinel_note = data_dir / "sentinel.txt"
            sentinel_db.write_bytes(b"PREEXISTING_SQLITE_SENTINEL")
            sentinel_note.write_text("Dữ liệu dự án không được phép xóa", encoding="utf-8")

            def _normalize_ws(proc: subprocess.CompletedProcess[str]) -> str:
                return re.sub(r"\s+", " ", f"{proc.stderr} {proc.stdout}").strip().lower()

            # Case 1: Reused venv directory exists on a long path but is missing Scripts\python.exe
            empty_venv = long_parent / "broken-venv-missing-exe"
            empty_venv.mkdir(parents=True)
            res1 = subprocess.run(
                [
                    ps,
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(SCRIPT_PATH),
                    "-SmokeOnly",
                    "-SkipFrontend",
                    "-DataDir",
                    str(data_dir),
                    "-VenvDir",
                    str(empty_venv),
                    "-WorkerPort",
                    "19771",
                    "-BackendPort",
                    "19781",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res1.returncode, 0)
            combined1 = _normalize_ws(res1)
            self.assertIn("[assetloom_reused_venv_invalid]", combined1)
            self.assertIn("reused virtual environment", combined1)
            self.assertIn("no data", combined1)
            self.assertEqual(sentinel_db.read_bytes(), b"PREEXISTING_SQLITE_SENTINEL")
            self.assertEqual(sentinel_note.read_text(encoding="utf-8"), "Dữ liệu dự án không được phép xóa")

    @unittest.skipUnless(sys.platform == "win32", "Windows PowerShell SHA-256 helper check")
    def test_file_sha256_helper_uses_dotnet_streaming_and_survives_missing_get_filehash(self) -> None:
        ps = shutil.which("powershell") or shutil.which("pwsh")
        if not ps:
            self.skipTest("PowerShell executable not found")

        req_file = REPO_ROOT / "requirements.txt"
        lock_file = REPO_ROOT / "frontend" / "package-lock.json"
        expected_req = hashlib.sha256(req_file.read_bytes()).hexdigest()
        expected_lock = hashlib.sha256(lock_file.read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "space name sample.bin"
            sample.write_bytes(b"AssetLoom UTF-8 \xe1\xba\xbf streaming sha256 test\n" * 128)
            expected_sample = hashlib.sha256(sample.read_bytes()).hexdigest()

            # Load only Get-FileSha256 from scripts/assetloom-win.ps1 AST, shadow Get-FileHash
            # so any call to it would throw, and run with an isolated empty PSModulePath.
            ps_script = (
                "$ErrorActionPreference = 'Stop'; "
                "Set-StrictMode -Version Latest; "
                "function Get-FileHash { throw 'Get-FileHash cmdlet unavailable' }; "
                "$errs = $null; "
                f"$ast = [System.Management.Automation.Language.Parser]::ParseFile('{SCRIPT_PATH}', [ref]$null, [ref]$errs); "
                "if ($errs.Count -gt 0) { throw 'Parse error' }; "
                "$fn = $ast.Find({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Get-FileSha256' }, $true); "
                "if ($null -eq $fn) { throw 'Get-FileSha256 function not found' }; "
                "Invoke-Expression $fn.Extent.Text; "
                f"$h1 = Get-FileSha256 -Path '{req_file}'; "
                f"$h2 = Get-FileSha256 -Path '{lock_file}'; "
                f"$h3 = Get-FileSha256 -Path '{sample}'; "
                "Write-Output ($h1 + '|' + $h2 + '|' + $h3)"
            )
            env = dict(os.environ)
            env["PSModulePath"] = str(Path(tmp) / "empty-modules")
            proc = subprocess.run(
                [ps, "-NoProfile", "-Command", ps_script],
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            parts = proc.stdout.strip().splitlines()[-1].split("|")
            self.assertEqual(parts, [expected_req, expected_lock, expected_sample])
            # Verify lowercase 64-hex digest format and that file stream was disposed (file deletable)
            for digest in parts:
                self.assertRegex(digest, r"^[0-9a-f]{64}$")
            sample.unlink()
            self.assertFalse(sample.exists())

            # Case 2: Reused venv on a long path has a broken/corrupt Scripts\python.exe
            corrupt_venv = long_parent / "broken-venv-corrupt-exe"
            (corrupt_venv / "Scripts").mkdir(parents=True)
            (corrupt_venv / "Scripts" / "python.exe").write_bytes(b"NOT_A_VALID_PE_EXECUTABLE")
            res2 = subprocess.run(
                [
                    ps,
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(SCRIPT_PATH),
                    "-SmokeOnly",
                    "-SkipFrontend",
                    "-DataDir",
                    str(data_dir),
                    "-VenvDir",
                    str(corrupt_venv),
                    "-WorkerPort",
                    "19772",
                    "-BackendPort",
                    "19782",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res2.returncode, 0)
            combined2 = _normalize_ws(res2)
            self.assertIn("[assetloom_reused_venv_invalid]", combined2)
            self.assertIn("reused virtual environment", combined2)
            self.assertIn("no data", combined2)
            self.assertEqual(sentinel_db.read_bytes(), b"PREEXISTING_SQLITE_SENTINEL")
            self.assertEqual(sentinel_note.read_text(encoding="utf-8"), "Dữ liệu dự án không được phép xóa")

    @unittest.skipUnless(sys.platform == "win32", "Windows PowerShell SHA-256 helper check")
    def test_file_sha256_helper_uses_dotnet_streaming_and_survives_missing_get_filehash(self) -> None:
        ps = shutil.which("powershell") or shutil.which("pwsh")
        if not ps:
            self.skipTest("PowerShell executable not found")

        req_file = REPO_ROOT / "requirements.txt"
        lock_file = REPO_ROOT / "frontend" / "package-lock.json"
        expected_req = hashlib.sha256(req_file.read_bytes()).hexdigest()
        expected_lock = hashlib.sha256(lock_file.read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "space name sample.bin"
            sample.write_bytes(b"AssetLoom UTF-8 \xe1\xba\xbf streaming sha256 test\n" * 128)
            expected_sample = hashlib.sha256(sample.read_bytes()).hexdigest()

            # Load only Get-FileSha256 from scripts/assetloom-win.ps1 AST, shadow Get-FileHash
            # so any call to it would throw, and run with an isolated empty PSModulePath.
            ps_script = (
                "$ErrorActionPreference = 'Stop'; "
                "Set-StrictMode -Version Latest; "
                "function Get-FileHash { throw 'Get-FileHash cmdlet unavailable' }; "
                "$errs = $null; "
                f"$ast = [System.Management.Automation.Language.Parser]::ParseFile('{SCRIPT_PATH}', [ref]$null, [ref]$errs); "
                "if ($errs.Count -gt 0) { throw 'Parse error' }; "
                "$fn = $ast.Find({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Get-FileSha256' }, $true); "
                "if ($null -eq $fn) { throw 'Get-FileSha256 function not found' }; "
                "Invoke-Expression $fn.Extent.Text; "
                f"$h1 = Get-FileSha256 -Path '{req_file}'; "
                f"$h2 = Get-FileSha256 -Path '{lock_file}'; "
                f"$h3 = Get-FileSha256 -Path '{sample}'; "
                "Write-Output ($h1 + '|' + $h2 + '|' + $h3)"
            )
            env = dict(os.environ)
            env["PSModulePath"] = str(Path(tmp) / "empty-modules")
            proc = subprocess.run(
                [ps, "-NoProfile", "-Command", ps_script],
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            parts = proc.stdout.strip().splitlines()[-1].split("|")
            self.assertEqual(parts, [expected_req, expected_lock, expected_sample])
            # Verify lowercase 64-hex digest format and that file stream was disposed (file deletable)
            for digest in parts:
                self.assertRegex(digest, r"^[0-9a-f]{64}$")
            sample.unlink()
            self.assertFalse(sample.exists())


if __name__ == "__main__":
    unittest.main()

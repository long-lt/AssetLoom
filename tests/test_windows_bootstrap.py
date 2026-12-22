"""Contract and syntax tests for the Windows one-command bootstrap & launch script."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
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


def _parse_smoke_summary_json(stdout: str) -> dict:
    """Extract the final smoke summary JSON object even if log paths contain braces."""
    decoder = json.JSONDecoder()
    brace_positions = [idx for idx, ch in enumerate(stdout) if ch == "{"]
    fallback: dict | None = None
    for idx in reversed(brace_positions):
        try:
            obj, end = decoder.raw_decode(stdout, idx)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        trailing = stdout[end:].strip()
        if "backend_status" in obj and "worker_status" in obj and not trailing:
            return obj
        if "backend_status" in obj and "worker_status" in obj:
            return obj
        if fallback is None and not trailing:
            fallback = obj
    if fallback is not None:
        return fallback
    raise ValueError(f"Missing smoke JSON summary in:\n{stdout}")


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

    @unittest.skipUnless(sys.platform == "win32", "Windows smoke rerun persistence check")
    def test_smoke_rerun_retains_synthetic_sqlite_project_and_reuses_dependencies(self) -> None:
        ps = shutil.which("powershell") or shutil.which("pwsh")
        if not ps:
            self.skipTest("PowerShell executable not found")
        venv_dir = Path(sys.executable).resolve().parent.parent
        if not (venv_dir / "Scripts" / "python.exe").is_file():
            self.skipTest("Existing Windows virtualenv not found at sys.executable parent")

        from backend.storage import AssetLoomStore

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "synthetic-smoke-{braces}-data"
            env = dict(os.environ)
            env["NO_PROXY"] = "127.0.0.1,localhost"
            env["PYTHONUTF8"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"

            def _run_smoke(worker_port: str, backend_port: str) -> tuple[str, dict]:
                proc = subprocess.run(
                    [
                        ps,
                        "-NoProfile",
                        "-ExecutionPolicy",
                        "Bypass",
                        "-File",
                        str(SCRIPT_PATH),
                        "-SmokeOnly",
                        "-SkipFrontend",
                        "-SkipInstall",
                        "-DataDir",
                        str(data_dir),
                        "-VenvDir",
                        str(venv_dir),
                        "-WorkerPort",
                        worker_port,
                        "-BackendPort",
                        backend_port,
                        "-TimeoutSec",
                        "45",
                    ],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=90,
                )
                self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
                try:
                    summary = _parse_smoke_summary_json(proc.stdout)
                except ValueError as exc:
                    self.fail(str(exc))
                return proc.stdout, summary

            # Run 1: creates synthetic DB and reuses existing venv without pip install
            out1, sum1 = _run_smoke("19775", "19785")
            self.assertFalse(sum1["reused_existing_db"])
            self.assertTrue(sum1["no_auto_download_env"])
            self.assertEqual(sum1["worker_status"], "ok")
            self.assertEqual(sum1["backend_status"], "ok")
            self.assertTrue(sum1["backend_sees_worker"])
            self.assertIn("[Bootstrap] Reusing existing Python environment", out1)
            self.assertNotIn("Installing Python backend dependencies", out1)

            # Seed synthetic SQLite project row between runs (no real data)
            store = AssetLoomStore(data_dir)
            store.create_project(
                project_id="win_smoke_synthetic_01",
                name="Synthetic Rerun Check",
                style_guide_id="sg_win_smoke",
                cell_size=256,
                fps=12,
            )

            # Run 2: must reuse existing DB & venv and retain the synthetic project row
            out2, sum2 = _run_smoke("19776", "19786")
            self.assertTrue(sum2["reused_existing_db"])
            self.assertTrue(sum2["no_auto_download_env"])
            self.assertEqual(sum2["worker_status"], "ok")
            self.assertEqual(sum2["backend_status"], "ok")
            self.assertTrue(sum2["backend_sees_worker"])
            self.assertIn("[Bootstrap] Reusing existing Python environment", out2)
            self.assertNotIn("Installing Python backend dependencies", out2)

            reopened = AssetLoomStore(data_dir)
            retained = reopened.get_project("win_smoke_synthetic_01")
            self.assertEqual(retained["name"], "Synthetic Rerun Check")
            self.assertEqual(retained["style_guide_id"], "sg_win_smoke")
            self.assertEqual(retained["cell_size"], 256)
            self.assertEqual(retained["fps"], 12)

    def test_smoke_summary_parser_handles_braces_in_temp_path(self) -> None:
        noisy_stdout = (
            "[Bootstrap] DataDir: C:\\Temp\\run-{abc}\\nested-{1}{2}\\synthetic-smoke-data\n"
            "[Bootstrap] Reusing existing Python environment\n"
            "[Bootstrap] Health log: C:\\Temp\\{orphan-open-brace\\log.txt\n"
            "{\n"
            '  "worker_status": "ok",\n'
            '  "backend_status": "ok",\n'
            '  "backend_sees_worker": true,\n'
            '  "reused_existing_db": true,\n'
            '  "no_auto_download_env": true,\n'
            '  "data_dir": "C:\\\\Temp\\\\run-{abc}\\\\nested-{1}{2}\\\\synthetic-smoke-data"\n'
            "}\n"
        )
        parsed = _parse_smoke_summary_json(noisy_stdout)
        self.assertEqual(parsed["worker_status"], "ok")
        self.assertEqual(parsed["backend_status"], "ok")
        self.assertTrue(parsed["backend_sees_worker"])
        self.assertTrue(parsed["reused_existing_db"])
        self.assertIn("{abc}", parsed["data_dir"])
        self.assertIn("{1}{2}", parsed["data_dir"])

        # Also handle an earlier unrelated JSON-like snippet plus trailing whitespace
        with_earlier_json = (
            '[Log] {"ignored": true}\n'
            '[Path] C:\\Temp\\{unclosed\n'
            '{"worker_status": "ok", "backend_status": "ok", "marker": "final"}\n   '
        )
        self.assertEqual(_parse_smoke_summary_json(with_earlier_json)["marker"], "final")

        with self.assertRaises(ValueError):
            _parse_smoke_summary_json("no json summary here {broken")

    @unittest.skipUnless(sys.platform == "win32", "Windows bounded child cleanup check")
    def test_stop_process_tree_terminates_owned_child_with_bounded_wait(self) -> None:
        ps = shutil.which("powershell") or shutil.which("pwsh")
        if not ps:
            self.skipTest("PowerShell executable not found")
        ps_script = (
            "$ErrorActionPreference = 'Stop'; "
            "Set-StrictMode -Version Latest; "
            "$errs = $null; "
            f"$ast = [System.Management.Automation.Language.Parser]::ParseFile('{SCRIPT_PATH}', [ref]$null, [ref]$errs); "
            "if ($errs.Count -gt 0) { throw 'Parse error' }; "
            "$fn = $ast.Find({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Stop-ProcessTree' }, $true); "
            "if ($null -eq $fn) { throw 'Stop-ProcessTree function not found' }; "
            "Invoke-Expression $fn.Extent.Text; "
            f"$child = Start-Process -FilePath '{sys.executable}' -ArgumentList @('-c','import time; time.sleep(30)') -PassThru -WindowStyle Hidden; "
            "$sw = [System.Diagnostics.Stopwatch]::StartNew(); "
            "Stop-ProcessTree -Proc $child -WaitMs 2000; "
            "$sw.Stop(); "
            "if (-not $child.HasExited) { throw 'Owned child did not exit' }; "
            "if ($sw.Elapsed.TotalSeconds -gt 5) { throw ('Cleanup exceeded bound: ' + $sw.Elapsed.TotalSeconds) }; "
            "Write-Output ('CLEANUP_OK_MS=' + [int]$sw.ElapsedMilliseconds)"
        )
        proc = subprocess.run([ps, "-NoProfile", "-Command", ps_script], capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("CLEANUP_OK_MS=", proc.stdout)


if __name__ == "__main__":
    unittest.main()

"""P1 browser E2E tests using headless Chrome/Edge CDP against an isolated temp server.

Verifies:
1. Legacy jobs, bounded paging (20/page), cancel, safe idempotent retry (zero duplicate
   enqueue), and real EventSource SSE disconnect + reconnect refresh.
2. Full browser create project (neutral P2 defaults) -> import PNG -> approve master ->
   export PNG+JSON -> Godot 4 character bundle export & import smoke (real Godot 4.8 when
   ASSETLOOM_GODOT_BIN is set; never fabricates editor signoff otherwise).
"""
from __future__ import annotations

import asyncio
import base64
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
import unittest
from urllib.request import urlopen

from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw
import uvicorn

from backend.app import create_app
from backend.phase4_6 import export_godot_character_bundle, run_godot_import_smoke
from backend.storage import AssetLoomStore, sha256_bytes

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER_PATH = REPO_ROOT / "frontend" / "tests" / "browser_e2e_runner.mjs"


def _require_browser_e2e() -> bool:
    return os.environ.get("ASSETLOOM_REQUIRE_BROWSER_E2E", "").strip() == "1"


def _find_browser_candidates() -> list[str]:
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(raw: str | None) -> None:
        if not raw:
            return
        p = Path(raw)
        if not p.is_file():
            return
        norm = str(p.resolve()).lower()
        if norm not in seen:
            seen.add(norm)
            candidates.append(str(p))

    env_bin = os.environ.get("ASSETLOOM_BROWSER_BIN", "").strip()
    if env_bin:
        _add(env_bin)
        if env_bin and not candidates:
            raise AssertionError(f"ASSETLOOM_BROWSER_BIN does not exist: {env_bin}")
        return candidates

    for candidate in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ):
        _add(candidate)
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        _add(shutil.which(name))
    return candidates


def _make_hero_png(color=(45, 95, 160, 255), size=128) -> bytes:
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse((44, 16, 84, 52), fill=(232, 198, 170, 255))
    d.rectangle((40, 52, 88, 96), fill=color)
    d.rectangle((44, 96, 58, 118), fill=color)
    d.rectangle((70, 96, 84, 118), fill=color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _build_frontend_dist(target_dir: Path) -> Path:
    frontend_dir = REPO_ROOT / "frontend"
    node_modules_src = frontend_dir / "node_modules"
    if not node_modules_src.is_dir():
        main_nm = REPO_ROOT.parent.parent.parent / "frontend" / "node_modules"
        if main_nm.is_dir():
            node_modules_src = main_nm
    if not node_modules_src.is_dir():
        msg = "frontend/node_modules not available for isolated browser E2E build"
        if _require_browser_e2e():
            raise AssertionError(msg)
        raise unittest.SkipTest(msg)

    if os.name == "nt":
        subprocess.run(
            ["robocopy", str(frontend_dir), str(target_dir), "/E", "/XD", "node_modules", "dist", "/NFL", "/NDL", "/NJH", "/NJS", "/nc", "/ns", "/np"],
            check=False,
            capture_output=True,
        )
        subprocess.run(
            ["robocopy", str(node_modules_src), str(target_dir / "node_modules"), "/E", "/NFL", "/NDL", "/NJH", "/NJS", "/nc", "/ns", "/np"],
            check=False,
            capture_output=True,
        )
    else:
        shutil.copytree(frontend_dir, target_dir, dirs_exist_ok=True, ignore=shutil.ignore_patterns("node_modules", "dist"))
        os.symlink(node_modules_src, target_dir / "node_modules")

    proc = subprocess.run(
        ["npm", "run", "build"],
        cwd=str(target_dir),
        capture_output=True,
        text=True,
        shell=(os.name == "nt"),
        timeout=90,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Frontend build failed:\n{proc.stdout}\n{proc.stderr}")
    return target_dir / "dist"


class _StubWorkerServer:
    def __init__(self, output_png_b64: str) -> None:
        self.output_png_b64 = output_png_b64
        self.gate = threading.Event()
        self.gate.set()
        self.calls: list[str] = []
        self._lock = threading.Lock()
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    body = json.dumps({"status": "ok"}).encode("utf-8")
                    self.send_response(200)
                else:
                    body = json.dumps({"error": f"Unknown GET path: {self.path}"}).encode("utf-8")
                    self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                parent.gate.wait(timeout=15.0)
                with parent._lock:
                    parent.calls.append(self.path)
                body = json.dumps(
                    {
                        "image_b64": parent.output_png_b64,
                        "seed": 77,
                        "provider": "e2e_stub_worker",
                        "model": "stub_v1",
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.gate.set()
        self.server.shutdown()
        self.server.server_close()


class _UvicornThread:
    def __init__(self, app) -> None:
        config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
        self.server = uvicorn.Server(config)
        self.server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._thread = threading.Thread(target=self.server.run, daemon=True)
        self.url = ""

    def start(self) -> None:
        self._thread.start()
        deadline = time.time() + 10.0
        while time.time() < deadline:
            if self.server.started and self.server.servers:
                sock = self.server.servers[0].sockets[0]
                port = sock.getsockname()[1]
                self.url = f"http://127.0.0.1:{port}"
                return
            time.sleep(0.05)
        raise RuntimeError("Uvicorn test server failed to start")

    def stop(self) -> None:
        self.server.should_exit = True
        self._thread.join(timeout=5.0)


class TestBrowserE2E(unittest.TestCase):
    _dist_tmp: tempfile.TemporaryDirectory[str] | None = None
    _dist_dir: Path | None = None
    _browser_candidates: list[str] = []

    @classmethod
    def setUpClass(cls) -> None:
        cls._browser_candidates = _find_browser_candidates()
        if not cls._browser_candidates:
            msg = "No headless Chrome/Edge browser installed"
            if _require_browser_e2e():
                raise AssertionError(msg)
            raise unittest.SkipTest(msg)
        if not shutil.which("node"):
            msg = "Node.js not available for CDP runner"
            if _require_browser_e2e():
                raise AssertionError(msg)
            raise unittest.SkipTest(msg)
        cls._dist_tmp = tempfile.TemporaryDirectory(prefix="assetloom-e2e-fe-")
        cls._dist_dir = _build_frontend_dist(Path(cls._dist_tmp.name))

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._dist_tmp is not None:
            cls._dist_tmp.cleanup()

    def _run_cdp(self, scenario: str, cfg: dict) -> dict:
        proc = subprocess.run(
            ["node", str(RUNNER_PATH), scenario, json.dumps(cfg)],
            capture_output=True,
            text=True,
            timeout=90,
            encoding="utf-8",
        )
        if proc.returncode != 0:
            self.fail(f"Browser E2E ({scenario}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        for line in proc.stdout.splitlines():
            if line.startswith("E2E_RESULT:"):
                return json.loads(line[len("E2E_RESULT:"):])
        self.fail(f"Missing E2E_RESULT in:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        raise AssertionError("unreachable")

    def _attach_e2e_sse_control(self, app, worker: _StubWorkerServer, project_id: str) -> None:
        # Remove original /api/events route only in the test app so we can simulate
        # a genuine EventSource drop + temporary 503 + reconnect without touching backend/app.py.
        orig_route = next(r for r in app.routes if getattr(r, "path", None) == "/api/events")
        app.routes.remove(orig_route)
        sse_state = {"offline": False, "drop_events": []}
        store: AssetLoomStore = app.state.store
        broker = app.state.broker

        @app.get("/api/events")
        async def controllable_sse(request: Request, last_event_id: str | None = None):
            if sse_state["offline"]:
                return JSONResponse(status_code=503, content={"detail": "Simulated SSE outage"})
            drop_ev = asyncio.Event()
            sse_state["drop_events"].append(drop_ev)
            orig_resp = await orig_route.endpoint(request, last_event_id=last_event_id)

            async def wrapped_stream():
                it = orig_resp.body_iterator.__aiter__()
                while not drop_ev.is_set():
                    get_next = asyncio.create_task(it.__anext__())
                    wait_drop = asyncio.create_task(drop_ev.wait())
                    done, pending = await asyncio.wait(
                        {get_next, wait_drop},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for p in pending:
                        p.cancel()
                    if wait_drop in done:
                        break
                    try:
                        yield get_next.result()
                    except StopAsyncIteration:
                        break

            return StreamingResponse(wrapped_stream(), media_type="text/event-stream")

        @app.post("/__e2e/release-worker")
        def release_worker():
            worker.gate.set()
            return {"released": True}

        @app.post("/__e2e/sse-drop")
        async def sse_drop():
            sse_state["offline"] = True
            for ev in sse_state["drop_events"]:
                ev.set()
            sse_state["drop_events"].clear()
            return {"dropped": True}

        @app.post("/__e2e/sse-resume")
        def sse_resume():
            sse_state["offline"] = False
            return {"resumed": True}

        @app.post("/__e2e/publish-missed-job")
        def publish_missed_job():
            missed = store.create_job(project_id, "concept", {"prompt": "missed during sse drop", "seed": 321})
            store.update_job(missed["job_id"], status="succeeded")
            broker.publish("job_updated", store.get_job(missed["job_id"]))
            return missed

    def test_browser_legacy_jobs_paging_cancel_retry_and_sse_reconnect(self) -> None:
        hero_png = _make_hero_png(size=64)
        hero_b64 = base64.b64encode(hero_png).decode("ascii")
        mask_png = _make_hero_png(color=(255, 255, 255, 255), size=64)
        mask_b64 = base64.b64encode(mask_png).decode("ascii")
        mask_hash = sha256_bytes(mask_png)

        worker = _StubWorkerServer(hero_b64)
        worker.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                data_dir = Path(tmp) / "data"
                app = create_app(data_dir=data_dir, gpu_worker_url=worker.url)
                store: AssetLoomStore = app.state.store
                proj_id = "proj_e2e_jobs"
                store.create_project(
                    project_id=proj_id,
                    name="E2E Jobs",
                    style_guide_id="cel_shading",
                    cell_size=256,
                    fps=12,
                )
                src_asset = store.create_asset_version(
                    project_id=proj_id,
                    kind="concept",
                    png_bytes=hero_png,
                    prompt_raw="base",
                    prompt_sent="base",
                    seed=1,
                    provider="imported_file",
                    model="local_png",
                )

                # Insert 1 legacy failed inpaint job (oldest) + 24 regular jobs = 25 total
                legacy_id = "job_legacy_inline_mask"
                legacy_payload = json.dumps(
                    {
                        "job_type": "inpaint",
                        "prompt": "legacy inpaint fix",
                        "source_asset_id": src_asset["asset_id"],
                        "mask_box": [12, 12, 48, 48],
                        "mask_b64": mask_b64,
                        "seed": 5,
                    }
                )
                with closing(sqlite3.connect(store.db_path)) as conn:
                    conn.execute(
                        """
                        INSERT INTO jobs (
                            job_id, project_id, character_id, job_type, status, payload_json,
                            result_asset_id, error_message, retry_of_job_id, retried_to_job_id,
                            created_at, updated_at
                        ) VALUES (?, ?, NULL, 'inpaint', 'failed', ?, NULL, 'legacy inline mask failure', NULL, NULL, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
                        """,
                        (legacy_id, proj_id, legacy_payload),
                    )
                    conn.commit()
                for i in range(24):
                    j = store.create_job(proj_id, "concept", {"prompt": f"seed job {i}", "seed": i})
                    store.update_job(j["job_id"], status="succeeded")

                self._attach_e2e_sse_control(app, worker, proj_id)
                worker.gate.clear()
                executor_busy = threading.Event()
                for route in app.routes:
                    if getattr(route, "path", None) == "/api/projects/{project_id}/jobs":
                        cells = route.endpoint.__closure__ or ()
                        for c in cells:
                            val = c.cell_contents
                            if hasattr(val, "submit") and hasattr(val, "_max_workers"):
                                val.submit(lambda: worker.gate.wait(timeout=15.0))
                                executor_busy.set()
                                break
                self.assertTrue(executor_busy.is_set(), "Could not hold job_executor for queued cancel test")

                app.mount("/", StaticFiles(directory=str(self._dist_dir), html=True), name="static")
                server = _UvicornThread(app)
                server.start()
                try:
                    res = self._run_cdp(
                        "jobs_flow",
                        {
                            "browserCandidates": self._browser_candidates,
                            "url": server.url,
                            "projectId": proj_id,
                            "legacyJobId": legacy_id,
                        },
                    )
                    self.assertEqual(res["consoleErrors"], [], msg=f"Unexpected JS errors: {res['consoleErrors']}")

                    # Confirm zero duplicate retries in SQLite and legacy inline mask was slimmed to blob hash
                    with closing(sqlite3.connect(store.db_path)) as conn:
                        c_retries = conn.execute(
                            "SELECT COUNT(*) FROM jobs WHERE retry_of_job_id = ?",
                            (res["cancelledJobId"],),
                        ).fetchone()[0]
                        l_retries = conn.execute(
                            "SELECT COUNT(*) FROM jobs WHERE retry_of_job_id = ?",
                            (legacy_id,),
                        ).fetchone()[0]
                    self.assertEqual(c_retries, 1)
                    self.assertEqual(l_retries, 1)
                    legacy_retry = store.get_job(res["legacyRetryId"])
                    self.assertNotIn("mask_b64", legacy_retry["payload"])
                    self.assertEqual(legacy_retry["payload"]["mask_blob_hash"], mask_hash)
                    self.assertEqual(legacy_retry["status"], "succeeded")
                    self.assertEqual(store.get_job(res["missedJobId"])["status"], "succeeded")
                finally:
                    server.stop()
        finally:
            worker.stop()

    def test_browser_create_approve_export_and_godot_import(self) -> None:
        hero_png = _make_hero_png(color=(45, 95, 160, 255), size=128)
        worker = _StubWorkerServer(base64.b64encode(hero_png).decode("ascii"))
        worker.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                png_path = tmp_path / "hero_e2e.png"
                png_path.write_bytes(hero_png)
                app = create_app(data_dir=tmp_path / "data", gpu_worker_url=worker.url)
                app.mount("/", StaticFiles(directory=str(self._dist_dir), html=True), name="static")
                server = _UvicornThread(app)
                server.start()
                try:
                    res = self._run_cdp(
                        "create_approve_export_flow",
                        {
                            "browserCandidates": self._browser_candidates,
                            "url": server.url,
                            "projectId": "proj_e2e_godot",
                            "projectName": "Godot E2E Hero",
                            "pngPath": str(png_path),
                        },
                    )
                    self.assertEqual(res["consoleErrors"], [], msg=f"Unexpected JS errors: {res['consoleErrors']}")
                    self.assertEqual(res["defaults"]["defaultStyle"], "cel_shading")
                    self.assertEqual(res["defaults"]["defaultEngine"], "Godot 4")
                    self.assertEqual(len(res["approvedAssets"]), 1)
                    self.assertEqual(len(res["exports"]), 1)

                    exp = res["exports"][0]
                    with urlopen(f"{server.url}{exp['png_url']}") as png_resp:
                        self.assertEqual(png_resp.status, 200)
                        exported_png = png_resp.read()
                    with Image.open(io.BytesIO(exported_png)) as im:
                        self.assertEqual(im.mode, "RGBA")
                        self.assertEqual(im.getchannel("A").getextrema()[0], 0)
                    with urlopen(f"{server.url}{exp['manifest_url']}") as man_resp:
                        self.assertEqual(man_resp.status, 200)
                        manifest = json.loads(man_resp.read().decode("utf-8"))
                    self.assertEqual(manifest["project_id"], "proj_e2e_godot")
                    self.assertEqual(manifest["status"], "approved")

                    # Export approved master to Godot 4 bundle and verify import smoke
                    bundle = export_godot_character_bundle(
                        out_dir=tmp_path / "godot_exports",
                        project_id="proj_e2e_godot",
                        character_name="HeroE2E",
                        base_png=exported_png,
                        cell_size=256,
                        pivot=(0.5, 0.9375),
                        fps=12,
                    )
                    smoke = run_godot_import_smoke(Path(bundle["bundle_dir"]))
                    self.assertTrue(smoke["static_bundle_valid"])
                    self.assertTrue(smoke["has_transparent_alpha"])
                    if smoke["godot_binary_found"]:
                        self.assertTrue(smoke["godot_editor_verified"], msg=str(smoke))
                        self.assertTrue(smoke["atlas_imported_file_exists"])
                        self.assertEqual(smoke["import_exit_code"], 0)
                        self.assertEqual(smoke["verify_exit_code"], 0)
                        self.assertTrue(bool(smoke["godot_version"]))
                        self.assertTrue(smoke["evidence"]["alpha_detected"])
                        self.assertTrue(smoke["evidence"]["centered"])
                        self.assertEqual(smoke["evidence"]["offset"], [0.0, -112.0])
                        self.assertTrue(smoke["evidence"]["clips"]["idle"]["playback_verified"])
                    else:
                        self.assertFalse(smoke["godot_editor_verified"])
                finally:
                    server.stop()
        finally:
            worker.stop()


if __name__ == "__main__":
    unittest.main()

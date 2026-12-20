"""Loopback-only offline Phase 0 Web Pilot server for AssetLoom.

Uses Python stdlib http.server + prototype.core.AssetPipeline (Pillow RGBA mock).
- Binds strictly to loopback (127.0.0.1 / localhost).
- No CORS headers.
- Enforces Origin check on all write (POST) requests.
- Never accepts filesystem paths from HTTP requests; uses server-issued IDs only.
"""

from __future__ import annotations

import argparse
import json
import re
import socket
import sys
import tempfile
import threading
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from prototype.core import AssetPipeline, ProductionProfile
from prototype.hardware_advisor import (
    HardwareProfile,
    SUPPORTED_STYLES,
    probe_hardware,
    recommend_models,
    style_from_profile_id,
)
from prototype.real_draft import RealDraft, load_courier_draft

DEFAULT_PORT = 18761
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,96}$")
STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


def default_profiles() -> List[ProductionProfile]:
    return [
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


class PilotWebState:
    """Thread-safe wrapper around AssetPipeline for the Phase 0 web pilot."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.pipeline = AssetPipeline(workspace_dir=self.data_dir / "workspace")
        for prof in default_profiles():
            self.pipeline.register_profile(prof)
        self.exports: Dict[str, Dict[str, object]] = {}
        self._export_seq = 0

    def next_export_id(self, project_id: str) -> str:
        self._export_seq += 1
        return f"exp_{project_id}_{self._export_seq:03d}"

    def list_assets_for_project(self, project_id: str) -> List[Dict[str, object]]:
        items = []
        for asset in self.pipeline.assets.values():
            if asset.project_id == project_id:
                d = asdict(asset)
                d.pop("image_path", None)  # never expose server filesystem paths
                items.append(d)
        return items

    def list_exports_for_project(self, project_id: str) -> List[Dict[str, object]]:
        out = []
        for exp_id, rec in self.exports.items():
            if rec["project_id"] == project_id:
                out.append(
                    {
                        "export_id": exp_id,
                        "asset_id": rec["asset_id"],
                        "png_url": f"/api/exports/{exp_id}/png",
                        "manifest_url": f"/api/exports/{exp_id}/manifest",
                        "manifest": rec["manifest"],
                    }
                )
        return out


class AssetLoomHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = sys.platform != "win32"

    def server_bind(self) -> None:
        if sys.platform == "win32":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def __init__(self, server_address: Tuple[str, int], data_dir: Path, real_draft: Optional[RealDraft] = None) -> None:
        host, _ = server_address
        if host not in LOOPBACK_HOSTS:
            raise ValueError(f"Refusing to bind non-loopback host: {host!r}")
        self.real_draft = real_draft
        self.pilot_state = PilotWebState(data_dir=data_dir)
        self._hw_lock = threading.Lock()
        self._hardware_profile: Optional[HardwareProfile] = None
        super().__init__(server_address, PilotRequestHandler)

    def get_hardware_profile(self, refresh: bool = False) -> HardwareProfile:
        with self._hw_lock:
            if refresh or self._hardware_profile is None:
                self._hardware_profile = probe_hardware(work_dir=self.pilot_state.data_dir)
            return self._hardware_profile

    def allowed_origins(self) -> set[str]:
        port = self.server_address[1]
        return {
            f"http://127.0.0.1:{port}",
            f"http://localhost:{port}",
        }


class PilotRequestHandler(BaseHTTPRequestHandler):
    server: AssetLoomHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: object) -> None:
        # Keep stdout/stderr clean during tests; no external logging.
        return

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: Dict[str, object]) -> None:
        body = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _read_json_body(self) -> Dict[str, object]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 1_048_576:
            raise ValueError("Invalid request body length")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _check_origin_for_write(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin or origin not in self.server.allowed_origins():
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "Forbidden: missing or non-loopback Origin header"},
            )
            return False
        return True

    def _validate_id(self, value: object, field_name: str) -> str:
        if not isinstance(value, str) or not SAFE_ID_RE.match(value):
            raise ValueError(f"Invalid {field_name}")
        return value

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            html = STATIC_INDEX_PATH.read_bytes()
            self._send_bytes(HTTPStatus.OK, html, "text/html; charset=utf-8")
            return

        if path in {"/api/real-draft", "/api/real-draft.png"}:
            port = self.server.server_address[1]
            if self.headers.get("Host") not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Expected a loopback Host"})
                return
            draft = self.server.real_draft
            if draft is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "No verified GPU draft"})
            elif path.endswith(".png"):
                self._send_bytes(HTTPStatus.OK, draft.png, "image/png")
            else:
                self._send_json(HTTPStatus.OK, draft.metadata)
            return

        if path == "/api/hardware-recommendation":
            port = self.server.server_address[1]
            if self.headers.get("Host") not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Expected a loopback Host"})
                return
            qs = parse_qs(parsed.query)
            req_style = qs.get("style", [None])[0]
            if req_style is None:
                req_pid = qs.get("project_id", [""])[0]
                req_style = style_from_profile_id(req_pid) if req_pid else "cel_shading"
            if req_style not in SUPPORTED_STYLES:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": f"Unsupported style: {req_style}"},
                )
                return
            refresh = qs.get("refresh", ["0"])[0] in {"1", "true", "yes"}
            hw = self.server.get_hardware_profile(refresh=refresh)
            self._send_json(HTTPStatus.OK, recommend_models(hw, style=req_style))
            return

        if path == "/api/state":
            qs = parse_qs(parsed.query)
            st = self.server.pilot_state
            with st.lock:
                profile_ids = list(st.pipeline.profiles.keys())
                req_pid = qs.get("project_id", [profile_ids[0]])[0]
                if req_pid not in st.pipeline.profiles:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown project_id: {req_pid}"})
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "project_id": req_pid,
                        "profiles": [asdict(p) for p in st.pipeline.profiles.values()],
                        "assets": st.list_assets_for_project(req_pid),
                        "exports": st.list_exports_for_project(req_pid),
                    },
                )
            return

        if path.startswith("/api/assets/") and path.endswith("/image"):
            parts = path.strip("/").split("/")
            if len(parts) != 4:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            asset_id = parts[2]
            if not SAFE_ID_RE.match(asset_id):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid asset_id"})
                return
            st = self.server.pilot_state
            with st.lock:
                asset = st.pipeline.assets.get(asset_id)
                if not asset:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Asset not found"})
                    return
                img_bytes = Path(asset.image_path).read_bytes()
            self._send_bytes(HTTPStatus.OK, img_bytes, "image/png")
            return

        if path.startswith("/api/exports/"):
            parts = path.strip("/").split("/")
            if len(parts) != 4 or parts[3] not in {"png", "manifest"}:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            exp_id, kind = parts[2], parts[3]
            if not SAFE_ID_RE.match(exp_id):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid export_id"})
                return
            st = self.server.pilot_state
            with st.lock:
                rec = st.exports.get(exp_id)
                if not rec:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Export not found"})
                    return
                target = Path(rec["png_path"] if kind == "png" else rec["manifest_path"])
                data = target.read_bytes()
                filename = target.name
            ctype = "image/png" if kind == "png" else "application/json; charset=utf-8"
            self._send_bytes(
                HTTPStatus.OK,
                data,
                ctype,
                extra_headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:
        if not self._check_origin_for_write():
            return

        parsed = urlparse(self.path)
        path = parsed.path
        st = self.server.pilot_state

        try:
            body = self._read_json_body()
            with st.lock:
                if path == "/api/draft":
                    pid = self._validate_id(body.get("project_id"), "project_id")
                    if pid not in st.pipeline.profiles:
                        raise KeyError(f"Unknown project_id: {pid}")
                    prompt = str(body.get("prompt", "")).strip()
                    if not prompt:
                        raise ValueError("Prompt must not be empty")
                    seed = int(body.get("seed", 1))
                    rec = st.pipeline.create_draft_from_prompt(pid, prompt, seed)
                    out = asdict(rec)
                    out.pop("image_path", None)
                    self._send_json(HTTPStatus.CREATED, {"asset": out})
                    return

                if path == "/api/approve":
                    aid = self._validate_id(body.get("asset_id"), "asset_id")
                    if aid not in st.pipeline.assets:
                        raise KeyError(f"Unknown asset_id: {aid}")
                    rec = st.pipeline.approve_asset(aid)
                    out = asdict(rec)
                    out.pop("image_path", None)
                    self._send_json(HTTPStatus.OK, {"asset": out})
                    return

                if path == "/api/edit":
                    src_id = self._validate_id(body.get("source_asset_id"), "source_asset_id")
                    if src_id not in st.pipeline.assets:
                        raise KeyError(f"Unknown source_asset_id: {src_id}")
                    raw_box = body.get("mask_box")
                    if not isinstance(raw_box, list) or len(raw_box) != 4:
                        raise ValueError("mask_box must be [x0, y0, x1, y1]")
                    mask_box = (int(raw_box[0]), int(raw_box[1]), int(raw_box[2]), int(raw_box[3]))
                    prompt = str(body.get("prompt", "")).strip() or "masked edit"
                    seed = int(body.get("seed", 2))
                    rec = st.pipeline.edit_in_mask(src_id, mask_box, prompt, seed)
                    out = asdict(rec)
                    out.pop("image_path", None)
                    self._send_json(HTTPStatus.CREATED, {"asset": out})
                    return

                if path == "/api/pose":
                    mid = self._validate_id(body.get("master_asset_id"), "master_asset_id")
                    if mid not in st.pipeline.assets:
                        raise KeyError(f"Unknown master_asset_id: {mid}")
                    action = str(body.get("action", "")).strip()
                    if not action:
                        raise ValueError("action must not be empty")
                    prompt = str(body.get("prompt", "")).strip() or f"{action} pose"
                    seed = int(body.get("seed", 3))
                    prev_raw = body.get("prev_frame_id")
                    prev_id = self._validate_id(prev_raw, "prev_frame_id") if prev_raw else None
                    rec = st.pipeline.generate_pose(mid, action, prompt, seed, prev_frame_id=prev_id)
                    out = asdict(rec)
                    out.pop("image_path", None)
                    self._send_json(HTTPStatus.CREATED, {"asset": out})
                    return

                if path == "/api/export":
                    aid = self._validate_id(body.get("asset_id"), "asset_id")
                    if aid not in st.pipeline.assets:
                        raise KeyError(f"Unknown asset_id: {aid}")
                    asset = st.pipeline.assets[aid]
                    exp_id = st.next_export_id(asset.project_id)
                    exp_dir = st.data_dir / "exports" / asset.project_id
                    res = st.pipeline.export_sprite(aid, exp_dir, filename_prefix=exp_id)
                    st.exports[exp_id] = {
                        "project_id": asset.project_id,
                        "asset_id": aid,
                        "png_path": res["png_path"],
                        "manifest_path": res["manifest_path"],
                        "manifest": res["manifest"],
                    }
                    self._send_json(
                        HTTPStatus.CREATED,
                        {
                            "export_id": exp_id,
                            "png_url": f"/api/exports/{exp_id}/png",
                            "manifest_url": f"/api/exports/{exp_id}/manifest",
                            "manifest": res["manifest"],
                        },
                    )
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
        except KeyError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        except (ValueError, FileExistsError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="AssetLoom Phase 0 loopback web pilot (mock offline)")
    parser.add_argument("--host", default="127.0.0.1", help="Loopback host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Fixed port (default: {DEFAULT_PORT})")
    parser.add_argument("--data-dir", default="", help="Output directory (defaults to a fresh temp dir)")
    parser.add_argument("--real-draft-dir", type=Path,
                        help="Local verified GPU concept directory (preview only)")
    args = parser.parse_args(argv)

    if not 1 <= args.port <= 65535:
        parser.error("--port must be in 1..65535; port 0 requests a random port")

    data_dir = Path(args.data_dir) if args.data_dir else Path(tempfile.mkdtemp(prefix="assetloom_web_"))
    real_draft = load_courier_draft(args.real_draft_dir) if args.real_draft_dir else None
    try:
        server = AssetLoomHTTPServer((args.host, args.port), data_dir=data_dir, real_draft=real_draft)
    except OSError as exc:
        print(f"Port {args.port} on {args.host} unavailable: {exc}. No fallback port.", file=sys.stderr)
        return 1
    actual_port = server.server_address[1]
    print(f"AssetLoom Phase 0 Web Pilot (MOCK OFFLINE) listening on http://{args.host}:{actual_port}")
    print(f"Data dir: {data_dir}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""AssetLoom Phase 1 MVP FastAPI Backend.

Stack per docs/SPEC_V3.md:
- FastAPI + Pydantic + SQLite (WAL) + SHA-256 Blob Store.
- Independent GPU Worker HTTP integration (ASSETLOOM_GPU_WORKER_URL).
- Background Job Queue + Server-Sent Events (/api/events).
- Strict separation of draft vs approved; never fabricates AI outputs.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
from dataclasses import asdict
import json
import os
from pathlib import Path
import queue
import threading
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from fastapi import FastAPI, HTTPException, Query, Request as FastAPIRequest, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend.storage import AssetLoomStore, verify_outside_mask_preserved
from prototype.hardware_advisor import (
    HardwareProfile,
    SUPPORTED_STYLES,
    probe_hardware,
    recommend_models,
    style_from_profile_id,
)


LOOPBACK_HOSTNAMES = {"127.0.0.1", "localhost", "::1"}


class EventBroker:
    """In-process pub/sub fan-out for SSE subscribers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: List[queue.Queue[Dict[str, Any]]] = []

    def publish(self, event: str, data: Dict[str, Any]) -> None:
        msg = {"event": event, "data": data}
        with self._lock:
            for sub in list(self._subscribers):
                try:
                    sub.put_nowait(msg)
                except queue.Full:
                    pass

    def subscribe(self) -> queue.Queue[Dict[str, Any]]:
        q: queue.Queue[Dict[str, Any]] = queue.Queue(maxsize=100)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[Dict[str, Any]]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)


class ProjectCreateRequest(BaseModel):
    project_id: str = Field(..., min_length=1, max_length=96)
    name: str = Field(..., min_length=1, max_length=160)
    style_guide_id: str = Field(..., min_length=1, max_length=96)
    style_guide_version: str = "v1"
    style_keywords: str = ""
    target_engine: str = "Godot 4"
    cell_size: int = Field(default=256, gt=0, le=2048)
    fps: int = Field(default=12, gt=0, le=60)
    expected_roster_size: int = Field(default=10, gt=0, le=10000)
    gpu_hour_budget: float = Field(default=10.0, ge=0.0)
    review_hour_budget: float = Field(default=5.0, ge=0.0)
    actions: Optional[List[str]] = None


class AssetImportRequest(BaseModel):
    kind: str = Field(default="concept")
    image_b64: str = Field(..., min_length=16)
    prompt_raw: str = ""
    prompt_sent: str = ""
    seed: int = 0
    provider: str = "imported_file"
    model: str = "external"
    parent_version_id: Optional[str] = None
    reference_frame_id: Optional[str] = None
    action: Optional[str] = None
    mask_box: Optional[List[int]] = None
    feather_px: int = Field(default=0, ge=0)


class JobCreateRequest(BaseModel):
    job_type: str = Field(..., pattern="^(concept|inpaint)$")
    prompt: str = Field(..., min_length=1)
    negative_prompt: str = ""
    style: str = "cel_shading"
    seed: int = 42
    model_id: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    steps: Optional[int] = None
    source_asset_id: Optional[str] = None
    mask_box: Optional[List[int]] = None
    mask_b64: Optional[str] = None
    feather_px: int = Field(default=0, ge=0)


class ExportRequest(BaseModel):
    pivot_x: float = Field(default=0.5, ge=0.0, le=1.0)
    pivot_y: float = Field(default=0.9375, ge=0.0, le=1.0)


def _call_worker_json(url: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 120.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(raw).get("error", raw)
        except json.JSONDecodeError:
            detail = raw
        raise RuntimeError(f"GPU Worker HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Cannot reach GPU Worker at {url}: {exc.reason}") from exc


def create_app(
    data_dir: Optional[Path] = None,
    gpu_worker_url: Optional[str] = None,
) -> FastAPI:
    resolved_dir = Path(data_dir or os.environ.get("ASSETLOOM_DATA_DIR", ".local-reference/phase1-data"))
    worker_url = (gpu_worker_url or os.environ.get("ASSETLOOM_GPU_WORKER_URL", "http://127.0.0.1:18770")).rstrip("/")

    store = AssetLoomStore(resolved_dir)
    broker = EventBroker()
    hw_lock = threading.Lock()
    hw_cache: Dict[str, Optional[HardwareProfile]] = {"profile": None}

    def get_hw(refresh: bool = False) -> HardwareProfile:
        with hw_lock:
            if refresh or hw_cache["profile"] is None:
                hw_cache["profile"] = probe_hardware(work_dir=resolved_dir)
            return hw_cache["profile"]

    app = FastAPI(title="AssetLoom Phase 1 MVP API", version="0.1.0")
    app.state.store = store
    app.state.broker = broker
    app.state.worker_url = worker_url

    @app.middleware("http")
    async def loopback_origin_guard(request: FastAPIRequest, call_next: Any) -> Response:
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("origin")
            if origin:
                parsed = urlparse(origin)
                if parsed.hostname not in LOOPBACK_HOSTNAMES:
                    return JSONResponse(
                        status_code=403,
                        content={"detail": "Forbidden: non-loopback Origin header"},
                    )
        return await call_next(request)

    def _run_job_background(job_id: str, project: Dict[str, Any], req: JobCreateRequest) -> None:
        running = store.update_job(job_id, status="running")
        broker.publish("job_updated", running)
        try:
            prompt_sent = (
                f"{req.prompt}, {project['style_keywords']}".strip(", ")
                if project["style_keywords"]
                else req.prompt
            )
            if req.job_type == "concept":
                res = _call_worker_json(
                    f"{worker_url}/generate/concept",
                    {
                        "prompt": prompt_sent,
                        "negative_prompt": req.negative_prompt,
                        "style": req.style,
                        "seed": req.seed,
                        "model_id": req.model_id,
                        "width": req.width,
                        "height": req.height,
                        "steps": req.steps,
                    },
                )
                png_bytes = base64.b64decode(res["image_b64"])
                asset = store.create_asset_version(
                    project_id=project["project_id"],
                    kind="concept",
                    png_bytes=png_bytes,
                    prompt_raw=req.prompt,
                    prompt_sent=prompt_sent,
                    seed=int(res["seed"]),
                    provider=str(res["provider"]),
                    model=str(res["model"]),
                )
            else:
                has_box = bool(req.mask_box and len(req.mask_box) == 4)
                has_b64 = bool(req.mask_b64)
                if not req.source_asset_id or not (has_box or has_b64):
                    raise ValueError("inpaint job requires source_asset_id and mask_box or mask_b64")
                src = store.get_asset(req.source_asset_id)
                if src["project_id"] != project["project_id"]:
                    raise ValueError("source_asset_id does not belong to project")
                orig_png = store.read_blob_verified(src["file_hash"])
                box: Optional[Tuple[int, int, int, int]] = (
                    (
                        int(req.mask_box[0]),
                        int(req.mask_box[1]),
                        int(req.mask_box[2]),
                        int(req.mask_box[3]),
                    )
                    if has_box and req.mask_box is not None
                    else None
                )
                mask_png = base64.b64decode(req.mask_b64) if req.mask_b64 else None
                res = _call_worker_json(
                    f"{worker_url}/generate/inpaint",
                    {
                        "image_b64": base64.b64encode(orig_png).decode("ascii"),
                        "mask_box": list(box) if box is not None else None,
                        "mask_b64": req.mask_b64,
                        "feather_px": req.feather_px,
                        "prompt": prompt_sent,
                        "negative_prompt": req.negative_prompt,
                        "style": req.style,
                        "seed": req.seed,
                        "model_id": req.model_id,
                        "steps": req.steps,
                    },
                )
                edited_png = base64.b64decode(res["image_b64"])
                if not verify_outside_mask_preserved(
                    orig_png, edited_png, mask_box=box, feather_px=req.feather_px, mask_png=mask_png
                ):
                    raise RuntimeError("Worker inpaint output modified pixels outside mask + feather_px")
                asset = store.create_asset_version(
                    project_id=project["project_id"],
                    kind="edit",
                    png_bytes=edited_png,
                    prompt_raw=req.prompt,
                    prompt_sent=prompt_sent,
                    seed=int(res["seed"]),
                    provider=str(res["provider"]),
                    model=str(res["model"]),
                    parent_version_id=src["asset_id"],
                    mask_box=box,
                    feather_px=req.feather_px,
                    master_rev=src["master_rev"],
                    master_sha256=src["master_sha256"],
                )
            done = store.update_job(job_id, status="succeeded", result_asset_id=asset["asset_id"])
            broker.publish("job_updated", done)
        except Exception as exc:
            failed = store.update_job(job_id, status="failed", error_message=str(exc))
            broker.publish("job_updated", failed)

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        hw = get_hw(refresh=False)
        worker_status: Dict[str, Any]
        try:
            worker_status = {"reachable": True, "url": worker_url, "detail": _call_worker_json(f"{worker_url}/health", timeout=2.0)}
        except RuntimeError as exc:
            worker_status = {"reachable": False, "url": worker_url, "error": str(exc)}
        return {
            "status": "ok",
            "db_path": str(store.db_path),
            "hardware": asdict(hw),
            "gpu_worker": worker_status,
        }

    @app.get("/api/hardware-recommendation")
    def hardware_recommendation(
        style: Optional[str] = Query(default=None),
        project_id: Optional[str] = Query(default=None),
        refresh: bool = Query(default=False),
    ) -> Dict[str, Any]:
        resolved_style = style or (style_from_profile_id(project_id) if project_id else "cel_shading")
        if resolved_style not in SUPPORTED_STYLES:
            raise HTTPException(status_code=400, detail=f"Unsupported style: {resolved_style}")
        return recommend_models(get_hw(refresh=refresh), style=resolved_style)

    @app.get("/api/projects")
    def list_projects() -> Dict[str, Any]:
        return {"projects": store.list_projects()}

    @app.post("/api/projects", status_code=201)
    def create_project(body: ProjectCreateRequest) -> Dict[str, Any]:
        try:
            proj = store.create_project(**body.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            if "UNIQUE constraint failed" in str(exc):
                raise HTTPException(status_code=409, detail=f"Project already exists: {body.project_id}") from exc
            raise
        return proj

    @app.get("/api/projects/{project_id}/assets")
    def list_assets(project_id: str) -> Dict[str, Any]:
        try:
            return {"project_id": project_id, "assets": store.list_assets(project_id)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/assets/import", status_code=201)
    def import_asset(project_id: str, body: AssetImportRequest) -> Dict[str, Any]:
        try:
            png_bytes = base64.b64decode(body.image_b64)
            box = tuple(body.mask_box) if body.mask_box and len(body.mask_box) == 4 else None
            asset = store.create_asset_version(
                project_id=project_id,
                kind=body.kind,
                png_bytes=png_bytes,
                prompt_raw=body.prompt_raw,
                prompt_sent=body.prompt_sent or body.prompt_raw,
                seed=body.seed,
                provider=body.provider,
                model=body.model,
                parent_version_id=body.parent_version_id,
                reference_frame_id=body.reference_frame_id,
                action=body.action,
                mask_box=box,  # type: ignore[arg-type]
                feather_px=body.feather_px,
            )
            broker.publish("asset_created", asset)
            return asset
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/assets/{asset_id}/approve")
    def approve_asset(asset_id: str) -> Dict[str, Any]:
        try:
            approved = store.approve_asset(asset_id)
            broker.publish("asset_approved", approved)
            return approved
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/assets/{asset_id}/blob")
    def get_asset_blob(asset_id: str) -> Response:
        try:
            asset = store.get_asset(asset_id)
            data = store.read_blob_verified(asset["file_hash"])
            return Response(content=data, media_type="image/png")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/assets/{asset_id}/export", status_code=201)
    def export_asset(asset_id: str, body: Optional[ExportRequest] = None) -> Dict[str, Any]:
        req = body or ExportRequest()
        try:
            res = store.export_approved_asset(asset_id, pivot=(req.pivot_x, req.pivot_y))
            payload = {
                "export_id": res.export_id,
                "project_id": res.project_id,
                "asset_id": res.asset_id,
                "png_sha256": res.png_sha256,
                "manifest_sha256": res.manifest_sha256,
                "manifest": res.manifest,
            }
            broker.publish("asset_exported", payload)
            return payload
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/jobs", status_code=202)
    def create_job(project_id: str, body: JobCreateRequest) -> Dict[str, Any]:
        if body.style not in SUPPORTED_STYLES:
            raise HTTPException(status_code=400, detail=f"Unsupported style: {body.style}")
        try:
            proj = store.get_project(project_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        job = store.create_job(project_id, body.job_type, body.model_dump())
        broker.publish("job_updated", job)
        t = threading.Thread(target=_run_job_background, args=(job["job_id"], proj, body), daemon=True)
        t.start()
        return job

    @app.get("/api/jobs")
    def list_jobs(project_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        return {"jobs": store.list_jobs(project_id=project_id)}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> Dict[str, Any]:
        try:
            return store.get_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/events")
    async def sse_events(request: FastAPIRequest) -> StreamingResponse:
        sub = broker.subscribe()

        async def event_stream():
            try:
                yield "event: connected\ndata: {\"status\": \"ok\"}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        msg = sub.get_nowait()
                        yield f"event: {msg['event']}\ndata: {json.dumps(msg['data'], ensure_ascii=False)}\n\n"
                    except queue.Empty:
                        await asyncio.sleep(0.15)
            finally:
                broker.unsubscribe(sub)

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="AssetLoom Phase 1 FastAPI Backend")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18780)
    parser.add_argument("--data-dir", type=Path, default=Path(".local-reference/phase1-data"))
    parser.add_argument("--gpu-worker-url", default="http://127.0.0.1:18770")
    args = parser.parse_args(argv)
    if args.host not in LOOPBACK_HOSTNAMES:
        raise SystemExit(f"Refusing to bind non-loopback host: {args.host!r}")
    import uvicorn

    app = create_app(data_dir=args.data_dir, gpu_worker_url=args.gpu_worker_url)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

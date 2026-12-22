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
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import queue
import sqlite3
import threading
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from fastapi import FastAPI, HTTPException, Query, Request as FastAPIRequest, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend.hardware_advisor import (
    HardwareProfile,
    SUPPORTED_STYLES,
    probe_hardware,
    recommend_models,
    style_from_profile_id,
)
from backend.image_ops import cutout_solid_background, read_png_provenance, recolor_by_palette
from backend.phase4_6 import (
    export_nine_slice_ui,
    generate_vfx_overlay,
    pack_animation_atlas,
)
from backend.prompt_policy import (
    is_pose_negative_wrapped,
    is_pose_prompt_wrapped,
    prepare_replay_prompts,
    validate_model_prompts,
)
from backend.prompt_translator import (
    LocalHttpPromptTranslator,
    PromptTranslator,
    translate_model_prompts,
)
from backend.qa_metrics import estimate_production_plan, evaluate_asset_qa
from backend.storage import (
    AssetLoomStore,
    SAFE_ID_RE,
    normalize_optional_id,
    verify_outside_mask_preserved,
)


LOOPBACK_HOSTNAMES = {"127.0.0.1", "localhost", "::1"}
MAX_B64_IMAGE_LEN = 44_000_000  # ~32 MiB decoded PNG


_SSE_STATUS_KEYS = (
    "project_id",
    "job_id",
    "job_type",
    "status",
    "result_asset_id",
    "error_message",
    "retry_of_job_id",
    "retried_to_job_id",
    "asset_id",
    "deleted_asset_id",
    "character_id",
    "kind",
    "master_rev",
    "export_id",
    "package_id",
    "package_type",
    "created_at",
    "updated_at",
)


def _slim_sse_event(data: Dict[str, Any]) -> Dict[str, Any]:
    """Keep SSE events status-only (never emit job payloads, manifests, or base64)."""
    return {k: data[k] for k in _SSE_STATUS_KEYS if k in data}


class EventBroker:
    """Thread-safe async pub/sub fan-out for status-only SSE with bounded replay."""

    def __init__(self, history_size: int = 200) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._history: deque[Dict[str, Any]] = deque(maxlen=history_size)
        self._subscribers: List[Tuple[asyncio.AbstractEventLoop, asyncio.Queue[Dict[str, Any]]]] = []

    @property
    def latest_event_id(self) -> int:
        with self._lock:
            return self._seq

    @staticmethod
    def _enqueue(q: asyncio.Queue[Dict[str, Any]], msg: Dict[str, Any]) -> None:
        try:
            q.put_nowait(msg)
        except asyncio.QueueFull:
            pass

    def publish(self, event: str, data: Dict[str, Any]) -> Dict[str, Any]:
        slim_data = _slim_sse_event(data)
        with self._lock:
            self._seq += 1
            msg = {"id": self._seq, "event": event, "data": slim_data}
            self._history.append(msg)
            subs = list(self._subscribers)
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(self._enqueue, q, msg)
            except RuntimeError:
                pass
        return msg

    def replay_since(self, last_event_id: int) -> List[Dict[str, Any]]:
        with self._lock:
            return [m for m in self._history if m["id"] > last_event_id]

    def subscribe(self) -> Tuple[asyncio.AbstractEventLoop, asyncio.Queue[Dict[str, Any]]]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(maxsize=100)
        sub = (loop, q)
        with self._lock:
            self._subscribers.append(sub)
        return sub

    def unsubscribe(self, sub: Tuple[asyncio.AbstractEventLoop, asyncio.Queue[Dict[str, Any]]]) -> None:
        with self._lock:
            if sub in self._subscribers:
                self._subscribers.remove(sub)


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
    character_id: Optional[str] = None
    image_b64: str = Field(..., min_length=16, max_length=MAX_B64_IMAGE_LEN)
    prompt_raw: str = ""
    prompt_sent: str = ""
    seed: int = 0
    provider: str = "imported_file"
    model: str = "external"
    parent_version_id: Optional[str] = None
    reference_frame_id: Optional[str] = None
    action: Optional[str] = None
    mask_box: Optional[List[int]] = Field(default=None, min_length=4, max_length=4)
    feather_px: int = Field(default=0, ge=0, le=128)


class ApproveAssetRequest(BaseModel):
    character_id: Optional[str] = None


class JobCreateRequest(BaseModel):
    job_type: str = Field(..., pattern="^(concept|inpaint|pose)$")
    character_id: Optional[str] = None
    prompt: str = Field(..., min_length=1)
    negative_prompt: str = ""
    style: str = "cel_shading"
    seed: int = 42
    model_id: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    steps: Optional[int] = None
    source_asset_id: Optional[str] = None
    master_asset_id: Optional[str] = None
    reference_frame_id: Optional[str] = None
    action: Optional[str] = None
    strength: float = Field(default=0.55, ge=0.1, le=0.95)
    pose_skeleton_b64: Optional[str] = Field(default=None, max_length=MAX_B64_IMAGE_LEN)
    controlnet_model: Optional[str] = None
    controlnet_scale: float = Field(default=0.75, ge=0.0, le=2.0)
    ip_adapter_repo: Optional[str] = None
    ip_adapter_weight: Optional[str] = None
    ip_adapter_scale: float = Field(default=0.6, ge=0.0, le=1.5)
    mask_box: Optional[List[int]] = Field(default=None, min_length=4, max_length=4)
    mask_b64: Optional[str] = Field(default=None, max_length=MAX_B64_IMAGE_LEN)
    feather_px: int = Field(default=0, ge=0, le=128)


class CharacterBibleRequest(BaseModel):
    character_id: str = Field(..., min_length=1, max_length=96)
    name: str = Field(..., min_length=1, max_length=160)
    canonical_prompt: str = Field(..., min_length=1)
    locked_palette: List[str] = Field(default_factory=list)
    master_asset_id: Optional[str] = None
    turnaround_asset_ids: List[str] = Field(default_factory=list)
    notes: str = ""


class QARequest(BaseModel):
    reference_asset_id: Optional[str] = None
    locked_palette: List[str] = Field(default_factory=list)
    pivot_x: float = Field(default=0.5, ge=0.0, le=1.0)
    pivot_y: float = Field(default=0.9375, ge=0.0, le=1.0)
    mask_box: Optional[List[int]] = Field(default=None, min_length=4, max_length=4)
    mask_b64: Optional[str] = Field(default=None, max_length=MAX_B64_IMAGE_LEN)
    feather_px: Optional[int] = Field(default=None, ge=0, le=128)


class AtlasPackRequest(BaseModel):
    asset_id: str
    character_id: Optional[str] = None
    character_name: str = "Hero"
    cell_size: int = Field(default=320, ge=64, le=1024)
    pivot_x: float = Field(default=0.5, ge=0.0, le=1.0)
    pivot_y: float = Field(default=0.9375, ge=0.0, le=1.0)
    clip_asset_ids: Optional[Dict[str, List[str]]] = None


class RecolorRequest(BaseModel):
    source_hex: str = Field(..., min_length=6, max_length=7)
    target_hex: str = Field(..., min_length=6, max_length=7)
    tolerance: float = Field(default=65.0, gt=0.0, le=442.0)
    mask_box: Optional[List[int]] = Field(default=None, min_length=4, max_length=4)
    mask_b64: Optional[str] = Field(default=None, max_length=MAX_B64_IMAGE_LEN)
    feather_px: int = Field(default=0, ge=0, le=128)


class VFXRequest(BaseModel):
    skill_name: str = Field(..., min_length=1, max_length=120)
    motif: str = Field(default="wave", pattern="^(wave|drum|ink|slash|burst)$")
    size: int = Field(default=512, ge=128, le=1024)
    duration_seconds: float = Field(default=0.45, gt=0.0, le=10.0)


class NineSliceRequest(BaseModel):
    left: int = Field(default=16, ge=0)
    right: int = Field(default=16, ge=0)
    top: int = Field(default=16, ge=0)
    bottom: int = Field(default=16, ge=0)
    preview_width: int = Field(default=480, ge=32, le=2048)
    preview_height: int = Field(default=180, ge=32, le=2048)


class CutoutRequest(BaseModel):
    tolerance: float = Field(default=42.0, gt=0.0, le=255.0)
    despill_green: bool = True


class ExportRequest(BaseModel):
    pivot_x: float = Field(default=0.5, ge=0.0, le=1.0)
    pivot_y: float = Field(default=0.9375, ge=0.0, le=1.0)


class ReplayRequest(BaseModel):
    prompt_override: Optional[str] = None
    negative_prompt_override: Optional[str] = None
    seed: Optional[int] = None
    style: str = "cel_shading"
    model_id: Optional[str] = None
    steps: Optional[int] = None
    strength: float = Field(default=0.55, ge=0.1, le=0.95)


def _call_worker_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 600.0,
    auth_token: Optional[str] = None,
) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers: Dict[str, str] = {"Content-Type": "application/json"} if data is not None else {}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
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
    gpu_worker_token: Optional[str] = None,
    prompt_translator: Optional[PromptTranslator] = None,
) -> FastAPI:
    resolved_dir = Path(data_dir or os.environ.get("ASSETLOOM_DATA_DIR", ".local-reference/phase1-data"))
    worker_url = (gpu_worker_url or os.environ.get("ASSETLOOM_GPU_WORKER_URL", "http://127.0.0.1:18770")).rstrip("/")
    raw_tok = gpu_worker_token if gpu_worker_token is not None else os.environ.get("ASSETLOOM_WORKER_TOKEN")
    worker_token: Optional[str] = raw_tok.strip() if raw_tok and raw_tok.strip() else None
    active_translator: Optional[PromptTranslator] = (
        prompt_translator if prompt_translator is not None else LocalHttpPromptTranslator.from_env()
    )

    store = AssetLoomStore(resolved_dir)
    store.mark_interrupted_jobs_failed()
    broker = EventBroker()
    job_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="assetloom-job")
    hw_lock = threading.Lock()
    hw_cache: Dict[str, Optional[HardwareProfile]] = {"profile": None}

    def get_hw(refresh: bool = False) -> HardwareProfile:
        with hw_lock:
            if refresh or hw_cache["profile"] is None:
                hw_cache["profile"] = probe_hardware(work_dir=resolved_dir)
            return hw_cache["profile"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            job_executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="AssetLoom Studio API", version="0.2.0", lifespan=lifespan)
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

    def _validate_job_lineage(project_id: str, req: JobCreateRequest) -> Optional[str]:
        req_cid = normalize_optional_id(req.character_id, "character_id")
        if req.job_type == "pose":
            if not req.master_asset_id or not req.action:
                raise ValueError("pose job requires approved master_asset_id and action")
            master, effective_cid = store.require_approved_character_master(
                req.master_asset_id,
                project_id=project_id,
                character_id=req_cid,
                field_name="master_asset_id",
            )
            if req.reference_frame_id:
                store.require_project_character_asset(
                    req.reference_frame_id,
                    project_id=project_id,
                    character_id=effective_cid,
                    anchor_master=master,
                    field_name="reference_frame_id",
                )
            return effective_cid
        if req.job_type == "inpaint":
            has_box = bool(req.mask_box and len(req.mask_box) == 4)
            has_b64 = bool(req.mask_b64)
            if not req.source_asset_id or not (has_box or has_b64):
                raise ValueError("inpaint job requires source_asset_id and mask_box or mask_b64")
            _, effective_cid = store.require_project_character_asset(
                req.source_asset_id,
                project_id=project_id,
                character_id=req_cid,
                field_name="source_asset_id",
            )
            return effective_cid
        return req_cid

    def _run_job_background(
        job_id: str,
        project: Dict[str, Any],
        req: JobCreateRequest,
        *,
        skip_prompt_translation: bool = False,
        skip_negative_translation: bool = False,
        append_style_keywords: bool = True,
        apply_pose_prompt: bool = True,
        apply_pose_negative: bool = True,
        original_prompt_raw: Optional[str] = None,
        original_negative_raw: Optional[str] = None,
    ) -> None:
        try:
            current_job = store.get_job(job_id)
            if current_job["status"] == "cancelled":
                return
        except KeyError:
            return
        running = store.update_job(job_id, status="running")
        broker.publish("job_updated", running)
        try:
            translated_prompt, neg_sent, translation_meta = translate_model_prompts(
                prompt=req.prompt,
                negative_prompt=req.negative_prompt,
                translator=active_translator,
                skip_prompt_translation=skip_prompt_translation,
                skip_negative_translation=skip_negative_translation,
                context=req.job_type,
            )
            prompt_sent = (
                f"{translated_prompt}, {project['style_keywords']}".strip(", ")
                if append_style_keywords and project["style_keywords"]
                else translated_prompt
            )
            stored_prompt_raw = original_prompt_raw if original_prompt_raw is not None else req.prompt
            stored_negative_raw = (
                original_negative_raw if original_negative_raw is not None else req.negative_prompt
            )
            if req.job_type == "concept":
                res = _call_worker_json(
                    f"{worker_url}/generate/concept",
                    {
                        "prompt": prompt_sent,
                        "negative_prompt": neg_sent,
                        "skip_translation": True,
                        "style": req.style,
                        "seed": req.seed,
                        "model_id": req.model_id,
                        "width": req.width,
                        "height": req.height,
                        "steps": req.steps,
                    },
                    auth_token=worker_token,
                )
                png_bytes = base64.b64decode(res["image_b64"])
                asset = store.create_asset_version(
                    project_id=project["project_id"],
                    character_id=req.character_id,
                    kind="concept",
                    png_bytes=png_bytes,
                    prompt_raw=stored_prompt_raw,
                    prompt_sent=prompt_sent,
                    seed=int(res["seed"]),
                    provider=str(res["provider"]),
                    model=str(res["model"]),
                    generation_params={
                        "negative_prompt_raw": stored_negative_raw,
                        "negative_prompt": res.get("negative_prompt", neg_sent),
                        "prompt_translation": translation_meta,
                        "sampler": res.get("sampler"),
                        "scheduler": res.get("scheduler"),
                        "steps": res.get("steps", req.steps),
                        "cfg": res.get("cfg"),
                        "precision": res.get("precision"),
                        "workflow_version": res.get("workflow_version", "concept_v1"),
                    },
                )
            elif req.job_type == "pose":
                if not req.master_asset_id or not req.action:
                    raise ValueError("pose job requires approved master_asset_id and action")
                req_cid = normalize_optional_id(req.character_id, "character_id")
                master, effective_cid = store.require_approved_character_master(
                    req.master_asset_id,
                    project_id=project["project_id"],
                    character_id=req_cid,
                    field_name="master_asset_id",
                )
                master_png = store.read_blob_verified(master["file_hash"])
                ref_frame_b64: Optional[str] = None
                if req.reference_frame_id:
                    ref_asset, _ = store.require_project_character_asset(
                        req.reference_frame_id,
                        project_id=project["project_id"],
                        character_id=effective_cid,
                        anchor_master=master,
                        field_name="reference_frame_id",
                    )
                    ref_png = store.read_blob_verified(ref_asset["file_hash"])
                    ref_frame_b64 = base64.b64encode(ref_png).decode("ascii")
                res = _call_worker_json(
                    f"{worker_url}/generate/pose",
                    {
                        "master_image_b64": base64.b64encode(master_png).decode("ascii"),
                        "reference_frame_b64": ref_frame_b64,
                        "pose_skeleton_b64": req.pose_skeleton_b64,
                        "action": req.action,
                        "prompt": prompt_sent,
                        "negative_prompt": neg_sent,
                        "skip_translation": True,
                        "apply_pose_prompt": apply_pose_prompt,
                        "apply_pose_negative": apply_pose_negative,
                        "style": req.style,
                        "seed": req.seed,
                        "strength": req.strength,
                        "model_id": req.model_id,
                        "steps": req.steps,
                        "controlnet_model": req.controlnet_model,
                        "controlnet_scale": req.controlnet_scale,
                        "ip_adapter_repo": req.ip_adapter_repo,
                        "ip_adapter_weight": req.ip_adapter_weight,
                        "ip_adapter_scale": req.ip_adapter_scale,
                    },
                    auth_token=worker_token,
                )
                pose_png = base64.b64decode(res["image_b64"])
                asset = store.create_asset_version(
                    project_id=project["project_id"],
                    character_id=effective_cid,
                    kind="pose",
                    png_bytes=pose_png,
                    prompt_raw=stored_prompt_raw,
                    prompt_sent=res.get("pose_prompt_used") or prompt_sent,
                    seed=int(res["seed"]),
                    provider=str(res["provider"]),
                    model=str(res["model"]),
                    parent_version_id=master["asset_id"],
                    reference_frame_id=req.reference_frame_id,
                    action=req.action,
                    master_rev=master["master_rev"],
                    master_sha256=master["master_sha256"],
                    generation_params={
                        "negative_prompt_raw": stored_negative_raw,
                        "negative_prompt": res.get("negative_prompt", neg_sent),
                        "prompt_translation": translation_meta,
                        "sampler": res.get("sampler"),
                        "scheduler": res.get("scheduler"),
                        "steps": res.get("steps", req.steps),
                        "cfg": res.get("cfg"),
                        "precision": res.get("precision"),
                        "workflow_version": res.get("workflow_version", "pose_v2"),
                        "pose_conditioning": res.get("pose_conditioning"),
                        "identity_adapter": res.get("identity_adapter"),
                    },
                )
            else:
                has_box = bool(req.mask_box and len(req.mask_box) == 4)
                has_b64 = bool(req.mask_b64)
                if not req.source_asset_id or not (has_box or has_b64):
                    raise ValueError("inpaint job requires source_asset_id and mask_box or mask_b64")
                src, effective_cid = store.require_project_character_asset(
                    req.source_asset_id,
                    project_id=project["project_id"],
                    character_id=req.character_id,
                    field_name="source_asset_id",
                )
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
                        "negative_prompt": neg_sent,
                        "skip_translation": True,
                        "style": req.style,
                        "seed": req.seed,
                        "model_id": req.model_id,
                        "steps": req.steps,
                    },
                    auth_token=worker_token,
                )
                edited_png = base64.b64decode(res["image_b64"])
                if not verify_outside_mask_preserved(
                    orig_png, edited_png, mask_box=box, feather_px=req.feather_px, mask_png=mask_png
                ):
                    raise RuntimeError("Worker inpaint output modified pixels outside mask + feather_px")
                asset = store.create_asset_version(
                    project_id=project["project_id"],
                    character_id=effective_cid,
                    kind="edit",
                    png_bytes=edited_png,
                    prompt_raw=stored_prompt_raw,
                    prompt_sent=prompt_sent,
                    seed=int(res["seed"]),
                    provider=str(res["provider"]),
                    model=str(res["model"]),
                    parent_version_id=src["asset_id"],
                    mask_box=box,
                    feather_px=req.feather_px,
                    master_rev=src["master_rev"],
                    master_sha256=src["master_sha256"],
                    generation_params={
                        "negative_prompt_raw": stored_negative_raw,
                        "negative_prompt": res.get("negative_prompt", neg_sent),
                        "prompt_translation": translation_meta,
                        "sampler": res.get("sampler"),
                        "scheduler": res.get("scheduler"),
                        "steps": res.get("steps", req.steps),
                        "cfg": res.get("cfg"),
                        "precision": res.get("precision"),
                        "workflow_version": res.get("workflow_version", "inpaint_v2"),
                    },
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
            worker_status = {
                "reachable": True,
                "url": worker_url,
                "detail": _call_worker_json(f"{worker_url}/health", timeout=2.0, auth_token=worker_token),
            }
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
        try:
            worker_rep = _call_worker_json(
                f"{worker_url}/recommend?style={resolved_style}",
                timeout=2.5,
                auth_token=worker_token,
            )
            worker_rep["source"] = "gpu_worker"
            worker_rep["worker_url"] = worker_url
            return worker_rep
        except RuntimeError:
            local_rep = recommend_models(get_hw(refresh=refresh), style=resolved_style)
            local_rep["source"] = "local_backend"
            local_rep["worker_url"] = worker_url
            return local_rep

    @app.get("/api/projects")
    def list_projects() -> Dict[str, Any]:
        return {"projects": store.list_projects()}

    @app.post("/api/projects", status_code=201)
    def create_project(body: ProjectCreateRequest) -> Dict[str, Any]:
        try:
            proj = store.create_project(**body.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except sqlite3.IntegrityError as exc:
            raise HTTPException(status_code=409, detail=f"Project already exists: {body.project_id}") from exc
        return proj

    @app.get("/api/projects/{project_id}/assets")
    def list_assets(
        project_id: str,
        character_id: Optional[str] = Query(default=None),
        limit: Optional[int] = Query(default=None, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> Dict[str, Any]:
        try:
            total = store.count_assets(project_id, character_id=character_id)
            items = store.list_assets(
                project_id,
                character_id=character_id,
                limit=limit,
                offset=offset,
            )
            return {
                "project_id": project_id,
                "assets": items,
                "total": total,
                "limit": limit,
                "offset": offset,
                "has_more": (offset + len(items)) < total,
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/assets/import", status_code=201)
    def import_asset(project_id: str, body: AssetImportRequest) -> Dict[str, Any]:
        try:
            png_bytes = base64.b64decode(body.image_b64)
            box = tuple(body.mask_box) if body.mask_box and len(body.mask_box) == 4 else None
            asset = store.create_asset_version(
                project_id=project_id,
                character_id=body.character_id,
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
    def approve_asset(asset_id: str, body: Optional[ApproveAssetRequest] = None) -> Dict[str, Any]:
        try:
            approved = store.approve_asset(
                asset_id,
                character_id=body.character_id if body else None,
            )
            broker.publish("asset_approved", approved)
            return approved
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.delete("/api/assets/{asset_id}")
    def delete_draft_asset(asset_id: str) -> Dict[str, Any]:
        try:
            deleted = store.delete_draft_asset(asset_id)
            broker.publish("asset_deleted", deleted)
            return deleted
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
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

    @app.get("/api/projects/{project_id}/exports")
    def list_exports(project_id: str) -> Dict[str, Any]:
        try:
            rows = store.list_exports(project_id)
            return {
                "project_id": project_id,
                "exports": [
                    {
                        "export_id": r["export_id"],
                        "asset_id": r["asset_id"],
                        "png_sha256": r["png_sha256"],
                        "manifest_sha256": r["manifest_sha256"],
                        "png_url": f"/api/exports/{r['export_id']}/png",
                        "manifest_url": f"/api/exports/{r['export_id']}/manifest",
                        "created_at": r["created_at"],
                    }
                    for r in rows
                ],
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/exports/{export_id}/{kind}")
    def download_export(export_id: str, kind: str) -> Response:
        if kind not in {"png", "manifest"}:
            raise HTTPException(status_code=404, detail="Not found")
        try:
            rec = store.get_export(export_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        raw_path = rec["png_path"] if kind == "png" else rec["manifest_path"]
        path = store.resolve_export_path(str(raw_path))
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Export file missing")
        media = "image/png" if kind == "png" else "application/json; charset=utf-8"
        return Response(
            content=path.read_bytes(),
            media_type=media,
            headers={"Content-Disposition": f'attachment; filename="{path.name}"'},
        )

    # --- Phase 3: CPU Auto-QA, Character Bible, Production Planner ---

    @app.post("/api/assets/{asset_id}/qa")
    def run_asset_qa(asset_id: str, body: Optional[QARequest] = None) -> Dict[str, Any]:
        req = body or QARequest()
        try:
            asset = store.get_asset(asset_id)
            png_bytes = store.read_blob_verified(asset["file_hash"])
            ref_bytes: Optional[bytes] = None
            if req.reference_asset_id:
                ref_asset, _ = store.require_project_character_asset(
                    req.reference_asset_id,
                    project_id=asset["project_id"],
                    character_id=asset.get("character_id"),
                    anchor_master=asset,
                    field_name="reference_asset_id",
                )
                ref_bytes = store.read_blob_verified(ref_asset["file_hash"])
            raw_box = req.mask_box if req.mask_box is not None else asset.get("mask_box")
            box: Optional[Tuple[int, int, int, int]] = (
                (int(raw_box[0]), int(raw_box[1]), int(raw_box[2]), int(raw_box[3]))
                if raw_box and len(raw_box) == 4
                else None
            )
            mask_png = base64.b64decode(req.mask_b64) if req.mask_b64 else None
            feather = req.feather_px if req.feather_px is not None else int(asset.get("feather_px") or 0)
            return evaluate_asset_qa(
                png_bytes,
                reference_png=ref_bytes,
                locked_palette_hex=req.locked_palette,
                pivot=(req.pivot_x, req.pivot_y),
                mask_box=box,
                mask_png=mask_png,
                feather_px=feather,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/assets/{asset_id}/recolor", status_code=201)
    def recolor_asset(asset_id: str, body: RecolorRequest) -> Dict[str, Any]:
        """Deterministic CPU palette recolor creating a new draft edit AssetVersion."""
        try:
            src = store.get_asset(asset_id)
            orig_png = store.read_blob_verified(src["file_hash"])
            box: Optional[Tuple[int, int, int, int]] = (
                (int(body.mask_box[0]), int(body.mask_box[1]), int(body.mask_box[2]), int(body.mask_box[3]))
                if body.mask_box and len(body.mask_box) == 4
                else None
            )
            mask_png = base64.b64decode(body.mask_b64) if body.mask_b64 else None
            recolored_png = recolor_by_palette(
                orig_png,
                source_hex=body.source_hex,
                target_hex=body.target_hex,
                tolerance=body.tolerance,
                mask_box=box,
                mask_png=mask_png,
                feather_px=body.feather_px,
            )
            if (box is not None or mask_png is not None) and not verify_outside_mask_preserved(
                orig_png, recolored_png, mask_box=box, feather_px=body.feather_px, mask_png=mask_png
            ):
                raise RuntimeError("Recolor modified pixels outside mask + feather_px")
            prompt_desc = f"code_recolor {body.source_hex} -> {body.target_hex} (tol={body.tolerance})"
            asset = store.create_asset_version(
                project_id=src["project_id"],
                kind="edit",
                png_bytes=recolored_png,
                prompt_raw=prompt_desc,
                prompt_sent=prompt_desc,
                seed=src["seed"],
                provider="cpu_recolor",
                model="palette_swap_v1",
                parent_version_id=src["asset_id"],
                mask_box=box,
                feather_px=body.feather_px,
                master_rev=src["master_rev"],
                master_sha256=src["master_sha256"],
                generation_params={"workflow_version": "cpu_recolor_v1"},
            )
            broker.publish("asset_created", asset)
            return asset
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/assets/{asset_id}/cutout", status_code=201)
    def cutout_asset(asset_id: str, body: Optional[CutoutRequest] = None) -> Dict[str, Any]:
        """Deterministic CPU border flood-fill cutout + green despill creating a draft edit."""
        req = body or CutoutRequest()
        try:
            src = store.get_asset(asset_id)
            orig_png = store.read_blob_verified(src["file_hash"])
            cut_png = cutout_solid_background(
                orig_png,
                tolerance=req.tolerance,
                despill_green=req.despill_green,
            )
            desc = f"cpu_cutout tol={req.tolerance} despill_green={req.despill_green}"
            asset = store.create_asset_version(
                project_id=src["project_id"],
                kind="edit",
                png_bytes=cut_png,
                prompt_raw=desc,
                prompt_sent=desc,
                seed=src["seed"],
                provider="cpu_cutout",
                model="border_floodfill_v1",
                parent_version_id=src["asset_id"],
                master_rev=src["master_rev"],
                master_sha256=src["master_sha256"],
                generation_params={"workflow_version": "cpu_cutout_v1"},
            )
            broker.publish("asset_created", asset)
            return asset
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/characters")
    def list_characters(project_id: str) -> Dict[str, Any]:
        try:
            return {"project_id": project_id, "characters": store.list_character_bibles(project_id)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/characters", status_code=201)
    def upsert_character(project_id: str, body: CharacterBibleRequest) -> Dict[str, Any]:
        try:
            return store.upsert_character_bible(project_id=project_id, **body.model_dump())
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/plan")
    def project_plan(
        project_id: str,
        seconds_per_keyframe_gpu: float = Query(default=18.0, gt=0.0, le=600.0),
        minutes_per_character_review: float = Query(default=4.0, gt=0.0, le=120.0),
    ) -> Dict[str, Any]:
        try:
            proj = store.get_project(project_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return estimate_production_plan(
            expected_roster_size=proj["expected_roster_size"],
            actions=proj["actions"],
            cell_size=proj["cell_size"],
            gpu_hour_budget=proj["gpu_hour_budget"],
            review_hour_budget=proj["review_hour_budget"],
            seconds_per_keyframe_gpu=seconds_per_keyframe_gpu,
            minutes_per_character_review=minutes_per_character_review,
        )

    # --- Phase 4-6: Animation Atlas, VFX Overlay, UI 9-Slice ---

    @app.get("/api/projects/{project_id}/packages")
    def list_studio_packages(
        project_id: str,
        package_type: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        try:
            return {
                "project_id": project_id,
                "packages": store.list_studio_packages(project_id, package_type=package_type),
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/atlas", status_code=201)
    def create_atlas(project_id: str, body: AtlasPackRequest) -> Dict[str, Any]:
        try:
            proj = store.get_project(project_id)
            asset, effective_cid = store.require_approved_character_master(
                body.asset_id,
                project_id=project_id,
                character_id=body.character_id,
                field_name="asset_id",
            )
            raw = store.read_blob_verified(asset["file_hash"])
            clip_frames: Optional[Dict[str, List[bytes]]] = None
            if body.clip_asset_ids:
                clip_frames = {}
                for clip_name, aid_list in body.clip_asset_ids.items():
                    frames_data: List[bytes] = []
                    for aid in aid_list:
                        fa, _ = store.require_project_character_asset(
                            aid,
                            project_id=project_id,
                            character_id=effective_cid,
                            require_approved=True,
                            allowed_kinds={"character_master", "pose", "edit"},
                            anchor_master=asset,
                            field_name=f"clip '{clip_name}' asset",
                        )
                        frames_data.append(store.read_blob_verified(fa["file_hash"]))
                    if frames_data:
                        clip_frames[clip_name] = frames_data
            res = pack_animation_atlas(
                out_dir=store.exports_dir / "atlases",
                project_id=project_id,
                character_name=body.character_name,
                base_png=raw,
                cell_size=body.cell_size,
                pivot=(body.pivot_x, body.pivot_y),
                target_engine=proj["target_engine"],
                fps=proj["fps"],
                clip_frames=clip_frames,
            )
            png_url = f"/api/atlases/{res['atlas_id']}/png"
            manifest_url = f"/api/atlases/{res['atlas_id']}/manifest"
            pkg = store.record_studio_package(
                package_id=res["atlas_id"],
                project_id=project_id,
                package_type="atlas",
                character_id=effective_cid,
                source_asset_id=body.asset_id,
                label=f"Atlas · {body.character_name} ({body.cell_size}px)",
                primary_sha256=res["png_sha256"],
                urls={"png_url": png_url, "manifest_url": manifest_url},
                manifest=res["manifest"],
            )
            broker.publish("package_created", pkg)
            return {
                "atlas_id": res["atlas_id"],
                "png_sha256": res["png_sha256"],
                "png_url": png_url,
                "manifest_url": manifest_url,
                "manifest": res["manifest"],
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/atlases/{atlas_id}/{kind}")
    def download_atlas(atlas_id: str, kind: str) -> Response:
        if not SAFE_ID_RE.match(atlas_id) or kind not in {"png", "manifest"}:
            raise HTTPException(status_code=404, detail="Not found")
        filename = f"{atlas_id}.png" if kind == "png" else f"{atlas_id}.json"
        path = store.exports_dir / "atlases" / atlas_id / filename
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Atlas file missing")
        media = "image/png" if kind == "png" else "application/json; charset=utf-8"
        return Response(
            content=path.read_bytes(),
            media_type=media,
            headers={"Content-Disposition": f'attachment; filename="{path.name}"'},
        )

    @app.post("/api/projects/{project_id}/vfx", status_code=201)
    def create_vfx(project_id: str, body: VFXRequest) -> Dict[str, Any]:
        try:
            store.get_project(project_id)
            res = generate_vfx_overlay(
                out_dir=store.exports_dir / "vfx",
                project_id=project_id,
                skill_name=body.skill_name,
                motif=body.motif,
                size=body.size,
                duration_seconds=body.duration_seconds,
            )
            png_url = f"/api/vfx/{res['vfx_id']}/png"
            timing_url = f"/api/vfx/{res['vfx_id']}/timing"
            pkg = store.record_studio_package(
                package_id=res["vfx_id"],
                project_id=project_id,
                package_type="vfx",
                label=f"VFX · {body.skill_name} ({body.motif})",
                primary_sha256=res["png_sha256"],
                urls={"png_url": png_url, "timing_url": timing_url},
                manifest=res["timing"],
            )
            broker.publish("package_created", pkg)
            return {
                "vfx_id": res["vfx_id"],
                "png_sha256": res["png_sha256"],
                "png_url": png_url,
                "timing_url": timing_url,
                "timing": res["timing"],
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/vfx/{vfx_id}/{kind}")
    def download_vfx(vfx_id: str, kind: str) -> Response:
        if not SAFE_ID_RE.match(vfx_id) or kind not in {"png", "timing"}:
            raise HTTPException(status_code=404, detail="Not found")
        filename = f"{vfx_id}.png" if kind == "png" else "timing.json"
        path = store.exports_dir / "vfx" / vfx_id / filename
        if not path.is_file():
            raise HTTPException(status_code=404, detail="VFX file missing")
        media = "image/png" if kind == "png" else "application/json; charset=utf-8"
        return Response(
            content=path.read_bytes(),
            media_type=media,
            headers={"Content-Disposition": f'attachment; filename="{path.name}"'},
        )

    @app.post("/api/assets/{asset_id}/nine-slice", status_code=201)
    def create_nine_slice(asset_id: str, body: NineSliceRequest) -> Dict[str, Any]:
        try:
            asset = store.get_asset(asset_id)
            if asset["status"] != "approved":
                raise ValueError("UI 9-Slice export requires an approved asset")
            raw = store.read_blob_verified(asset["file_hash"])
            res = export_nine_slice_ui(
                out_dir=store.exports_dir / "nine_slice",
                project_id=asset["project_id"],
                source_png=raw,
                left=body.left,
                right=body.right,
                top=body.top,
                bottom=body.bottom,
                preview_size=(body.preview_width, body.preview_height),
            )
            source_url = f"/api/nine-slice/{res['slice_id']}/source"
            preview_url = f"/api/nine-slice/{res['slice_id']}/preview"
            manifest_url = f"/api/nine-slice/{res['slice_id']}/manifest"
            pkg = store.record_studio_package(
                package_id=res["slice_id"],
                project_id=asset["project_id"],
                package_type="nine_slice",
                character_id=asset.get("character_id"),
                source_asset_id=asset_id,
                label=f"9-Slice · {asset_id} ({body.left}/{body.right}/{body.top}/{body.bottom})",
                primary_sha256=res["manifest"]["preview_sha256"],
                urls={
                    "preview_url": preview_url,
                    "source_url": source_url,
                    "manifest_url": manifest_url,
                },
                manifest=res["manifest"],
            )
            broker.publish("package_created", pkg)
            return {
                "slice_id": res["slice_id"],
                "source_url": source_url,
                "preview_url": preview_url,
                "manifest_url": manifest_url,
                "manifest": res["manifest"],
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/nine-slice/{slice_id}/{kind}")
    def download_nine_slice(slice_id: str, kind: str) -> Response:
        if not SAFE_ID_RE.match(slice_id) or kind not in {"source", "preview", "manifest"}:
            raise HTTPException(status_code=404, detail="Not found")
        if kind == "source":
            filename, media = f"{slice_id}_source.png", "image/png"
        elif kind == "preview":
            filename, media = f"{slice_id}_preview.png", "image/png"
        else:
            filename, media = f"{slice_id}.json", "application/json; charset=utf-8"
        path = store.exports_dir / "nine_slice" / slice_id / filename
        if not path.is_file():
            raise HTTPException(status_code=404, detail="9-slice file missing")
        return Response(
            content=path.read_bytes(),
            media_type=media,
            headers={"Content-Disposition": f'attachment; filename="{path.name}"'},
        )

    @app.post("/api/assets/{asset_id}/replay", status_code=202)
    def replay_asset(asset_id: str, body: Optional[ReplayRequest] = None) -> Dict[str, Any]:
        """Replay/regenerate an asset from its PNG or DB provenance verbatim.

        Original asset PNG, DB, and export manifest metadata remain untouched.
        Legacy prompts in any language replay verbatim without requiring an override;
        optional `prompt_override` / `negative_prompt_override` are also supported.
        """
        req = body or ReplayRequest()
        if req.style not in SUPPORTED_STYLES:
            raise HTTPException(status_code=400, detail=f"Unsupported style: {req.style}")
        try:
            asset = store.get_asset(asset_id)
            proj = store.get_project(asset["project_id"])
            raw_png = store.read_blob_verified(asset["file_hash"])
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        png_prov = read_png_provenance(raw_png)
        gen_params = asset.get("generation_params") or {}
        fallback_eff: Dict[str, Any] = {
            "prompt_raw": asset["prompt_raw"],
            "prompt_sent": asset["prompt_sent"],
            "negative_prompt": str(gen_params.get("negative_prompt", "")),
        }
        if "negative_prompt_raw" in gen_params:
            fallback_eff["negative_prompt_raw"] = str(gen_params.get("negative_prompt_raw", ""))
        prov_source: Dict[str, Any] = png_prov or {
            "original_prompts": {
                "prompt_raw": asset["prompt_raw"],
                "negative_prompt_raw": str(
                    gen_params["negative_prompt_raw"]
                    if "negative_prompt_raw" in gen_params
                    else gen_params.get("negative_prompt", "")
                ),
            },
            "effective_prompts": fallback_eff,
            "generation": {
                "seed": asset["seed"],
                "steps": gen_params.get("steps"),
            },
            "model": {"id": asset["model"]},
        }
        try:
            replay_prompt, replay_neg = prepare_replay_prompts(
                prov_source,
                prompt_override=req.prompt_override,
                negative_prompt_override=req.negative_prompt_override,
            )
            effective_prompt = (
                f"{replay_prompt}, {proj['style_keywords']}".strip(", ")
                if proj["style_keywords"] and req.prompt_override is not None
                else replay_prompt
            )
            validate_model_prompts(
                prompt=effective_prompt,
                negative_prompt=replay_neg,
                context="replay",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        gen_meta = prov_source.get("generation") if isinstance(prov_source.get("generation"), dict) else {}
        model_meta = prov_source.get("model") if isinstance(prov_source.get("model"), dict) else {}
        replay_seed = req.seed if req.seed is not None else int(gen_meta.get("seed") or asset["seed"] or 42)
        replay_steps = req.steps if req.steps is not None else gen_meta.get("steps")
        replay_model = req.model_id or model_meta.get("id") or asset.get("model")

        job_type = "concept"
        if asset["kind"] == "pose" and asset.get("parent_version_id") and asset.get("action"):
            job_type = "pose"
        elif asset["kind"] == "edit" and asset.get("parent_version_id") and asset.get("mask_box"):
            job_type = "inpaint"

        job_req = JobCreateRequest(
            job_type=job_type,
            character_id=asset.get("character_id"),
            prompt=replay_prompt,
            negative_prompt=replay_neg,
            style=req.style,
            seed=replay_seed,
            model_id=replay_model if replay_model not in {"external", "local_png"} else None,
            steps=int(replay_steps) if replay_steps is not None else None,
            source_asset_id=asset.get("parent_version_id") if job_type == "inpaint" else None,
            master_asset_id=store.resolve_pose_master_asset_id(asset) if job_type == "pose" else None,
            reference_frame_id=asset.get("reference_frame_id") if job_type == "pose" else None,
            action=asset.get("action") if job_type == "pose" else None,
            strength=req.strength,
            mask_box=asset.get("mask_box") if job_type == "inpaint" else None,
            feather_px=int(asset.get("feather_px") or 0),
        )
        try:
            _validate_job_lineage(asset["project_id"], job_req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        def _resolve_prev_translation() -> Optional[Dict[str, Any]]:
            if isinstance(png_prov, dict):
                if isinstance(png_prov.get("prompt_translation"), dict):
                    return png_prov["prompt_translation"]
                replay_blk = png_prov.get("replay")
                if isinstance(replay_blk, dict) and isinstance(replay_blk.get("prompt_translation"), dict):
                    return replay_blk["prompt_translation"]
            if isinstance(gen_params.get("prompt_translation"), dict):
                return gen_params["prompt_translation"]
            return None

        def _field_already_translated(trans_meta: Optional[Dict[str, Any]], field: str) -> bool:
            if not isinstance(trans_meta, dict):
                return False
            if trans_meta.get(f"{field}_translated") is True:
                return True
            return trans_meta.get(f"{field}_status") == "skipped_already_effective"

        prev_trans = _resolve_prev_translation()
        already_translated_prompt = bool(
            req.prompt_override is None and _field_already_translated(prev_trans, "prompt")
        )
        already_translated_neg = bool(
            req.negative_prompt_override is None and _field_already_translated(prev_trans, "negative_prompt")
        )

        orig_prompts_blk = (
            prov_source.get("original_prompts")
            if isinstance(prov_source.get("original_prompts"), dict)
            else {}
        )
        eff_prompts_blk = (
            prov_source.get("effective_prompts")
            if isinstance(prov_source.get("effective_prompts"), dict)
            else {}
        )
        legacy_prov_blk = (
            prov_source.get("provenance")
            if isinstance(prov_source.get("provenance"), dict)
            else {}
        )
        if req.prompt_override is not None:
            orig_raw_prompt = req.prompt_override
        else:
            orig_raw_prompt = replay_prompt
            for cand in (
                orig_prompts_blk.get("prompt_raw"),
                eff_prompts_blk.get("prompt_raw"),
                legacy_prov_blk.get("prompt_raw"),
                asset.get("prompt_raw"),
            ):
                if cand is not None and str(cand) != "":
                    orig_raw_prompt = str(cand)
                    break

        if req.negative_prompt_override is not None:
            orig_raw_neg = req.negative_prompt_override
        else:
            orig_raw_neg = replay_neg
            for cand in (
                orig_prompts_blk.get("negative_prompt_raw"),
                eff_prompts_blk.get("negative_prompt_raw"),
                legacy_prov_blk.get("negative_prompt_raw"),
                gen_params.get("negative_prompt_raw"),
            ):
                if cand is not None:
                    orig_raw_neg = str(cand)
                    break

        pose_action = str(asset.get("action") or "")
        should_apply_pose_prompt = (
            job_type != "pose"
            or req.prompt_override is not None
            or not is_pose_prompt_wrapped(pose_action, replay_prompt)
        )
        should_apply_pose_negative = (
            job_type != "pose"
            or req.negative_prompt_override is not None
            or not is_pose_negative_wrapped(pose_action, replay_neg)
        )

        job = store.create_job(
            asset["project_id"],
            job_req.job_type,
            {**job_req.model_dump(), "replay_of_asset_id": asset_id},
            character_id=asset.get("character_id"),
        )
        broker.publish("job_updated", job)
        job_executor.submit(
            _run_job_background,
            job["job_id"],
            proj,
            job_req,
            skip_prompt_translation=already_translated_prompt,
            skip_negative_translation=already_translated_neg,
            append_style_keywords=(req.prompt_override is not None),
            apply_pose_prompt=should_apply_pose_prompt,
            apply_pose_negative=should_apply_pose_negative,
            original_prompt_raw=orig_raw_prompt,
            original_negative_raw=orig_raw_neg,
        )
        return job

    @app.post("/api/projects/{project_id}/jobs", status_code=202)
    def create_job(project_id: str, body: JobCreateRequest) -> Dict[str, Any]:
        if body.style not in SUPPORTED_STYLES:
            raise HTTPException(status_code=400, detail=f"Unsupported style: {body.style}")
        try:
            proj = store.get_project(project_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        effective_prompt = (
            f"{body.prompt}, {proj['style_keywords']}".strip(", ")
            if proj["style_keywords"]
            else body.prompt
        )
        try:
            validate_model_prompts(
                prompt=effective_prompt,
                negative_prompt=body.negative_prompt,
                context=body.job_type,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            effective_cid = _validate_job_lineage(project_id, body)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        job = store.create_job(
            project_id,
            body.job_type,
            body.model_dump(),
            character_id=effective_cid,
        )
        broker.publish("job_updated", job)
        job_executor.submit(_run_job_background, job["job_id"], proj, body)
        return job

    @app.get("/api/jobs")
    def list_jobs(
        project_id: Optional[str] = Query(default=None),
        limit: Optional[int] = Query(default=None, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> Dict[str, Any]:
        total = store.count_jobs(project_id=project_id)
        items = store.list_jobs(project_id=project_id, limit=limit, offset=offset)
        return {
            "jobs": items,
            "total": total,
            "limit": limit,
            "offset": offset,
            "has_more": (offset + len(items)) < total,
        }

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> Dict[str, Any]:
        try:
            return store.get_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> Dict[str, Any]:
        try:
            cancelled = store.cancel_job(job_id)
            broker.publish("job_updated", cancelled)
            return cancelled
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    def _job_create_request_from_stored_job(orig_job: Dict[str, Any]) -> JobCreateRequest:
        payload = dict(orig_job.get("payload") or {})
        mask_b64 = payload.get("mask_b64")
        if not mask_b64 and payload.get("mask_blob_hash"):
            mask_bytes = store.read_blob_verified(str(payload["mask_blob_hash"]))
            mask_b64 = base64.b64encode(mask_bytes).decode("ascii")
        pose_skel_b64 = payload.get("pose_skeleton_b64")
        if not pose_skel_b64 and payload.get("pose_skeleton_blob_hash"):
            skel_bytes = store.read_blob_verified(str(payload["pose_skeleton_blob_hash"]))
            pose_skel_b64 = base64.b64encode(skel_bytes).decode("ascii")
        req_kwargs: Dict[str, Any] = {
            "job_type": str(payload.get("job_type") or orig_job["job_type"]),
            "character_id": (
                payload.get("character_id")
                if payload.get("character_id") is not None
                else orig_job.get("character_id")
            ),
            "prompt": str(payload.get("prompt") or ""),
            "negative_prompt": str(payload.get("negative_prompt") or ""),
            "style": str(payload.get("style") or "painterly"),
            "seed": int(payload.get("seed") if payload.get("seed") is not None else 42),
            "model_id": payload.get("model_id"),
            "width": payload.get("width"),
            "height": payload.get("height"),
            "steps": payload.get("steps"),
            "source_asset_id": payload.get("source_asset_id"),
            "master_asset_id": payload.get("master_asset_id"),
            "reference_frame_id": payload.get("reference_frame_id"),
            "action": payload.get("action"),
            "strength": float(payload.get("strength") if payload.get("strength") is not None else 0.55),
            "pose_skeleton_b64": pose_skel_b64,
            "controlnet_model": payload.get("controlnet_model"),
            "controlnet_scale": float(
                payload.get("controlnet_scale") if payload.get("controlnet_scale") is not None else 0.75
            ),
            "ip_adapter_repo": payload.get("ip_adapter_repo"),
            "ip_adapter_weight": payload.get("ip_adapter_weight"),
            "ip_adapter_scale": float(
                payload.get("ip_adapter_scale") if payload.get("ip_adapter_scale") is not None else 0.6
            ),
            "mask_box": payload.get("mask_box"),
            "mask_b64": mask_b64,
            "feather_px": int(payload.get("feather_px") if payload.get("feather_px") is not None else 0),
        }
        return JobCreateRequest(**req_kwargs)

    @app.post("/api/jobs/{job_id}/retry", status_code=202)
    def retry_job(job_id: str) -> Dict[str, Any]:
        try:
            orig = store.get_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        existing_retry_id = orig.get("retried_to_job_id")
        if existing_retry_id:
            try:
                return store.get_job(str(existing_retry_id))
            except KeyError:
                pass

        if orig["status"] not in {"failed", "cancelled"}:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Cannot retry job {job_id} in status {orig['status']!r} "
                    "(only 'failed' or 'cancelled' jobs can be retried)"
                ),
            )

        try:
            proj = store.get_project(orig["project_id"])
            job_req = _job_create_request_from_stored_job(orig)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if job_req.style not in SUPPORTED_STYLES:
            raise HTTPException(status_code=400, detail=f"Unsupported style: {job_req.style}")

        effective_prompt = (
            f"{job_req.prompt}, {proj['style_keywords']}".strip(", ")
            if proj["style_keywords"]
            else job_req.prompt
        )
        try:
            validate_model_prompts(
                prompt=effective_prompt,
                negative_prompt=job_req.negative_prompt,
                context=job_req.job_type,
            )
            _validate_job_lineage(orig["project_id"], job_req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            retried_job, created = store.retry_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        if created:
            broker.publish("job_updated", store.get_job(job_id))
            broker.publish("job_updated", retried_job)
            job_executor.submit(_run_job_background, retried_job["job_id"], proj, job_req)
        return retried_job

    @app.get("/api/events")
    async def sse_events(
        request: FastAPIRequest,
        last_event_id: Optional[str] = Query(default=None),
    ) -> StreamingResponse:
        raw_last = request.headers.get("last-event-id") or last_event_id
        since_id: Optional[int] = None
        if raw_last is not None:
            try:
                parsed_id = int(raw_last.strip())
                if parsed_id >= 0:
                    since_id = parsed_id
            except ValueError:
                since_id = None
        sub = broker.subscribe()
        _, async_queue = sub

        async def event_stream():
            try:
                yield "retry: 3000\n\n"
                connected_payload = json.dumps(
                    {"status": "ok", "latest_event_id": broker.latest_event_id},
                    ensure_ascii=False,
                )
                yield f"event: connected\ndata: {connected_payload}\n\n"
                replayed_max = since_id if since_id is not None else -1
                if since_id is not None:
                    for missed in broker.replay_since(since_id):
                        replayed_max = max(replayed_max, int(missed["id"]))
                        yield (
                            f"id: {missed['id']}\n"
                            f"event: {missed['event']}\n"
                            f"data: {json.dumps(missed['data'], ensure_ascii=False)}\n\n"
                        )
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        msg = await asyncio.wait_for(async_queue.get(), timeout=15.0)
                        if since_id is not None and int(msg["id"]) <= replayed_max:
                            continue
                        yield (
                            f"id: {msg['id']}\n"
                            f"event: {msg['event']}\n"
                            f"data: {json.dumps(msg['data'], ensure_ascii=False)}\n\n"
                        )
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
            finally:
                broker.unsubscribe(sub)

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="AssetLoom Studio FastAPI Backend")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18780)
    parser.add_argument("--data-dir", type=Path, default=Path(".local-reference/phase1-data"))
    parser.add_argument("--gpu-worker-url", default="http://127.0.0.1:18770")
    parser.add_argument(
        "--gpu-worker-token",
        default=os.environ.get("ASSETLOOM_WORKER_TOKEN"),
        help="Optional shared Bearer token for authenticating with GPU Worker.",
    )
    args = parser.parse_args(argv)
    if args.host not in LOOPBACK_HOSTNAMES:
        raise SystemExit(f"Refusing to bind non-loopback host: {args.host!r}")
    import uvicorn

    app = create_app(
        data_dir=args.data_dir,
        gpu_worker_url=args.gpu_worker_url,
        gpu_worker_token=args.gpu_worker_token,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

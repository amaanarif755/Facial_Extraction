"""Stateless FastAPI ML & Telemetry API backing the Next.js/Vercel FaceFind frontend."""

from __future__ import annotations

import base64
import gc
import io
import os
import threading
import time
from typing import Any, Sequence

import numpy as np
from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

from facefind.analytics import (
    delete_feedback_row,
    detect_device_and_bot,
    fetch_admin_feedback,
    fetch_admin_table_csv,
    fetch_public_product_metrics,
    is_admin_configured,
    is_telemetry_enabled,
    new_session_id,
    sanitize_utm_source,
    set_feedback_approved,
    submit_feedback,
    track_event,
    verify_admin_pin,
)
from facefind.config import (
    CULRAV_25_NPZ_PATH,
    CULRAV_25_THUMBS_PATH,
    CULRAV_26_NPZ_PATH,
    CULRAV_26_PKL_PATH,
    CULRAV_26_THUMBS_PATH,
    DATABASES_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_PRIVACY_CONTACT,
    DEFAULT_PUBLIC_APP_URL,
    MAX_REVIEW_CHARS,
    MAX_SELFIE_FILES,
    MAX_THRESHOLD,
    MIN_THRESHOLD,
    PRIMARY_ENGINE,
    PUBLIC_PROOF_MIN_SEARCHES,
    THUMBNAIL_MAX_SIZE,
    get_config_value,
    get_drive_url_for_mode,
)
from facefind.matcher import (
    FaceIndex,
    calibrate_threshold_for_engine,
    find_matches,
    load_face_index,
    split_folder_and_name,
)
from facefind.vision import (
    _scale_bbox_to_image,
    assess_selfie_quality,
    build_matches_zip,
    crop_face_preview,
    extract_selfie_embeddings,
    load_face_models,
    load_thumbnails_from_sqlite,
)

MODE_CULRAV_25 = "Culrav '25"
MODE_CULRAV_26 = "Culrav '26"
DEFAULT_MAX_RESULTS = 40

SENSITIVITY_PRESETS: dict[str, float] = {
    "Strict (Closest Matches Only)": 0.55,
    "Balanced (Recommended)": 0.66,
    "Wide Search (Stage / Drama / Low-Light)": 0.72,
}

# Limit parallel ONNX inferences to protect RAM during burst fest traffic
_ONNX_SEMAPHORE = threading.Semaphore(2)
_ENGINE_LOCK = threading.Lock()
_INDEX_LOCK = threading.Lock()

_ENGINE_CACHE: dict[str, dict[str, Any]] = {}
_INDEX_CACHE: dict[str, FaceIndex] = {}


def _resolve_culrav25_path() -> str | None:
    if os.path.exists(CULRAV_25_NPZ_PATH):
        return CULRAV_25_NPZ_PATH
    if os.path.exists(DEFAULT_DB_PATH):
        return DEFAULT_DB_PATH
    return None


def _resolve_culrav26_path() -> str | None:
    candidates = [
        CULRAV_26_NPZ_PATH,
        os.path.join(DATABASES_DIR, CULRAV_26_PKL_PATH),
        CULRAV_26_PKL_PATH,
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _resolve_mode_assets(mode: str) -> tuple[str | None, str | None]:
    if mode == MODE_CULRAV_25:
        return _resolve_culrav25_path(), CULRAV_25_THUMBS_PATH
    if mode == MODE_CULRAV_26:
        return _resolve_culrav26_path(), CULRAV_26_THUMBS_PATH
    return None, None


def get_cached_engine(engine_name: str = PRIMARY_ENGINE) -> dict[str, Any]:
    with _ENGINE_LOCK:
        if engine_name not in _ENGINE_CACHE:
            _ENGINE_CACHE.clear()
            _ENGINE_CACHE[engine_name] = load_face_models(engine_name=engine_name)
        return _ENGINE_CACHE[engine_name]


def get_cached_index(db_path: str) -> FaceIndex:
    with _INDEX_LOCK:
        if db_path not in _INDEX_CACHE:
            _INDEX_CACHE.clear()
            idx = load_face_index(db_path)
            idx.get_faiss_index()
            _INDEX_CACHE[db_path] = idx
        return _INDEX_CACHE[db_path]


def _pil_to_jpeg_uri(pil_img: Image.Image, quality: int = 84) -> str:
    buf = io.BytesIO()
    rgb = pil_img.convert("RGB") if pil_img.mode != "RGB" else pil_img
    rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _hydrate_matches_payload(
    matches: Sequence[dict[str, Any]],
    threshold_used: float,
    thumbs_db_path: str | None,
) -> list[dict[str, Any]]:
    high_conf_cutoff = max(0.42, threshold_used - 0.10)
    thumbs_map: dict[str, bytes] = {}
    if thumbs_db_path and os.path.exists(thumbs_db_path) and matches:
        thumbs_map = load_thumbnails_from_sqlite(thumbs_db_path, [m["path"] for m in matches])

    hydrated: list[dict[str, Any]] = []
    for match in matches:
        path = str(match["path"])
        bbox = match.get("bbox")
        score_pct = float(match["score_percent"])
        distance = float(match["distance"])
        folder, file_name = split_folder_and_name(path)

        preview_uri: str | None = None
        zoom_uri: str | None = None
        bbox_pct: dict[str, float] | None = None

        raw_thumb = thumbs_map.get(path)
        pil_img: Image.Image | None = None
        src_shape: tuple[int, int] | None = None

        try:
            if raw_thumb:
                with Image.open(io.BytesIO(raw_thumb)) as im:
                    pil_img = im.convert("RGB")
            elif os.path.exists(path):
                with Image.open(path) as im:
                    orig_shape = (im.height, im.width)
                    pil_img = im.convert("RGB")
                    pil_img.thumbnail(THUMBNAIL_MAX_SIZE)
                scale_ref = max(orig_shape)
                if scale_ref > 1600:
                    s = 1600.0 / scale_ref
                    src_shape = (int(orig_shape[0] * s), int(orig_shape[1] * s))
                else:
                    src_shape = orig_shape
        except Exception:
            pil_img = None

        if pil_img is not None:
            w_cur, h_cur = pil_img.size
            preview_uri = _pil_to_jpeg_uri(pil_img, quality=84)
            scaled = _scale_bbox_to_image(bbox, w_cur, h_cur, source_shape=src_shape)
            if scaled is not None and w_cur > 0 and h_cur > 0:
                x1, y1, x2, y2 = scaled
                bbox_pct = {
                    "left": round((x1 / w_cur) * 100.0, 2),
                    "top": round((y1 / h_cur) * 100.0, 2),
                    "width": round(((x2 - x1) / w_cur) * 100.0, 2),
                    "height": round(((y2 - y1) / h_cur) * 100.0, 2),
                }
            if bbox is not None:
                try:
                    cropped = crop_face_preview(pil_img, bbox, source_shape=src_shape)
                    zoom_uri = _pil_to_jpeg_uri(cropped, quality=84)
                except Exception:
                    zoom_uri = None

        hydrated.append(
            {
                "path": path,
                "folder": folder,
                "file_name": file_name,
                "distance": round(distance, 4),
                "score_percent": score_pct,
                "tier": "best" if distance <= high_conf_cutoff else "possible",
                "bbox": bbox,
                "bbox_pct": bbox_pct,
                "vector_idx": match.get("vector_idx"),
                "preview_b64": preview_uri,
                "zoom_b64": zoom_uri,
            }
        )
    return hydrated


def _bytes_to_upload_buffer(raw_bytes: bytes, filename: str) -> io.BytesIO:
    buf = io.BytesIO(raw_bytes)
    buf.name = filename or "selfie.jpg"  # type: ignore[attr-defined]
    buf.size = len(raw_bytes)  # type: ignore[attr-defined]
    return buf


def _request_device_and_bot(request: Request) -> tuple[str, bool]:
    return detect_device_and_bot(request.headers)


def _require_admin(x_admin_pin: str | None) -> None:
    if not is_admin_configured():
        raise HTTPException(
            status_code=503,
            detail="Admin moderation requires ANALYTICS_PIN and SUPABASE_SERVICE_ROLE_KEY.",
        )
    if not x_admin_pin or not verify_admin_pin(x_admin_pin):
        raise HTTPException(status_code=401, detail="Invalid admin PIN.")


class EventRequest(BaseModel):
    session_id: str = Field(default_factory=new_session_id)
    search_id: str | None = None
    event_name: str
    mode: str | None = None
    is_sample_demo: bool = False
    preset: str | None = None
    probe_count: int | None = None
    threshold: float | None = None
    matches_count: int | None = None
    top_score: float | None = None
    matched_folders: list[str] | None = None
    zero_match: bool | None = None
    search_ms: float | None = None
    boost_used: bool = False
    action_target: str | None = None
    utm_source: str | None = None


class BoostRequest(BaseModel):
    mode: str = MODE_CULRAV_25
    threshold: float = 0.66
    selfie_vectors: list[list[float]]
    confirmed_vector_idx: int
    session_id: str = Field(default_factory=new_session_id)
    search_id: str | None = None
    utm_source: str | None = None


class ZipRequest(BaseModel):
    mode: str = MODE_CULRAV_25
    paths: list[str]


class FeedbackRequest(BaseModel):
    session_id: str = Field(default_factory=new_session_id)
    search_id: str
    mode: str = MODE_CULRAV_25
    verdict: str
    reason_tag: str | None = None
    event_folder: str | None = None
    rating: int = Field(ge=1, le=5)
    review_text: str | None = Field(default=None, max_length=MAX_REVIEW_CHARS)
    utm_source: str | None = None


class AdminPinRequest(BaseModel):
    pin: str


class AdminApproveRequest(BaseModel):
    approved: bool


_raw_origins = get_config_value("ALLOWED_ORIGINS", "*")
_allowed_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()] or ["*"]

app = FastAPI(title="FaceFind Neural Search API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    c25, _ = _resolve_mode_assets(MODE_CULRAV_25)
    c26, _ = _resolve_mode_assets(MODE_CULRAV_26)
    return {
        "ok": True,
        "engine": PRIMARY_ENGINE,
        "modes": {
            MODE_CULRAV_25: {"ready": c25 is not None},
            MODE_CULRAV_26: {"ready": c26 is not None},
        },
        "telemetry_enabled": is_telemetry_enabled(),
        "admin_configured": is_admin_configured(),
    }


@app.get("/api/config")
def get_public_config() -> dict[str, Any]:
    c25_path, c25_thumbs = _resolve_mode_assets(MODE_CULRAV_25)
    c26_path, c26_thumbs = _resolve_mode_assets(MODE_CULRAV_26)
    return {
        "modes": [
            {
                "id": MODE_CULRAV_25,
                "label": MODE_CULRAV_25,
                "ready": c25_path is not None,
                "has_thumbnails": bool(c25_thumbs and os.path.exists(c25_thumbs)),
                "drive_url": get_drive_url_for_mode(MODE_CULRAV_25),
            },
            {
                "id": MODE_CULRAV_26,
                "label": MODE_CULRAV_26,
                "ready": c26_path is not None,
                "has_thumbnails": bool(c26_thumbs and os.path.exists(c26_thumbs)),
                "drive_url": get_drive_url_for_mode(MODE_CULRAV_26),
            },
        ],
        "presets": SENSITIVITY_PRESETS,
        "min_threshold": MIN_THRESHOLD,
        "max_threshold": MAX_THRESHOLD,
        "default_max_results": DEFAULT_MAX_RESULTS,
        "public_proof_min_searches": PUBLIC_PROOF_MIN_SEARCHES,
        "public_app_url": get_config_value("PUBLIC_APP_URL", DEFAULT_PUBLIC_APP_URL),
        "privacy_contact": get_config_value("PRIVACY_CONTACT", DEFAULT_PRIVACY_CONTACT),
        "admin_configured": is_admin_configured(),
    }


@app.post("/api/event")
def log_client_event(body: EventRequest, request: Request) -> dict[str, Any]:
    device_type, is_bot = _request_device_and_bot(request)
    if is_bot:
        return {"ok": True, "ignored": True}
    sent = track_event(
        session_id=body.session_id,
        search_id=body.search_id,
        event_name=body.event_name,
        mode=body.mode,
        is_sample_demo=body.is_sample_demo,
        preset=body.preset,
        probe_count=body.probe_count,
        threshold=body.threshold,
        matches_count=body.matches_count,
        top_score=body.top_score,
        matched_folders=body.matched_folders,
        zero_match=body.zero_match,
        search_ms=body.search_ms,
        boost_used=body.boost_used,
        action_target=body.action_target,
        utm_source=sanitize_utm_source(body.utm_source),
        device_type=device_type,
    )
    return {"ok": True, "queued": sent}


@app.post("/api/check-selfie")
async def check_selfie_quality(
    request: Request,
    file: UploadFile = File(...),
    mode: str = Form(MODE_CULRAV_25),
    session_id: str = Form(""),
    utm_source: str = Form(""),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded selfie file is empty.")

    with _ONNX_SEMAPHORE:
        engine = get_cached_engine(PRIMARY_ENGINE)
        report = assess_selfie_quality(raw_bytes, loaded_engine=engine)

    device_type, is_bot = _request_device_and_bot(request)
    if not is_bot and session_id:
        track_event(
            session_id=session_id,
            event_name="selfie_checked",
            mode=mode,
            is_sample_demo=False,
            action_target="passed" if report.get("ok") else "failed",
            utm_source=sanitize_utm_source(utm_source),
            device_type=device_type,
        )
    return report


@app.post("/api/search")
async def search_photos(
    request: Request,
    files: list[UploadFile] = File(...),
    mode: str = Form(MODE_CULRAV_25),
    threshold: float = Form(0.66),
    preset: str = Form("Balanced (Recommended)"),
    session_id: str = Form(""),
    utm_source: str = Form(""),
) -> dict[str, Any]:
    db_path, thumbs_db_path = _resolve_mode_assets(mode)
    if not db_path:
        raise HTTPException(status_code=404, detail=f"Archive for '{mode}' is not available on this server.")

    buffers: list[io.BytesIO] = []
    for up in files[:MAX_SELFIE_FILES]:
        raw = await up.read()
        if raw:
            buffers.append(_bytes_to_upload_buffer(raw, up.filename or "selfie.jpg"))
    if not buffers:
        raise HTTPException(status_code=400, detail="Please upload at least one selfie image.")

    sid = session_id.strip() or new_session_id()
    clean_utm = sanitize_utm_source(utm_source)
    device_type, is_bot = _request_device_and_bot(request)

    try:
        database = get_cached_index(db_path)
        active_engine = database.engine or PRIMARY_ENGINE

        with _ONNX_SEMAPHORE:
            loaded_engine = get_cached_engine(active_engine)
            selfie_vectors = extract_selfie_embeddings(
                buffers,
                loaded_engine=loaded_engine,
                engine_name=active_engine,
            )

        effective_threshold = calibrate_threshold_for_engine(float(threshold), active_engine)
        t0 = time.perf_counter()
        matches = find_matches(
            selfie_embeddings=selfie_vectors,
            database=database,
            threshold=effective_threshold,
            top_n=DEFAULT_MAX_RESULTS,
            verify_paths=False,
            use_cohort_zscore=(len(database) >= 150),
            min_zscore=2.5,
        )
        search_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        buffers.clear()
        gc.collect()

    hydrated = _hydrate_matches_payload(matches, effective_threshold, thumbs_db_path)
    matched_folders: list[str] = []
    for item in hydrated:
        if item["folder"] not in matched_folders:
            matched_folders.append(item["folder"])

    all_folders = sorted({split_folder_and_name(p)[0] for p in database.paths})
    search_id = str(time.time_ns())

    if not is_bot:
        track_event(
            session_id=sid,
            search_id=search_id,
            event_name="search_completed",
            mode=mode,
            is_sample_demo=False,
            preset=preset,
            probe_count=max(1, len(files[:MAX_SELFIE_FILES])),
            threshold=effective_threshold,
            matches_count=len(hydrated),
            top_score=hydrated[0]["score_percent"] if hydrated else 0.0,
            matched_folders=matched_folders,
            zero_match=(len(hydrated) == 0),
            search_ms=search_ms,
            utm_source=clean_utm,
            device_type=device_type,
        )

    return {
        "search_id": search_id,
        "session_id": sid,
        "mode": mode,
        "threshold": effective_threshold,
        "vectors_total": len(database),
        "search_ms": search_ms,
        "folder_options": all_folders,
        "matches": hydrated,
        "selfie_vectors": [np.asarray(v, dtype=np.float32).tolist() for v in selfie_vectors],
    }


@app.post("/api/boost")
def boost_search(body: BoostRequest, request: Request) -> dict[str, Any]:
    db_path, thumbs_db_path = _resolve_mode_assets(body.mode)
    if not db_path:
        raise HTTPException(status_code=404, detail=f"Archive for '{body.mode}' is unavailable.")
    if not body.selfie_vectors:
        raise HTTPException(status_code=400, detail="Prior selfie_vectors are required.")

    database = get_cached_index(db_path)
    idx = int(body.confirmed_vector_idx)
    if idx < 0 or idx >= len(database):
        raise HTTPException(status_code=400, detail="Invalid confirmed_vector_idx.")

    prior_vecs = [np.asarray(v, dtype=np.float32) for v in body.selfie_vectors]
    confirmed_vec = database.embeddings[idx]
    boosted_vecs = prior_vecs + [confirmed_vec]

    t0 = time.perf_counter()
    matches = find_matches(
        selfie_embeddings=boosted_vecs,
        database=database,
        threshold=float(body.threshold),
        top_n=DEFAULT_MAX_RESULTS,
        verify_paths=False,
        use_cohort_zscore=(len(database) >= 150),
        min_zscore=2.5,
    )
    boost_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    hydrated = _hydrate_matches_payload(matches, float(body.threshold), thumbs_db_path)

    device_type, is_bot = _request_device_and_bot(request)
    if not is_bot:
        track_event(
            session_id=body.session_id,
            search_id=body.search_id,
            event_name="match_boosted",
            mode=body.mode,
            is_sample_demo=False,
            matches_count=len(hydrated),
            search_ms=boost_ms,
            boost_used=True,
            utm_source=sanitize_utm_source(body.utm_source),
            device_type=device_type,
        )

    return {
        "search_id": str(time.time_ns()),
        "mode": body.mode,
        "threshold": float(body.threshold),
        "search_ms": boost_ms,
        "vectors_total": len(database),
        "matches": hydrated,
        "selfie_vectors": [np.asarray(v, dtype=np.float32).tolist() for v in boosted_vecs],
    }


@app.post("/api/zip")
def download_matches_zip(body: ZipRequest) -> Response:
    db_path, thumbs_db_path = _resolve_mode_assets(body.mode)
    if not db_path:
        raise HTTPException(status_code=404, detail=f"Archive for '{body.mode}' is unavailable.")

    database = get_cached_index(db_path)
    allowed_paths = set(database.paths)
    safe_matches = [{"path": p} for p in body.paths[:DEFAULT_MAX_RESULTS] if p in allowed_paths]
    if not safe_matches:
        raise HTTPException(status_code=400, detail="No valid matched photo paths supplied.")

    thumbs_map: dict[str, bytes] | None = None
    if thumbs_db_path and os.path.exists(thumbs_db_path):
        thumbs_map = load_thumbnails_from_sqlite(thumbs_db_path, [m["path"] for m in safe_matches]) or None

    zip_bytes = build_matches_zip(safe_matches, memory_thumbnails=thumbs_map)
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="facefind_matched_photos.zip"'},
    )


@app.get("/api/metrics")
def get_metrics(target_mode: str | None = Query(default=None)) -> dict[str, Any]:
    clean_mode = None if not target_mode or target_mode == "All Real Traffic" else target_mode
    return fetch_public_product_metrics(target_mode=clean_mode)


@app.post("/api/feedback")
def post_feedback(body: FeedbackRequest, request: Request) -> dict[str, Any]:
    device_type, _ = _request_device_and_bot(request)
    ok, msg = submit_feedback(
        session_id=body.session_id,
        search_id=body.search_id,
        mode=body.mode,
        verdict=body.verdict,
        reason_tag=body.reason_tag,
        event_folder=body.event_folder,
        rating=body.rating,
        review_text=body.review_text,
        utm_source=sanitize_utm_source(body.utm_source),
        device_type=device_type,
    )
    return {"ok": ok, "message": msg}


@app.post("/api/admin/verify")
def admin_verify(body: AdminPinRequest) -> dict[str, Any]:
    _require_admin(body.pin)
    return {"ok": True}


@app.get("/api/admin/feedback")
def admin_list_feedback(
    mode: str | None = Query(default=None),
    limit: int = Query(default=120, ge=1, le=500),
    x_admin_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_admin(x_admin_pin)
    return {"rows": fetch_admin_feedback(limit=limit, mode_filter=mode)}


@app.patch("/api/admin/feedback/{row_id}")
def admin_set_approved(
    row_id: int,
    body: AdminApproveRequest,
    x_admin_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_admin(x_admin_pin)
    ok = set_feedback_approved(row_id, approved=body.approved)
    return {"ok": ok}


@app.delete("/api/admin/feedback/{row_id}")
def admin_delete_feedback(
    row_id: int,
    x_admin_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_admin(x_admin_pin)
    ok = delete_feedback_row(row_id)
    return {"ok": ok}


@app.get("/api/admin/export/{table}")
def admin_export_csv(
    table: str,
    x_admin_pin: str | None = Header(default=None),
) -> Response:
    _require_admin(x_admin_pin)
    if table not in ("events", "feedback"):
        raise HTTPException(status_code=400, detail="Unsupported table.")
    csv_text = fetch_admin_table_csv(table)
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="facefind_{table}.csv"'},
    )

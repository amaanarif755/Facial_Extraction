"""Image preprocessing, selfie quality gate, InsightFace inference, and SQLite preview store."""

from __future__ import annotations

import gc
import io
import os
import sqlite3
import warnings
import zipfile
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps

from facefind.config import (
    ARCHIVE_PREVIEW_MAX_SIZE,
    DET_SIZE_DEFAULT,
    DET_SIZE_DENSE,
    DET_SIZE_GROUP,
    INSIGHTFACE_DET_THRESH,
    INSIGHTFACE_GROUP_THRESH,
    INSIGHTFACE_MODEL,
    LEGACY_DETECTOR_BACKEND,
    LEGACY_ENGINE,
    LEGACY_MODEL_NAME,
    MAX_CLOUD_GALLERY_FILES,
    MAX_IMAGE_SIDE,
    PRIMARY_ENGINE,
    THUMBNAIL_MAX_SIZE,
)
from facefind.matcher import FaceIndex, normalize_posix_path, split_folder_and_name

warnings.filterwarnings("ignore", category=FutureWarning, module="insightface")

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")


def resize_image_if_needed(image: np.ndarray, max_side: int = MAX_IMAGE_SIDE) -> np.ndarray:
    """Downscale an image proportionally if its longest side exceeds max_side."""
    if image is None or image.size == 0:
        raise ValueError("Cannot resize an empty or invalid image.")

    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return image

    scale = max_side / float(longest)
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def decode_image_bytes(raw_bytes: bytes, max_side: int = MAX_IMAGE_SIDE) -> np.ndarray:
    """Decode uploaded image bytes safely using EXIF auto-rotation and JPEG draft scaling."""
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            if pil_img.format == "JPEG" and max(pil_img.size) > max_side * 2:
                pil_img.draft("RGB", (max_side * 2, max_side * 2))
            pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
            rgb = np.asarray(pil_img)
    except Exception as exc:
        raise ValueError("Could not decode image bytes (unsupported or corrupt file).") from exc

    if rgb.size == 0:
        raise ValueError("Could not decode image bytes (empty image).")

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return resize_image_if_needed(bgr, max_side=max_side)


def load_image_from_path(image_path: str | Path, max_side: int = MAX_IMAGE_SIDE) -> np.ndarray:
    """Read an image from disk with EXIF auto-rotation and resize for fast inference."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    return decode_image_bytes(path.read_bytes(), max_side=max_side)


def encode_thumbnail_jpeg(
    image_bgr: np.ndarray,
    max_size: tuple[int, int] = THUMBNAIL_MAX_SIZE,
    quality: int = 86,
) -> bytes:
    """Convert a BGR ndarray to compact RGB JPEG bytes for memory-safe gallery rendering."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    pil_img.thumbnail(max_size)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def enhance_low_light_bgr(image_bgr: np.ndarray) -> np.ndarray:
    """Apply gentle CLAHE luminance enhancement for dark stage/concert photography."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge((l_eq, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def init_thumbnail_db(db_path: str | Path) -> sqlite3.Connection:
    """Create or open a SQLite thumbnail archive storing tiny compressed preview JPEGs."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute(
        "CREATE TABLE IF NOT EXISTS thumbnails (file_path TEXT PRIMARY KEY, thumb BLOB NOT NULL)"
    )
    conn.commit()
    return conn


def save_thumbnail_record(conn: sqlite3.Connection, file_path: str, image_bgr: np.ndarray) -> None:
    """Store a compact ~10-20 KB preview thumbnail for a given archive path."""
    thumb = encode_thumbnail_jpeg(image_bgr, max_size=ARCHIVE_PREVIEW_MAX_SIZE, quality=72)
    conn.execute(
        "INSERT OR REPLACE INTO thumbnails (file_path, thumb) VALUES (?, ?)",
        (normalize_posix_path(file_path), thumb),
    )


def load_thumbnails_from_sqlite(db_path: str | Path, paths: Sequence[str]) -> dict[str, bytes]:
    """Fetch only the requested matched thumbnails from SQLite without loading the whole archive."""
    path = Path(db_path)
    if not path.exists() or not paths:
        return {}

    norm_paths = list({normalize_posix_path(p) for p in paths})
    result: dict[str, bytes] = {}
    conn = sqlite3.connect(str(path))
    try:
        chunk_size = 200
        for i in range(0, len(norm_paths), chunk_size):
            batch = norm_paths[i : i + chunk_size]
            placeholders = ",".join("?" for _ in batch)
            rows = conn.execute(
                f"SELECT file_path, thumb FROM thumbnails WHERE file_path IN ({placeholders})",
                batch,
            ).fetchall()
            for fpath, blob in rows:
                result[fpath] = bytes(blob)
    finally:
        conn.close()
    return result


def _scale_bbox_to_image(
    bbox_norm_or_px: Sequence[int] | None,
    w_cur: int,
    h_cur: int,
    source_shape: tuple[int, int] | None = None,
) -> tuple[int, int, int, int] | None:
    """Scale an inference bbox into the current preview image's pixel bounds."""
    if bbox_norm_or_px is None or len(bbox_norm_or_px) != 4:
        return None
    x1, y1, x2, y2 = [int(v) for v in bbox_norm_or_px]
    if source_shape is not None and source_shape[0] > 0 and source_shape[1] > 0:
        sx = w_cur / float(source_shape[1])
        sy = h_cur / float(source_shape[0])
        x1, x2 = int(x1 * sx), int(x2 * sx)
        y1, y2 = int(y1 * sy), int(y2 * sy)
    elif max(x2, y2) > max(w_cur, h_cur):
        # Archive thumbnails come from MAX_IMAGE_SIDE inference coordinates without runtime shapes
        s = max(w_cur, h_cur) / float(MAX_IMAGE_SIDE)
        x1, x2 = int(x1 * s), int(x2 * s)
        y1, y2 = int(y1 * s), int(y2 * s)

    x1 = max(0, min(w_cur - 1, x1))
    y1 = max(0, min(h_cur - 1, y1))
    x2 = max(x1 + 1, min(w_cur - 1, x2))
    y2 = max(y1 + 1, min(h_cur - 1, y2))
    return x1, y1, x2, y2


def crop_face_preview(
    image_rgb: Image.Image,
    bbox_norm_or_px: Sequence[int] | None,
    source_shape: tuple[int, int] | None = None,
    pad_ratio: float = 0.75,
) -> Image.Image:
    """Return a clean zoomed-in face crop with head-and-shoulders padding."""
    w_cur, h_cur = image_rgb.size
    scaled = _scale_bbox_to_image(bbox_norm_or_px, w_cur, h_cur, source_shape=source_shape)
    if scaled is None:
        return image_rgb
    x1, y1, x2, y2 = scaled
    fw = max(1, x2 - x1)
    fh = max(1, y2 - y1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    side = max(fw, fh) * (1.0 + pad_ratio * 2.0)
    half = side / 2.0
    left = max(0, int(round(cx - half)))
    top = max(0, int(round(cy - half * 1.05)))
    right = min(w_cur, int(round(cx + half)))
    bottom = min(h_cur, int(round(cy + half * 0.95)))
    if right <= left + 4 or bottom <= top + 4:
        return image_rgb
    return image_rgb.crop((left, top, right, bottom))


def draw_face_box_overlay(
    image_rgb: Image.Image,
    bbox_norm_or_px: Sequence[int] | None,
    score_percent: float,
    source_shape: tuple[int, int] | None = None,
) -> Image.Image:
    """Draw a clean Apple-blue bounding box and match % pill on a PIL RGB preview image."""
    w_cur, h_cur = image_rgb.size
    scaled = _scale_bbox_to_image(bbox_norm_or_px, w_cur, h_cur, source_shape=source_shape)
    if scaled is None:
        return image_rgb
    x1, y1, x2, y2 = scaled

    rgb_arr = np.array(image_rgb, dtype=np.uint8)
    bgr_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)

    accent = (255, 151, 41)
    thickness = max(2, int(round(min(w_cur, h_cur) / 220)))
    cv2.rectangle(bgr_arr, (x1, y1), (x2, y2), accent, thickness, lineType=cv2.LINE_AA)

    label = f"{score_percent:.0f}%"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, min(0.75, w_cur / 900.0))
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, 1)
    pill_y1 = max(0, y1 - th - baseline - 8)
    pill_y2 = pill_y1 + th + baseline + 6
    pill_x2 = min(w_cur - 1, x1 + tw + 12)
    cv2.rectangle(bgr_arr, (x1, pill_y1), (pill_x2, pill_y2), accent, -1)
    cv2.putText(
        bgr_arr,
        label,
        (x1 + 6, pill_y2 - baseline - 2),
        font,
        font_scale,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    out_rgb = cv2.cvtColor(bgr_arr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(out_rgb)


def build_matches_zip(
    matches: Sequence[dict[str, Any]],
    memory_thumbnails: dict[str, bytes] | None = None,
    max_zip_bytes: int = 80 * 1024 * 1024,
) -> bytes:
    """Package matched photos into an in-memory ZIP archive within Cloud RAM limits."""
    buf = io.BytesIO()
    written_bytes = 0
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rank, match in enumerate(matches, start=1):
            path = match["path"]
            _, fname = split_folder_and_name(path)
            arcname = f"Rank_{rank:02d}_{fname}"

            payload: bytes | None = None
            if memory_thumbnails and path in memory_thumbnails:
                payload = memory_thumbnails[path]
            elif os.path.exists(path):
                file_size = os.path.getsize(path)
                if file_size <= 10 * 1024 * 1024 and written_bytes + file_size <= max_zip_bytes:
                    payload = Path(path).read_bytes()
                else:
                    img = load_image_from_path(path, max_side=MAX_IMAGE_SIDE)
                    payload = encode_thumbnail_jpeg(img, max_size=(1600, 1600), quality=90)

            if payload is None:
                continue
            if written_bytes + len(payload) > max_zip_bytes:
                break
            zf.writestr(arcname, payload)
            written_bytes += len(payload)

    return buf.getvalue()


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr
    return (arr / norm).astype(np.float32)


def load_face_models(engine_name: str = PRIMARY_ENGINE) -> dict[str, Any]:
    """Load the requested facial analysis engine (~290-335 MB RSS for InsightFace buffalo_l)."""
    gc.collect()
    if engine_name == LEGACY_ENGINE:
        try:
            from deepface import DeepFace
        except ImportError as exc:
            raise RuntimeError(
                "Legacy DeepFace/MTCNN engine is not installed in this lightweight Cloud runtime. "
                "Please convert your archive to v2 InsightFace .npz using scripts/build_index.py."
            ) from exc

        rec_model = DeepFace.build_model(model_name=LEGACY_MODEL_NAME, task="facial_recognition")
        det_model = DeepFace.build_model(model_name=LEGACY_DETECTOR_BACKEND, task="face_detector")
        return {
            "engine": LEGACY_ENGINE,
            "recognition_model": rec_model,
            "detector_model": det_model,
        }

    import onnxruntime as ort
    from insightface.app import FaceAnalysis

    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = min(2, os.cpu_count() or 2)
    sess_options.inter_op_num_threads = 1
    sess_options.enable_cpu_mem_arena = False

    try:
        face_app = FaceAnalysis(
            name=INSIGHTFACE_MODEL,
            providers=["CPUExecutionProvider"],
            allowed_modules=["detection", "recognition"],
            sess_options=sess_options,
        )
    except TypeError:
        face_app = FaceAnalysis(
            name=INSIGHTFACE_MODEL,
            providers=["CPUExecutionProvider"],
            allowed_modules=["detection", "recognition"],
        )
    face_app.prepare(
        ctx_id=-1,
        det_size=DET_SIZE_DEFAULT,
        det_thresh=INSIGHTFACE_DET_THRESH,
    )
    face_app._ff_det_cfg = (DET_SIZE_DEFAULT, INSIGHTFACE_DET_THRESH)
    return {
        "engine": PRIMARY_ENGINE,
        "app": face_app,
    }


def _ensure_det_profile(face_app: Any, det_size: tuple[int, int], det_thresh: float) -> None:
    cfg = (det_size, float(det_thresh))
    if getattr(face_app, "_ff_det_cfg", None) != cfg:
        face_app.prepare(ctx_id=-1, det_size=det_size, det_thresh=det_thresh)
        face_app._ff_det_cfg = cfg


def _detect_insightface(
    image_bgr: np.ndarray,
    face_app: Any,
    dense_fallback: bool = True,
    group_mode: bool = False,
) -> list[Any]:
    if group_mode:
        # Group & crowd shots contain distant faces missed at 640x640 (+20.6% face recall at 1024x1024)
        _ensure_det_profile(face_app, DET_SIZE_GROUP, INSIGHTFACE_GROUP_THRESH)
        faces = face_app.get(image_bgr)
        if not faces and dense_fallback:
            faces = face_app.get(enhance_low_light_bgr(image_bgr))
    else:
        _ensure_det_profile(face_app, DET_SIZE_DEFAULT, INSIGHTFACE_DET_THRESH)
        faces = face_app.get(image_bgr)
        if not faces and dense_fallback:
            _ensure_det_profile(
                face_app,
                DET_SIZE_DENSE,
                max(0.30, INSIGHTFACE_DET_THRESH - 0.08),
            )
            faces = face_app.get(image_bgr)
            if not faces:
                faces = face_app.get(enhance_low_light_bgr(image_bgr))

    def _bbox_area(face: Any) -> float:
        bbox = face.bbox
        return float(max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1]))

    return sorted(faces, key=_bbox_area, reverse=True)


def assess_selfie_quality(
    raw_bytes: bytes,
    loaded_engine: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate a selfie before search and return clear quality metrics & user tips."""
    image = decode_image_bytes(raw_bytes, max_side=MAX_IMAGE_SIDE)
    if loaded_engine is None:
        loaded_engine = load_face_models(engine_name=PRIMARY_ENGINE)

    if loaded_engine.get("engine") != PRIMARY_ENGINE:
        return {
            "ok": True,
            "face_count": 1,
            "face_width": 0,
            "face_height": 0,
            "file_kb": round(len(raw_bytes) / 1024.0, 1),
            "warnings": [],
            "message": "Selfie decoded and ready.",
        }

    faces = _detect_insightface(image, loaded_engine["app"], dense_fallback=True)
    file_kb = round(len(raw_bytes) / 1024.0, 1)

    if not faces:
        return {
            "ok": False,
            "face_count": 0,
            "face_width": 0,
            "face_height": 0,
            "file_kb": file_kb,
            "warnings": ["No clear face detected."],
            "message": "No face detected — try a brighter, front-facing selfie or use the Camera tab.",
        }

    primary = faces[0]
    x1, y1, x2, y2 = [int(round(v)) for v in primary.bbox[:4]]
    fw, fh = max(1, x2 - x1), max(1, y2 - y1)
    warnings_list: list[str] = []

    if fw < 64 or fh < 64 or (fw * fh) < 6000:
        warnings_list.append(
            f"Small face region ({fw}×{fh} px, {file_kb} KB) — avoid compressed profile icons for best accuracy."
        )
    elif file_kb < 35.0:
        warnings_list.append(
            f"Heavily compressed image ({file_kb} KB) — adding a crisp camera snap or side-angle selfie helps!"
        )

    if len(faces) > 1:
        warnings_list.append(
            f"Detected {len(faces)} faces in your selfie; automatically using the largest foreground face."
        )

    crop = image[max(0, y1) : min(image.shape[0], y2), max(0, x1) : min(image.shape[1], x2)]
    if crop.size > 0:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if sharpness < 35.0:
            warnings_list.append("Selfie appears slightly blurry — sharper lighting improves stage matching.")

    msg = (
        f"Great selfie! Clear face locked ({fw}×{fh} px)."
        if not warnings_list
        else f"Face detected ({fw}×{fh} px), with tips to boost recall."
    )
    return {
        "ok": True,
        "face_count": len(faces),
        "face_width": fw,
        "face_height": fh,
        "file_kb": file_kb,
        "warnings": warnings_list,
        "message": msg,
    }


def extract_faces_with_boxes(
    image: np.ndarray,
    loaded_engine: dict[str, Any] | None = None,
    engine_name: str = PRIMARY_ENGINE,
    enforce_detection: bool = True,
    use_tta: bool = False,
    dense_fallback: bool = True,
    group_mode: bool = False,
) -> list[tuple[np.ndarray, list[int] | None]]:
    """Detect faces in a BGR image and return (512-D embedding, [x1, y1, x2, y2]) pairs."""
    resized = resize_image_if_needed(image, max_side=MAX_IMAGE_SIDE)

    if loaded_engine is None:
        loaded_engine = load_face_models(engine_name=engine_name)
    active_engine = loaded_engine.get("engine", engine_name)

    if active_engine == LEGACY_ENGINE:
        try:
            from deepface import DeepFace
        except ImportError as exc:
            raise RuntimeError(
                "Legacy DeepFace/MTCNN engine is not installed in this lightweight Cloud runtime."
            ) from exc

        results = DeepFace.represent(
            img_path=resize_image_if_needed(resized, max_side=1024),
            model_name=LEGACY_MODEL_NAME,
            detector_backend=LEGACY_DETECTOR_BACKEND,
            enforce_detection=enforce_detection,
        )

        def _face_area(item: dict[str, Any]) -> int:
            area = item.get("facial_area") or {}
            return int(area.get("w", 0)) * int(area.get("h", 0))

        sorted_results = sorted(
            (item for item in results if isinstance(item, dict) and "embedding" in item),
            key=_face_area,
            reverse=True,
        )
        out: list[tuple[np.ndarray, list[int] | None]] = []
        for item in sorted_results:
            area = item.get("facial_area") or {}
            box = (
                [int(area["x"]), int(area["y"]), int(area["x"] + area["w"]), int(area["y"] + area["h"])]
                if all(k in area for k in ("x", "y", "w", "h"))
                else None
            )
            out.append((np.asarray(item["embedding"], dtype=np.float32), box))
        if use_tta and out:
            flipped_1024 = cv2.flip(resize_image_if_needed(resized, max_side=1024), 1)
            try:
                flip_results = DeepFace.represent(
                    img_path=flipped_1024,
                    model_name=LEGACY_MODEL_NAME,
                    detector_backend=LEGACY_DETECTOR_BACKEND,
                    enforce_detection=False,
                )
                flip_sorted = sorted(
                    (item for item in flip_results if isinstance(item, dict) and "embedding" in item),
                    key=_face_area,
                    reverse=True,
                )
                if flip_sorted:
                    v_orig = _l2_normalize(out[0][0])
                    v_flip = _l2_normalize(np.asarray(flip_sorted[0]["embedding"], dtype=np.float32))
                    out[0] = (_l2_normalize(v_orig + v_flip), out[0][1])
            except Exception:
                pass
        return out

    face_app = loaded_engine["app"]
    faces = _detect_insightface(resized, face_app, dense_fallback=dense_fallback, group_mode=group_mode)
    if not faces:
        if enforce_detection:
            raise ValueError("No face could be detected in the provided photo. Try a clearer, well-lit photo.")
        return []

    pairs: list[tuple[np.ndarray, list[int] | None]] = []
    for face in faces:
        box = [int(round(v)) for v in face.bbox[:4]]
        pairs.append((_l2_normalize(face.normed_embedding), box))

    if use_tta and pairs:
        flipped = cv2.flip(resized, 1)
        flip_faces = _detect_insightface(flipped, face_app, dense_fallback=False)
        if flip_faces:
            tta_primary = _l2_normalize(pairs[0][0] + _l2_normalize(flip_faces[0].normed_embedding))
            pairs[0] = (tta_primary, pairs[0][1])

    return pairs


def extract_embeddings(
    image: np.ndarray,
    loaded_engine: dict[str, Any] | None = None,
    engine_name: str = PRIMARY_ENGINE,
    enforce_detection: bool = True,
    use_tta: bool = False,
    dense_fallback: bool = True,
) -> list[np.ndarray]:
    """Detect faces in a BGR image and extract 512-D float32 facial embeddings."""
    pairs = extract_faces_with_boxes(
        image=image,
        loaded_engine=loaded_engine,
        engine_name=engine_name,
        enforce_detection=enforce_detection,
        use_tta=use_tta,
        dense_fallback=dense_fallback,
    )
    return [vec for vec, _ in pairs]


def extract_selfie_embeddings(
    uploaded_files: Sequence[Any],
    loaded_engine: dict[str, Any] | None = None,
    engine_name: str = PRIMARY_ENGINE,
) -> list[np.ndarray]:
    """Extract pose-robust primary embeddings (with horizontal-flip TTA & centroid) from selfies."""
    if loaded_engine is None:
        loaded_engine = load_face_models(engine_name=engine_name)
    active_engine = loaded_engine.get("engine", engine_name)

    embeddings: list[np.ndarray] = []
    for file_obj in uploaded_files:
        file_obj.seek(0)
        image = decode_image_bytes(file_obj.read(), max_side=MAX_IMAGE_SIDE)
        faces = extract_embeddings(
            image,
            loaded_engine=loaded_engine,
            engine_name=active_engine,
            enforce_detection=True,
            use_tta=True,
            dense_fallback=True,
        )
        if not faces:
            raise ValueError(f"Could not find a clear face in {getattr(file_obj, 'name', 'your selfie')}.")
        embeddings.append(faces[0])
        del image

    if len(embeddings) >= 2:
        # Fuse normalized front/left/right angles into a multi-view centroid alongside individual probes
        normalized_views = [_l2_normalize(v) for v in embeddings]
        prototype = _l2_normalize(np.mean(np.vstack(normalized_views), axis=0))
        embeddings.append(prototype)

    gc.collect()
    return embeddings


def index_uploaded_gallery(
    uploaded_files: Sequence[Any],
    loaded_engine: dict[str, Any] | None = None,
    max_files: int = MAX_CLOUD_GALLERY_FILES,
    progress_callback: Callable[[int, int, str, int], None] | None = None,
) -> tuple[FaceIndex, dict[str, bytes], dict[str, tuple[int, int]], list[str], dict[str, Any]]:
    """Index uploaded group photos in memory and return FaceIndex, thumbnails, shapes, skipped, stats."""
    if loaded_engine is None:
        loaded_engine = load_face_models(engine_name=PRIMARY_ENGINE)

    limited_files = list(uploaded_files)[:max_files]
    paths: list[str] = []
    vectors: list[np.ndarray] = []
    bboxes: list[list[int] | None] = []
    thumbnails: dict[str, bytes] = {}
    source_shapes: dict[str, tuple[int, int]] = {}
    skipped: list[str] = []

    raw_bytes_total = 0
    thumb_bytes_total = 0

    total = len(limited_files)
    for idx, file_obj in enumerate(limited_files, start=1):
        filename = getattr(file_obj, "name", f"photo_{idx}.jpg")
        try:
            file_obj.seek(0)
            raw_bytes = file_obj.read()
            raw_bytes_total += len(raw_bytes)
            image = decode_image_bytes(raw_bytes, max_side=MAX_IMAGE_SIDE)
            pairs = extract_faces_with_boxes(
                image,
                loaded_engine=loaded_engine,
                engine_name=PRIMARY_ENGINE,
                enforce_detection=True,
                use_tta=False,
                dense_fallback=True,
                group_mode=True,
            )
            if not pairs:
                skipped.append(filename)
            else:
                thumb_bytes = encode_thumbnail_jpeg(image)
                thumbnails[filename] = thumb_bytes
                thumb_bytes_total += len(thumb_bytes)
                source_shapes[filename] = image.shape[:2]
                for vec, box in pairs:
                    paths.append(filename)
                    vectors.append(vec)
                    bboxes.append(box)
        except Exception:
            skipped.append(filename)
        finally:
            if progress_callback is not None:
                progress_callback(idx, total, filename, len(vectors))
            gc.collect()

    mat = (
        np.ascontiguousarray(np.vstack(vectors), dtype=np.float32)
        if vectors
        else np.empty((0, 0), dtype=np.float32)
    )
    stats = {
        "photos_scanned": total,
        "faces_detected": len(vectors),
        "raw_mb": round(raw_bytes_total / (1024 * 1024), 2),
        "optimized_mb": round(thumb_bytes_total / (1024 * 1024), 2),
    }
    return (
        FaceIndex(paths=paths, embeddings=mat, engine=PRIMARY_ENGINE, bboxes=bboxes),
        thumbnails,
        source_shapes,
        skipped,
        stats,
    )

"""Image preprocessing, InsightFace SCRFD + ArcFace inference, and legacy fallback."""

from __future__ import annotations

import gc
import io
import os
import warnings
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps

from facefind.config import (
    DET_SIZE_DEFAULT,
    DET_SIZE_DENSE,
    INSIGHTFACE_DET_THRESH,
    INSIGHTFACE_MODEL,
    LEGACY_DETECTOR_BACKEND,
    LEGACY_ENGINE,
    LEGACY_MODEL_NAME,
    MAX_CLOUD_GALLERY_FILES,
    MAX_IMAGE_SIDE,
    PRIMARY_ENGINE,
    THUMBNAIL_MAX_SIZE,
)
from facefind.matcher import FaceIndex

warnings.filterwarnings("ignore", category=FutureWarning, module="insightface")

# Configure TensorFlow runtime cleanly in case legacy DeepFace fallback is invoked.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")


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
            # For huge JPEGs (e.g. 25 MB DSLR), libjpeg draft() decodes at reduced DCT scale
            # above max_side to avoid full 48 MP bitmap spikes while preserving full 1600px detail.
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


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr
    return (arr / norm).astype(np.float32)


def load_face_models(engine_name: str = PRIMARY_ENGINE) -> dict[str, Any]:
    """Load the requested facial analysis engine (~299 MB RSS for InsightFace buffalo_l)."""
    gc.collect()
    if engine_name == LEGACY_ENGINE:
        from deepface import DeepFace

        rec_model = DeepFace.build_model(model_name=LEGACY_MODEL_NAME, task="facial_recognition")
        det_model = DeepFace.build_model(model_name=LEGACY_DETECTOR_BACKEND, task="face_detector")
        return {
            "engine": LEGACY_ENGINE,
            "recognition_model": rec_model,
            "detector_model": det_model,
        }

    from insightface.app import FaceAnalysis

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
    return {
        "engine": PRIMARY_ENGINE,
        "app": face_app,
    }


def _detect_insightface(
    image_bgr: np.ndarray,
    face_app: Any,
    dense_fallback: bool = True,
) -> list[Any]:
    faces = face_app.get(image_bgr)
    if not faces and dense_fallback:
        face_app.prepare(ctx_id=-1, det_size=DET_SIZE_DENSE, det_thresh=max(0.30, INSIGHTFACE_DET_THRESH - 0.08))
        try:
            faces = face_app.get(image_bgr)
        finally:
            face_app.prepare(ctx_id=-1, det_size=DET_SIZE_DEFAULT, det_thresh=INSIGHTFACE_DET_THRESH)

    def _bbox_area(face: Any) -> float:
        bbox = face.bbox
        return float(max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1]))

    return sorted(faces, key=_bbox_area, reverse=True)


def extract_embeddings(
    image: np.ndarray,
    loaded_engine: dict[str, Any] | None = None,
    engine_name: str = PRIMARY_ENGINE,
    enforce_detection: bool = True,
    use_tta: bool = False,
    dense_fallback: bool = True,
) -> list[np.ndarray]:
    """Detect faces in a BGR image and extract 512-D float32 facial embeddings."""
    resized = resize_image_if_needed(image, max_side=MAX_IMAGE_SIDE)

    if loaded_engine is None:
        loaded_engine = load_face_models(engine_name=engine_name)
    active_engine = loaded_engine.get("engine", engine_name)

    if active_engine == LEGACY_ENGINE:
        from deepface import DeepFace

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
        return [np.asarray(item["embedding"], dtype=np.float32) for item in sorted_results]

    face_app = loaded_engine["app"]
    faces = _detect_insightface(resized, face_app, dense_fallback=dense_fallback)
    if not faces:
        if enforce_detection:
            raise ValueError("No face could be detected in the provided photo. Try a clearer, well-lit photo.")
        return []

    embeddings = [_l2_normalize(face.normed_embedding) for face in faces]

    if use_tta and embeddings:
        flipped = cv2.flip(resized, 1)
        flip_faces = _detect_insightface(flipped, face_app, dense_fallback=False)
        if flip_faces:
            tta_primary = _l2_normalize(embeddings[0] + _l2_normalize(flip_faces[0].normed_embedding))
            embeddings[0] = tta_primary

    return embeddings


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
            use_tta=(active_engine == PRIMARY_ENGINE),
            dense_fallback=True,
        )
        if not faces:
            raise ValueError(f"Could not find a clear face in {getattr(file_obj, 'name', 'your selfie')}.")
        embeddings.append(faces[0])
        del image

    if len(embeddings) >= 2 and active_engine == PRIMARY_ENGINE:
        prototype = _l2_normalize(np.mean(np.vstack(embeddings), axis=0))
        embeddings.append(prototype)

    gc.collect()
    return embeddings


def index_uploaded_gallery(
    uploaded_files: Sequence[Any],
    loaded_engine: dict[str, Any] | None = None,
    max_files: int = MAX_CLOUD_GALLERY_FILES,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[FaceIndex, dict[str, bytes], list[str]]:
    """Index uploaded group photos in memory using InsightFace SCRFD + ArcFace ONNX."""
    if loaded_engine is None:
        loaded_engine = load_face_models(engine_name=PRIMARY_ENGINE)

    limited_files = list(uploaded_files)[:max_files]
    paths: list[str] = []
    vectors: list[np.ndarray] = []
    thumbnails: dict[str, bytes] = {}
    skipped: list[str] = []

    total = len(limited_files)
    for idx, file_obj in enumerate(limited_files, start=1):
        filename = getattr(file_obj, "name", f"photo_{idx}.jpg")
        if progress_callback is not None:
            progress_callback(idx, total, filename)

        try:
            file_obj.seek(0)
            image = decode_image_bytes(file_obj.read(), max_side=MAX_IMAGE_SIDE)
            faces = extract_embeddings(
                image,
                loaded_engine=loaded_engine,
                engine_name=PRIMARY_ENGINE,
                enforce_detection=True,
                use_tta=False,
                dense_fallback=True,
            )
            if not faces:
                skipped.append(filename)
                continue

            thumbnails[filename] = encode_thumbnail_jpeg(image)
            for vec in faces:
                paths.append(filename)
                vectors.append(vec)
        except Exception:
            skipped.append(filename)
        finally:
            gc.collect()

    mat = (
        np.ascontiguousarray(np.vstack(vectors), dtype=np.float32)
        if vectors
        else np.empty((0, 0), dtype=np.float32)
    )
    return FaceIndex(paths=paths, embeddings=mat, engine=PRIMARY_ENGINE), thumbnails, skipped

"""Image preprocessing, model caching, and DeepFace embedding extraction."""

from __future__ import annotations

import gc
import io
import os
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
from PIL import Image

from facefind.config import (
    DETECTOR_BACKEND,
    MAX_CLOUD_GALLERY_FILES,
    MAX_IMAGE_SIDE,
    MODEL_NAME,
    THUMBNAIL_MAX_SIZE,
)

# Configure TensorFlow runtime before importing DeepFace to reduce log noise and RAM overhead.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")


def _get_deepface():
    from deepface import DeepFace

    return DeepFace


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


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes into a resized OpenCV BGR ndarray."""
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError("Could not decode image bytes (unsupported or corrupt file).")

    return resize_image_if_needed(image)


def load_image_from_path(image_path: str | Path, max_side: int = MAX_IMAGE_SIDE) -> np.ndarray:
    """Read an image from disk and downscale it for fast inference."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    image = cv2.imread(str(path))
    if image is None or image.size == 0:
        raise ValueError(f"Could not read image from {path}")

    return resize_image_if_needed(image, max_side=max_side)


def encode_thumbnail_jpeg(
    image_bgr: np.ndarray,
    max_size: tuple[int, int] = THUMBNAIL_MAX_SIZE,
    quality: int = 85,
) -> bytes:
    """Convert a BGR ndarray to compact RGB JPEG bytes for memory-safe gallery rendering."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    pil_img.thumbnail(max_size)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def load_face_models(
    model_name: str = MODEL_NAME,
    detector_backend: str = DETECTOR_BACKEND,
) -> dict[str, Any]:
    """Load and return the recognition and detector models for caching."""
    deepface = _get_deepface()
    recognition_model = deepface.build_model(model_name=model_name, task="facial_recognition")
    detector_model = deepface.build_model(model_name=detector_backend, task="face_detector")
    return {
        "model_name": model_name,
        "detector_backend": detector_backend,
        "recognition_model": recognition_model,
        "detector_model": detector_model,
    }


def extract_embeddings(
    image: np.ndarray,
    model_name: str = MODEL_NAME,
    detector_backend: str = DETECTOR_BACKEND,
    enforce_detection: bool = True,
) -> list[np.ndarray]:
    """Detect faces in a BGR image and return 512-D ArcFace float32 embeddings."""
    resized = resize_image_if_needed(image)
    deepface = _get_deepface()
    results = deepface.represent(
        img_path=resized,
        model_name=model_name,
        detector_backend=detector_backend,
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


def extract_selfie_embeddings(
    uploaded_files: Sequence[Any],
    model_name: str = MODEL_NAME,
    detector_backend: str = DETECTOR_BACKEND,
) -> list[np.ndarray]:
    """Extract the primary face embedding from each uploaded selfie file."""
    embeddings: list[np.ndarray] = []
    for file_obj in uploaded_files:
        file_obj.seek(0)
        raw_bytes = file_obj.read()
        image = decode_image_bytes(raw_bytes)
        faces = extract_embeddings(
            image,
            model_name=model_name,
            detector_backend=detector_backend,
            enforce_detection=True,
        )
        if not faces:
            raise ValueError(f"No face detected in {getattr(file_obj, 'name', 'selfie')}.")
        embeddings.append(faces[0])
        del image
    gc.collect()
    return embeddings


def index_uploaded_gallery(
    uploaded_files: Sequence[Any],
    max_files: int = MAX_CLOUD_GALLERY_FILES,
    model_name: str = MODEL_NAME,
    detector_backend: str = DETECTOR_BACKEND,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, bytes], list[str]]:
    """Index uploaded group photos in memory safely within Streamlit Cloud RAM limits.

    Returns:
        entries: List of {'file_path': filename, 'embedding': np.float32 array}
        thumbnails: Mapping of filename -> compact JPEG bytes for display
        skipped: List of filenames where no face was detected or decoding failed
    """
    limited_files = list(uploaded_files)[:max_files]
    entries: list[dict[str, Any]] = []
    thumbnails: dict[str, bytes] = {}
    skipped: list[str] = []

    total = len(limited_files)
    for idx, file_obj in enumerate(limited_files, start=1):
        filename = getattr(file_obj, "name", f"photo_{idx}.jpg")
        if progress_callback is not None:
            progress_callback(idx, total, filename)

        try:
            file_obj.seek(0)
            image = decode_image_bytes(file_obj.read())
            faces = extract_embeddings(
                image,
                model_name=model_name,
                detector_backend=detector_backend,
                enforce_detection=True,
            )
            if not faces:
                skipped.append(filename)
                continue

            thumbnails[filename] = encode_thumbnail_jpeg(image)
            for vec in faces:
                entries.append({"file_path": filename, "embedding": vec})
        except Exception:
            skipped.append(filename)
        finally:
            gc.collect()

    return entries, thumbnails, skipped

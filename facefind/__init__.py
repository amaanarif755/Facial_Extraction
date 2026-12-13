"""FaceFind core package for face detection, embedding extraction, and similarity search."""

from facefind.config import (
    DEFAULT_DB_PATH,
    DEFAULT_THRESHOLD,
    DEMO_GALLERY_DIR,
    DEMO_INDEX_PATH,
    DEMO_SELFIE_PATH,
    DETECTOR_BACKEND,
    MAX_CLOUD_GALLERY_FILES,
    MAX_IMAGE_SIDE,
    MAX_SELFIE_FILES,
    MODEL_NAME,
)
from facefind.matcher import cosine_distance, find_matches, load_pickle_database

__all__ = [
    "DEFAULT_DB_PATH",
    "DEFAULT_THRESHOLD",
    "DEMO_GALLERY_DIR",
    "DEMO_INDEX_PATH",
    "DEMO_SELFIE_PATH",
    "DETECTOR_BACKEND",
    "MAX_CLOUD_GALLERY_FILES",
    "MAX_IMAGE_SIDE",
    "MAX_SELFIE_FILES",
    "MODEL_NAME",
    "cosine_distance",
    "find_matches",
    "load_pickle_database",
]

"""Central configuration constants for FaceFind."""

import os

PRIMARY_ENGINE = "insightface_buffalo_l"
LEGACY_ENGINE = "deepface_arcface"

INSIGHTFACE_MODEL = "buffalo_l"
LEGACY_MODEL_NAME = "ArcFace"
LEGACY_DETECTOR_BACKEND = "mtcnn"

# Higher resolution preserves small/distant faces in group shots while still
# running fast in ONNXRuntime (~15x fewer pixels than 24 MP DSLR originals).
MAX_IMAGE_SIDE = 1600
DET_SIZE_DEFAULT = (640, 640)
DET_SIZE_DENSE = (1024, 1024)
DET_SIZE_GROUP = (1024, 1024)
INSIGHTFACE_DET_THRESH = 0.40
INSIGHTFACE_GROUP_THRESH = 0.35

DEFAULT_THRESHOLD = 0.66
MIN_THRESHOLD = 0.40
MAX_THRESHOLD = 0.78

# Guardrails for Streamlit Community Cloud (~1 GB RAM tier)
MAX_CLOUD_GALLERY_FILES = 20
MAX_SELFIE_FILES = 3
THUMBNAIL_MAX_SIZE = (640, 640)
ARCHIVE_PREVIEW_MAX_SIZE = (320, 320)

DEFAULT_DB_PATH = "master_fest_database.pkl"
DATABASES_DIR = "databases"
CULRAV_25_NPZ_PATH = os.path.join(DATABASES_DIR, "culrav_25_index.npz")
CULRAV_25_THUMBS_PATH = os.path.join(DATABASES_DIR, "culrav_25_thumbs.db")
CULRAV_26_NPZ_PATH = os.path.join(DATABASES_DIR, "culrav_26_index.npz")
CULRAV_26_PKL_PATH = "culrav_26_database.pkl"
CULRAV_26_THUMBS_PATH = os.path.join(DATABASES_DIR, "culrav_26_thumbs.db")

DEMO_DIR = "sample_data"
DEMO_GALLERY_DIR = os.path.join(DEMO_DIR, "gallery")
DEMO_SELFIE_PATH = os.path.join(DEMO_DIR, "demo_selfie.jpg")
DEMO_INDEX_PATH = os.path.join(DEMO_DIR, "demo_index.npz")
LEGACY_DEMO_INDEX_PATH = os.path.join(DEMO_DIR, "demo_index.pkl")

ONEDRIVE_URL = (
    "https://mnnitedu-my.sharepoint.com/personal/"
    "devadathan_20253548_mnnit_ac_in/_layouts/15/onedrive.aspx"
    "?id=%2Fpersonal%2Fdevadathan%5F20253548%5Fmnnit%5Fac%5Fin%2FDocuments%2FCulrav%2025&ga=1"
)

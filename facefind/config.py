"""Central configuration constants for FaceFind."""

import os

MODEL_NAME = "ArcFace"
DETECTOR_BACKEND = "mtcnn"

# Downscaling high-res DSLR images (e.g., 6000x4000 -> 1024px max side) reduces
# pixel area by ~35-36x while preserving facial geometry for MTCNN & ArcFace.
MAX_IMAGE_SIDE = 1024

DEFAULT_THRESHOLD = 0.60
MIN_THRESHOLD = 0.40
MAX_THRESHOLD = 0.75

# Guardrails for Streamlit Community Cloud (~1 GB RAM tier)
MAX_CLOUD_GALLERY_FILES = 12
MAX_SELFIE_FILES = 3
THUMBNAIL_MAX_SIZE = (600, 600)

DEFAULT_DB_PATH = "master_fest_database.pkl"
DATABASES_DIR = "databases"
CULRAV_25_NPZ_PATH = os.path.join(DATABASES_DIR, "culrav_25_index.npz")
CULRAV_26_NPZ_PATH = os.path.join(DATABASES_DIR, "culrav_26_index.npz")
CULRAV_26_PKL_PATH = "culrav_26_database.pkl"

DEMO_DIR = "sample_data"
DEMO_GALLERY_DIR = os.path.join(DEMO_DIR, "gallery")
DEMO_SELFIE_PATH = os.path.join(DEMO_DIR, "demo_selfie.jpg")
DEMO_INDEX_PATH = os.path.join(DEMO_DIR, "demo_index.pkl")

ONEDRIVE_URL = (
    "https://mnnitedu-my.sharepoint.com/personal/"
    "devadathan_20253548_mnnit_ac_in/_layouts/15/onedrive.aspx"
    "?id=%2Fpersonal%2Fdevadathan%5F20253548%5Fmnnit%5Fac%5Fin%2FDocuments%2FCulrav%2025&ga=1"
)

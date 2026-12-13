"""Smoke and unit tests for FaceFind core modules."""

from __future__ import annotations

import pickle
from pathlib import Path

import cv2
import numpy as np
import pytest

from facefind.config import DEMO_INDEX_PATH
from facefind.matcher import cosine_distance, find_matches, load_pickle_database
from facefind.vision import decode_image_bytes, encode_thumbnail_jpeg, resize_image_if_needed


def test_resize_image_if_needed_downscales_large_image():
    large = np.zeros((2000, 3000, 3), dtype=np.uint8)
    resized = resize_image_if_needed(large, max_side=1024)
    assert max(resized.shape[:2]) == 1024
    assert resized.shape[0] < resized.shape[1]


def test_resize_image_if_needed_preserves_small_image():
    small = np.zeros((480, 640, 3), dtype=np.uint8)
    resized = resize_image_if_needed(small, max_side=1024)
    assert resized.shape == (480, 640, 3)


def test_resize_image_if_needed_rejects_empty():
    with pytest.raises(ValueError):
        resize_image_if_needed(np.array([], dtype=np.uint8))


def test_decode_image_bytes_and_thumbnail():
    img = np.full((300, 400, 3), 128, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", img)
    assert ok

    decoded = decode_image_bytes(encoded.tobytes())
    assert decoded.shape == (300, 400, 3)

    thumb = encode_thumbnail_jpeg(decoded, max_size=(120, 120))
    assert len(thumb) > 0


def test_decode_image_bytes_rejects_invalid():
    with pytest.raises(ValueError):
        decode_image_bytes(b"")
    with pytest.raises(ValueError):
        decode_image_bytes(b"not-an-image")


def test_cosine_distance_properties():
    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    v3 = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    zero = np.zeros(3, dtype=np.float32)

    assert cosine_distance(v1, v1) == pytest.approx(0.0, abs=1e-6)
    assert cosine_distance(v1, v2) == pytest.approx(1.0, abs=1e-6)
    assert cosine_distance(v1, v3) == pytest.approx(2.0, abs=1e-6)
    assert cosine_distance(v1, zero) == pytest.approx(1.0, abs=1e-6)

    with pytest.raises(ValueError):
        cosine_distance(v1, np.array([1.0, 2.0], dtype=np.float32))


def test_find_matches_ranks_and_deduplicates(tmp_path: Path):
    photo_a = tmp_path / "photo_a.jpg"
    photo_b = tmp_path / "photo_b.jpg"
    photo_a.write_bytes(b"fake")
    photo_b.write_bytes(b"fake")

    target = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    database = [
        {"file_path": str(photo_a), "embedding": [0.7, 0.7, 0.0]},
        {"file_path": str(photo_a), "embedding": [0.99, 0.05, 0.0]},  # better face in same photo
        {"file_path": str(photo_b), "embedding": [0.85, 0.5, 0.0]},
        {"file_path": str(tmp_path / "missing.jpg"), "embedding": [1.0, 0.0, 0.0]},
        {"file_path": str(photo_b), "embedding": [0.0, 1.0, 0.0]},  # above threshold
    ]

    results = find_matches([target], database, threshold=0.30, top_n=10, verify_paths=True)
    assert [item["path"] for item in results] == [str(photo_a), str(photo_b)]
    assert results[0]["distance"] < results[1]["distance"]
    assert results[0]["score_percent"] > results[1]["score_percent"]


def test_find_matches_in_memory_mode():
    target = np.array([1.0, 0.0], dtype=np.float32)
    database = [{"file_path": "uploaded_party.jpg", "embedding": [1.0, 0.0]}]
    results = find_matches([target], database, threshold=0.50, verify_paths=False)
    assert len(results) == 1
    assert results[0]["path"] == "uploaded_party.jpg"
    assert results[0]["score_percent"] == 100.0


def test_find_matches_requires_selfie():
    with pytest.raises(ValueError):
        find_matches([], [{"file_path": "a.jpg", "embedding": [1.0, 0.0]}])


def test_load_pickle_database_roundtrip_and_errors(tmp_path: Path):
    db_file = tmp_path / "test_db.pkl"
    with db_file.open("wb") as fh:
        pickle.dump([{"file_path": "img.jpg", "embedding": [0.1, 0.2, 0.3]}], fh)

    loaded = load_pickle_database(db_file)
    assert len(loaded) == 1
    assert loaded[0]["embedding"].dtype == np.float32

    with pytest.raises(FileNotFoundError):
        load_pickle_database(tmp_path / "does_not_exist.pkl")

    bad_file = tmp_path / "bad.pkl"
    with bad_file.open("wb") as fh:
        pickle.dump({"not": "a list"}, fh)
    with pytest.raises(ValueError):
        load_pickle_database(bad_file)


def test_sample_demo_index_is_valid():
    if Path(DEMO_INDEX_PATH).exists():
        records = load_pickle_database(DEMO_INDEX_PATH)
        assert len(records) > 0
        for rec in records:
            assert rec["embedding"].shape == (512,)
            assert Path(rec["file_path"]).exists()

"""Smoke and unit tests for FaceFind core modules (InsightFace + FAISS + index I/O)."""

from __future__ import annotations

import pickle
from pathlib import Path

import cv2
import numpy as np
import pytest

from facefind.config import CULRAV_25_NPZ_PATH, DEMO_INDEX_PATH, DEMO_SELFIE_PATH, LEGACY_ENGINE, PRIMARY_ENGINE
from facefind.hero import _load_culrav_mosaic_cards, build_live_pipeline_html
from facefind.matcher import (
    FaceIndex,
    calibrate_threshold_for_engine,
    cosine_distance,
    find_matches,
    infer_engine_from_embeddings,
    load_face_index,
    load_index_from_bytes,
    load_pickle_database,
    save_npz_index,
    split_folder_and_name,
)
from facefind.vision import (
    assess_selfie_quality,
    build_matches_zip,
    crop_face_preview,
    decode_image_bytes,
    draw_face_box_overlay,
    encode_thumbnail_jpeg,
    enhance_low_light_bgr,
    init_thumbnail_db,
    load_thumbnails_from_sqlite,
    resize_image_if_needed,
    save_thumbnail_record,
)


def test_resize_image_if_needed_downscales_large_image():
    large = np.zeros((2400, 3600, 3), dtype=np.uint8)
    resized = resize_image_if_needed(large, max_side=1600)
    assert max(resized.shape[:2]) == 1600
    assert resized.shape[0] < resized.shape[1]


def test_resize_image_if_needed_preserves_small_image():
    small = np.zeros((480, 640, 3), dtype=np.uint8)
    resized = resize_image_if_needed(small, max_side=1600)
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


def test_decode_image_bytes_respects_exif_orientation():
    import io
    from PIL import Image

    pil_img = Image.new("RGB", (400, 200), color=(20, 120, 220))
    exif = pil_img.getexif()
    exif[274] = 6  # Orientation 6 = Rotate 90 CW (turns 400x200 into 200x400)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", exif=exif.tobytes())

    decoded = decode_image_bytes(buf.getvalue())
    assert decoded.shape[:2] == (400, 200)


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


def test_infer_engine_from_embeddings():
    unit = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    legacy = np.array([[10.0, 5.0, 2.0], [12.0, 1.0, 3.0]], dtype=np.float32)

    assert infer_engine_from_embeddings(unit) == PRIMARY_ENGINE
    assert infer_engine_from_embeddings(legacy) == LEGACY_ENGINE
    assert infer_engine_from_embeddings(unit, explicit_engine=LEGACY_ENGINE) == LEGACY_ENGINE


def test_calibrate_threshold_for_engine():
    assert calibrate_threshold_for_engine(0.66, PRIMARY_ENGINE) == 0.66
    assert calibrate_threshold_for_engine(0.72, PRIMARY_ENGINE) == 0.72
    # Legacy DeepFace ArcFace scales tighter to prevent false positives
    assert 0.54 <= calibrate_threshold_for_engine(0.66, LEGACY_ENGINE) <= 0.58
    assert calibrate_threshold_for_engine(0.72, LEGACY_ENGINE) <= 0.61
    assert calibrate_threshold_for_engine(0.55, LEGACY_ENGINE) == 0.50


def test_split_folder_and_name_handles_windows_and_posix_paths():
    assert split_folder_and_name(r"./Desi Sync\ARX00562.jpg") == ("Desi Sync", "ARX00562.jpg")
    assert split_folder_and_name("./Natyamanch/DSC_001.jpg") == ("Natyamanch", "DSC_001.jpg")
    assert split_folder_and_name("solo.jpg") == ("Gallery", "solo.jpg")


def test_find_matches_ranks_and_deduplicates(tmp_path: Path):
    photo_a = tmp_path / "photo_a.jpg"
    photo_b = tmp_path / "photo_b.jpg"
    photo_a.write_bytes(b"fake")
    photo_b.write_bytes(b"fake")

    target = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    database = [
        {"file_path": str(photo_a), "embedding": [0.7, 0.7, 0.0]},
        {"file_path": str(photo_a), "embedding": [0.99, 0.05, 0.0]},
        {"file_path": str(photo_b), "embedding": [0.85, 0.5, 0.0]},
        {"file_path": str(tmp_path / "missing.jpg"), "embedding": [1.0, 0.0, 0.0]},
        {"file_path": str(photo_b), "embedding": [0.0, 1.0, 0.0]},
    ]

    results = find_matches([target], database, threshold=0.30, top_n=10, verify_paths=True)
    assert len(results) == 2
    assert results[0]["distance"] < results[1]["distance"]
    assert results[0]["score_percent"] > results[1]["score_percent"]


def test_find_matches_cloud_index_mode_without_local_images():
    target = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    index = FaceIndex(
        paths=["./Desi Sync/ARX00562.jpg", "./Nukkad/DSC_999.jpg"],
        embeddings=np.array([[0.98, 0.05, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        engine=PRIMARY_ENGINE,
    )
    results = find_matches([target], index, threshold=0.40, verify_paths=False)
    assert len(results) == 1
    assert results[0]["path"] == "./Desi Sync/ARX00562.jpg"
    assert split_folder_and_name(results[0]["path"]) == ("Desi Sync", "ARX00562.jpg")


def test_faiss_ivf_index_for_large_scale():
    rng = np.random.default_rng(42)
    vecs = rng.normal(size=(50_000, 16)).astype(np.float32)
    vecs[12345] = np.array([10.0] + [0.0] * 15, dtype=np.float32)
    paths = [f"event/img_{i}.jpg" for i in range(50_000)]

    index = FaceIndex(paths=paths, embeddings=vecs, engine=PRIMARY_ENGINE)
    query = np.array([1.0] + [0.0] * 15, dtype=np.float32)
    matches = find_matches([query], index, threshold=0.10, top_n=5, verify_paths=False)
    assert len(matches) >= 1
    assert matches[0]["path"] == "event/img_12345.jpg"


def test_find_matches_requires_selfie():
    with pytest.raises(ValueError):
        find_matches([], [{"file_path": "a.jpg", "embedding": [1.0, 0.0]}])


def test_npz_save_and_load_roundtrip(tmp_path: Path):
    records = [
        {"file_path": r".\Hasyamanch\IMG_001.jpg", "embedding": [0.5, 0.5, 0.5, 0.5]},
        {"file_path": "./Pratibimb/IMG_002.jpg", "embedding": [1.0, 0.0, 0.0, 0.0]},
    ]
    npz_path = save_npz_index(records, tmp_path / "test_index.npz", engine=PRIMARY_ENGINE)
    loaded = load_face_index(npz_path)
    assert len(loaded) == 2
    assert loaded.engine == PRIMARY_ENGINE
    assert loaded.paths == ["./Hasyamanch/IMG_001.jpg", "./Pratibimb/IMG_002.jpg"]
    assert loaded.embeddings.dtype == np.float32

    from_bytes = load_index_from_bytes(npz_path.read_bytes(), "test_index.npz")
    assert len(from_bytes) == 2
    assert from_bytes.engine == PRIMARY_ENGINE


def test_load_index_from_bytes_pkl_and_errors():
    raw_pkl = pickle.dumps([{"file_path": "a/b.jpg", "embedding": [1.0, 0.0]}])
    loaded = load_index_from_bytes(raw_pkl, "custom.pkl")
    assert len(loaded) == 1
    assert loaded.paths == ["a/b.jpg"]
    assert loaded.engine == PRIMARY_ENGINE

    with pytest.raises(ValueError):
        load_index_from_bytes(b"", "empty.pkl")
    with pytest.raises(ValueError):
        load_index_from_bytes(b"abc", "unsupported.json")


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


def test_sample_and_culrav25_indices_are_valid():
    if Path(DEMO_INDEX_PATH).exists():
        demo_idx = load_face_index(DEMO_INDEX_PATH)
        assert len(demo_idx) > 0
        assert demo_idx.engine == PRIMARY_ENGINE
        assert demo_idx.embeddings.shape[1] == 512

    if Path(CULRAV_25_NPZ_PATH).exists():
        c25_idx = load_face_index(CULRAV_25_NPZ_PATH)
        assert len(c25_idx) == 12658
        assert c25_idx.engine == PRIMARY_ENGINE
        assert c25_idx.embeddings.shape == (12658, 512)
        assert c25_idx.bboxes is not None


def test_face_box_overlay_and_zip_export():
    import io
    import zipfile
    from PIL import Image

    img = Image.new("RGB", (320, 240), color=(30, 40, 50))
    boxed = draw_face_box_overlay(img, [50, 40, 150, 160], score_percent=88.5, source_shape=(240, 320))
    assert boxed.size == (320, 240)

    # Thumbnail fallback scaling when source_shape=None and bbox is in 1600px inference coordinates
    thumb_boxed = draw_face_box_overlay(img, [500, 300, 700, 550], score_percent=75.0, source_shape=None)
    assert thumb_boxed.size == (320, 240)
    assert np.any(np.array(thumb_boxed) != np.array(img))

    cropped = crop_face_preview(img, [500, 300, 700, 550], source_shape=None)
    assert cropped.width > 0 and cropped.height > 0
    assert cropped.width <= img.width and cropped.height <= img.height

    buf = io.BytesIO()
    boxed.save(buf, format="JPEG")
    zip_bytes = build_matches_zip(
        [{"path": "Desi Sync/photo_1.jpg", "distance": 0.2, "score_percent": 80.0}],
        memory_thumbnails={"Desi Sync/photo_1.jpg": buf.getvalue()},
    )
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        assert zf.namelist() == ["Rank_01_photo_1.jpg"]


def test_live_pipeline_html_renders_all_stages():
    for stage in (1, 2, 3, 4, 5):
        markup = build_live_pipeline_html(
            stage,
            {
                "raw_mb": 24.5,
                "optimized_mb": 1.1,
                "photos_done": 3,
                "photos_total": 5,
                "faces_detected": 12,
                "vectors_total": 12,
                "search_ms": 1.4,
            },
        )
        assert "live-pipe-shell" in markup
        assert "12" in markup


def test_sqlite_thumbnail_pack_roundtrip(tmp_path: Path):
    db_path = tmp_path / "thumbs.db"
    conn = init_thumbnail_db(db_path)
    img = np.full((600, 800, 3), 90, dtype=np.uint8)
    save_thumbnail_record(conn, r".\Culrav26\EventA\IMG_101.jpg", img)
    save_thumbnail_record(conn, "./Culrav26/EventB/IMG_202.jpg", img)
    conn.commit()
    conn.close()

    loaded = load_thumbnails_from_sqlite(db_path, ["./Culrav26/EventA/IMG_101.jpg", "./missing.jpg"])
    assert list(loaded.keys()) == ["./Culrav26/EventA/IMG_101.jpg"]
    assert 0 < len(loaded["./Culrav26/EventA/IMG_101.jpg"]) < 50_000


def test_enhance_low_light_and_selfie_quality_gate():
    dark = np.full((120, 160, 3), 15, dtype=np.uint8)
    brightened = enhance_low_light_bgr(dark)
    assert brightened.shape == dark.shape
    assert brightened.dtype == np.uint8

    ok, enc = cv2.imencode(".jpg", dark)
    assert ok
    blank_report = assess_selfie_quality(enc.tobytes())
    assert blank_report["ok"] is False
    assert blank_report["face_count"] == 0

    if Path(DEMO_SELFIE_PATH).exists():
        good_report = assess_selfie_quality(Path(DEMO_SELFIE_PATH).read_bytes())
        assert good_report["ok"] is True
        assert good_report["face_count"] >= 1
        assert good_report["face_width"] >= 70
        assert good_report["face_height"] >= 80


def test_multi_angle_side_profile_probes_improve_recall():
    front_vec = np.zeros(512, dtype=np.float32)
    front_vec[0] = 1.0
    left_vec = np.zeros(512, dtype=np.float32)
    left_vec[1] = 1.0
    right_vec = np.zeros(512, dtype=np.float32)
    right_vec[2] = 1.0

    # Target photo is a side-angle shot matching left_vec closely, while front_vec is orthogonal
    side_target = np.zeros(512, dtype=np.float32)
    side_target[1] = 0.96
    side_target[3] = 0.28
    db = FaceIndex(paths=["Natyamanch/side_stage.jpg"], embeddings=np.vstack([side_target]))

    front_only = find_matches([front_vec], db, threshold=0.40, top_n=5, verify_paths=False)
    assert front_only == []

    multi_angle = find_matches([front_vec, left_vec, right_vec], db, threshold=0.40, top_n=5, verify_paths=False)
    assert len(multi_angle) == 1
    assert multi_angle[0]["path"] == "Natyamanch/side_stage.jpg"
    assert multi_angle[0]["distance"] < 0.06


def test_hero_mosaic_cards_loaded():
    cards = _load_culrav_mosaic_cards()
    labels = [label for _, label, _ in cards]
    slots = [slot for _, _, slot in cards]
    assert labels == [
        "Natyamanch · Stage",
        "Crimson Ensemble",
        "Stage Duologue",
        "Monochrome Sync",
        "Desi Sync · Grace",
        "Bhangra Finale",
        "Nukkad · Spotlight",
        "Shadow Theatre",
        "Crimson Stage",
        "Stage Ensemble",
        "Behind the Lens",
        "Dual-Tone Act",
    ]
    assert slots[0] == "slot-1 featured"
    assert slots[6] == "slot-7 featured"
    assert all(uri.startswith("data:image/jpeg;base64,") for uri, _, _ in cards)


def test_cohort_zscore_filters_borderline_strangers():
    rng = np.random.default_rng(7)
    query = np.zeros(512, dtype=np.float32)
    query[0] = 1.0

    def _with_sim(target_sims: np.ndarray) -> np.ndarray:
        ortho = rng.normal(0.0, 1.0, size=(len(target_sims), 511)).astype(np.float32)
        ortho /= np.linalg.norm(ortho, axis=1, keepdims=True)
        scale = np.sqrt(np.maximum(0.0, 1.0 - target_sims ** 2))[:, None]
        return np.hstack([target_sims[:, None].astype(np.float32), ortho * scale])

    bg_vecs = _with_sim(rng.uniform(0.15, 0.35, size=550))
    lookalike_vecs = _with_sim(np.full(12, 0.37, dtype=np.float32))
    true_vec = _with_sim(np.array([0.85], dtype=np.float32))

    paths = (
        ["Desi Sync/rare_hit.jpg"]
        + [f"Crowd/lookalike_{i}.jpg" for i in range(12)]
        + [f"Crowd/stranger_{i}.jpg" for i in range(550)]
    )
    db = FaceIndex(
        paths=paths,
        embeddings=np.vstack([true_vec, lookalike_vecs, bg_vecs]),
        engine=PRIMARY_ENGINE,
    )

    raw_hits = find_matches([query], db, threshold=0.66, top_n=50, verify_paths=False, use_cohort_zscore=False)
    assert len(raw_hits) >= 13

    z_hits = find_matches(
        [query], db, threshold=0.66, top_n=50, verify_paths=False, use_cohort_zscore=True, min_zscore=2.5
    )
    assert [h["path"] for h in z_hits] == ["Desi Sync/rare_hit.jpg"]
    assert z_hits[0]["z_score"] > 5.0

    # Small (<150 vectors) gallery gracefully skips cohort filtering so Demo Gallery still works
    small_db = FaceIndex(paths=["sample/a.jpg", "sample/b.jpg"], embeddings=np.vstack([true_vec, bg_vecs[:1]]))
    small_hits = find_matches([query], small_db, threshold=0.50, verify_paths=False, use_cohort_zscore=True)
    assert [h["path"] for h in small_hits] == ["sample/a.jpg"]


def test_evaluate_dataset_rare_and_frequent_metrics(tmp_path: Path):
    from scripts.evaluate import evaluate_embeddings_against_index, load_labeled_subjects

    # Create dummy directory dataset layout
    for name, gt_lines in [
        ("rare_friend", ["./Desi Sync/r1.jpg"]),
        ("main_actor", ["Natyamanch/m1.jpg", "Natyamanch/m2.jpg", "Natyamanch/m3.jpg", "Natyamanch/m4.jpg"]),
    ]:
        sdir = tmp_path / name / "selfies"
        sdir.mkdir(parents=True)
        (sdir / "front.jpg").write_bytes(b"placeholder")
        (tmp_path / name / "positives.txt").write_text("\n".join(gt_lines), encoding="utf-8")

    subjects = load_labeled_subjects(tmp_path)
    assert len(subjects) == 2
    assert subjects[1].positives == {"Desi Sync/r1.jpg"}

    v_rare = np.zeros(512, dtype=np.float32)
    v_rare[0] = 1.0
    v_main = np.zeros(512, dtype=np.float32)
    v_main[1] = 1.0
    db = FaceIndex(
        paths=[
            "Desi Sync/r1.jpg",
            "Natyamanch/m1.jpg",
            "Natyamanch/m2.jpg",
            "Natyamanch/m3.jpg",
            "Pratibimb/other.jpg",
        ],
        embeddings=np.vstack([v_rare, v_main, v_main, v_main, np.eye(512, dtype=np.float32)[2]]),
        engine=PRIMARY_ENGINE,
    )
    report = evaluate_embeddings_against_index(
        [
            ("rare_friend", [v_rare], {"Desi Sync/r1.jpg"}),
            ("main_actor", [v_main], {"Natyamanch/m1.jpg", "Natyamanch/m2.jpg", "Natyamanch/m3.jpg", "Natyamanch/m4.jpg"}),
        ],
        db,
        threshold=0.40,
        top_k=10,
    )
    assert report["rare_1_to_3"]["count"] == 1
    assert report["rare_1_to_3"]["macro_recall"] == 1.0
    assert report["rare_1_to_3"]["macro_precision"] == 1.0
    assert report["frequent_4_plus"]["count"] == 1
    assert report["frequent_4_plus"]["macro_recall"] == 0.75
    assert report["overall"]["total_fp"] == 0


def test_clipboard_paste_bridge_markup_contains_drop_dispatch():
    from facefind.hero import CLIPBOARD_PASTE_BRIDGE_HTML

    assert 'addEventListener("paste"' in CLIPBOARD_PASTE_BRIDGE_HTML
    assert "stFileUploaderDropzone" in CLIPBOARD_PASTE_BRIDGE_HTML
    assert "stFileUploaderDropzoneInput" in CLIPBOARD_PASTE_BRIDGE_HTML
    assert "DataTransfer" in CLIPBOARD_PASTE_BRIDGE_HTML
    assert "ff-paste-btn" in CLIPBOARD_PASTE_BRIDGE_HTML
    assert "ff-drag-over" in CLIPBOARD_PASTE_BRIDGE_HTML


def test_confirmed_match_vector_idx_boosts_hard_stage_recall():
    v_selfie = np.zeros(512, dtype=np.float32)
    v_selfie[0] = 1.0

    # Stage match 1 sits within strict selfie threshold (sim=0.72, dist=0.28)
    v_stage1 = np.zeros(512, dtype=np.float32)
    v_stage1[0] = 0.72
    v_stage1[1] = float(np.sqrt(1.0 - 0.72**2))

    # Stage match 2 shares stage lighting/costume with stage 1 (sim to stage1 > 0.85, sim to selfie=0.28)
    v_stage2 = np.zeros(512, dtype=np.float32)
    v_stage2[0] = 0.28
    v_stage2[1] = float(np.sqrt(1.0 - 0.28**2))

    db = FaceIndex(
        paths=["Natyamanch/stage1.jpg", "Natyamanch/stage2.jpg"],
        embeddings=np.vstack([v_stage1, v_stage2]),
        engine=PRIMARY_ENGINE,
    )
    initial = find_matches([v_selfie], db, threshold=0.50, top_n=10, verify_paths=False)
    assert [m["path"] for m in initial] == ["Natyamanch/stage1.jpg"]

    confirmed_vec = db.embeddings[initial[0]["vector_idx"]]
    boosted = find_matches([v_selfie, confirmed_vec], db, threshold=0.50, top_n=10, verify_paths=False)
    assert {m["path"] for m in boosted} == {"Natyamanch/stage1.jpg", "Natyamanch/stage2.jpg"}


def test_analytics_offline_fallback_and_sanitization(monkeypatch: pytest.MonkeyPatch):
    from facefind.analytics import (
        detect_device_and_bot,
        empty_public_metrics,
        fetch_public_product_metrics,
        is_admin_configured,
        is_telemetry_enabled,
        sanitize_event_payload,
        sanitize_feedback_payload,
        sanitize_utm_source,
        submit_feedback,
        track_event,
        verify_admin_pin,
    )
    from facefind.config import CULRAV_25_NPZ_PATH, get_config_value, get_drive_url_for_mode

    for var in (
        "SUPABASE_URL",
        "SUPABASE_ANON_KEY",
        "SUPABASE_SERVICE_ROLE_KEY",
        "ANALYTICS_PIN",
        "CULRAV_25_DRIVE_URL",
        "CULRAV_26_DRIVE_URL",
    ):
        monkeypatch.delenv(var, raising=False)

    assert Path(CULRAV_25_NPZ_PATH).name == "culrav_25_index.npz"
    assert get_drive_url_for_mode("Culrav '25") == ""
    assert get_drive_url_for_mode("Culrav '26") == ""

    monkeypatch.setenv("CULRAV_25_DRIVE_URL", "https://drive.example.com/culrav25")
    assert get_drive_url_for_mode("Culrav '25") == "https://drive.example.com/culrav25"

    monkeypatch.setenv("CULRAV_26_DRIVE_URL", "https://drive.example.com/culrav26")
    assert get_drive_url_for_mode("Culrav '26") == "https://drive.example.com/culrav26"
    assert get_config_value("MISSING_KEY", "fallback") == "fallback"

    assert is_telemetry_enabled() is False
    assert is_admin_configured() is False
    assert track_event(session_id="sess1", event_name="session_started", sync=True) is False

    ok, msg = submit_feedback(
        session_id="sess1",
        search_id="search1",
        mode="Culrav '26",
        verdict="nailed_it",
    )
    assert ok is False
    assert "offline" in msg.lower() or "persist" in msg.lower()

    offline = fetch_public_product_metrics("Culrav '26")
    assert offline == empty_public_metrics("Culrav '26", configured=False, reachable=False)

    assert detect_device_and_bot({"User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) Mobile"}) == (
        "mobile",
        False,
    )
    assert detect_device_and_bot({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}) == ("desktop", False)
    assert detect_device_and_bot({"User-Agent": "Googlebot/2.1 (+http://www.google.com/bot.html)"})[1] is True
    assert detect_device_and_bot(None) == ("unknown", False)

    assert sanitize_utm_source("SAC Poster! QR#1") == "sac_poster_qr_1"
    assert sanitize_utm_source("") is None

    ev = sanitize_event_payload(
        session_id="sess-uuid",
        search_id="12345",
        event_name="search_completed",
        mode="Culrav '26",
        is_sample_demo=False,
        matched_folders=["Desi Sync", "Natyamanch"],
        utm_source="Insta Story!",
        device_type="mobile",
    )
    assert set(ev.keys()) == {
        "session_id",
        "search_id",
        "event_name",
        "mode",
        "is_sample_demo",
        "preset",
        "probe_count",
        "threshold",
        "matches_count",
        "top_score",
        "matched_folders",
        "zero_match",
        "search_ms",
        "boost_used",
        "action_target",
        "utm_source",
        "device_type",
    }
    assert ev["utm_source"] == "insta_story"
    assert ev["matched_folders"] == ["Desi Sync", "Natyamanch"]

    fb = sanitize_feedback_payload(
        session_id="sess-uuid",
        search_id="12345",
        mode="Culrav '26",
        verdict="missed_few",
        rating=5,
        review_text="<script>alert(1)</script> Caught my stage dance! " + ("x" * 250),
    )
    assert fb["approved"] is False
    assert "<" not in fb["review_text"]
    assert len(fb["review_text"]) <= 200

    monkeypatch.setenv("ANALYTICS_PIN", "2026pin")
    assert verify_admin_pin("2026pin") is True
    assert verify_admin_pin("wrong") is False


def test_analytics_supabase_post_and_rpc_with_mock(monkeypatch: pytest.MonkeyPatch):
    from facefind.analytics import (
        build_drive_click_tracker_html,
        fetch_public_product_metrics,
        submit_feedback,
        track_event,
    )

    calls: list[tuple[str, dict[str, str], dict[str, object]]] = []

    class _DummyResp:
        def __init__(self, status_code: int, payload: object):
            self.status_code = status_code
            self._payload = payload

        def json(self) -> object:
            return self._payload

    class _DummySession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, object], timeout: float):
            calls.append((url, headers, json))
            if url.endswith("/rpc/get_public_product_metrics"):
                return _DummyResp(200, {"total_real_searches": 42, "target_mode": json.get("target_mode")})
            return _DummyResp(201, {})

    monkeypatch.setenv("SUPABASE_URL", "https://demo-proj.supabase.co/")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "sb_publishable_test_key")
    monkeypatch.setattr("facefind.analytics._get_http_session", lambda: _DummySession())

    assert (
        track_event(
            sync=True,
            session_id="s1",
            event_name="search_completed",
            mode="Culrav '26",
            is_sample_demo=False,
            matched_folders=["EventA"],
            device_type="mobile",
        )
        is True
    )
    assert calls[-1][0] == "https://demo-proj.supabase.co/rest/v1/events"
    assert calls[-1][1]["apikey"] == "sb_publishable_test_key"
    assert "Authorization" not in calls[-1][1]
    assert calls[-1][2]["mode"] == "Culrav '26"

    # Legacy eyJ... JWT keys keep Authorization Bearer compatibility
    monkeypatch.setenv("SUPABASE_ANON_KEY", "eyJlegacy.jwt.token")
    assert track_event(sync=True, session_id="s2", event_name="session_started") is True
    assert calls[-1][1]["Authorization"] == "Bearer eyJlegacy.jwt.token"
    monkeypatch.setenv("SUPABASE_ANON_KEY", "sb_publishable_test_key")

    ok, _ = submit_feedback(
        session_id="s1",
        search_id="sr1",
        mode="Culrav '26",
        verdict="nailed_it",
        rating=5,
        review_text="Fast!",
    )
    assert ok is True

    metrics = fetch_public_product_metrics("Culrav '26")
    assert metrics["configured"] is True
    assert metrics["reachable"] is True
    assert metrics["total_real_searches"] == 42
    assert metrics["target_mode"] == "Culrav '26"

    drive_js = build_drive_click_tracker_html(
        session_id="s1",
        mode="Culrav '25",
        search_id="sr1",
        drive_url="https://drive.example.com/culrav25",
    )
    assert "keepalive: true" in drive_js
    assert "drive_open" in drive_js


def test_to_face_index_handles_reloaded_faceindex_instance():
    from facefind.matcher import _to_face_index

    class _StaleReloadedFaceIndex:
        def __init__(self) -> None:
            self.paths = ["Desi Sync/DSC_001.jpg"]
            v = np.zeros((1, 512), dtype=np.float32)
            v[0, 0] = 1.0
            self.embeddings = v
            self.engine = PRIMARY_ENGINE
            self.bboxes = [[10, 20, 80, 90]]
            self._faiss_index = None

        def get_faiss_index(self) -> None:
            return None

    stale = _StaleReloadedFaceIndex()
    converted = _to_face_index(stale)  # type: ignore[arg-type]
    assert isinstance(converted, FaceIndex)
    matches = find_matches([stale.embeddings[0]], stale, threshold=0.40, verify_paths=False)  # type: ignore[arg-type]
    assert len(matches) == 1
    assert matches[0]["path"] == "Desi Sync/DSC_001.jpg"


def test_visual_product_impact_funnel_bars_and_trend_chart():
    from facefind.product_views import (
        build_bar_card_html,
        build_conversion_funnel_html,
        build_daily_trend_chart,
        build_kpi_strip_html,
    )

    sample_metrics = {
        "total_real_searches": 120,
        "real_searching_sessions": 80,
        "search_to_value_conversion_rate": 62.5,
        "match_success_rate": 91.2,
        "zero_match_rate": 8.8,
        "median_search_ms": 14.3,
        "quality_pass_rate": 94.0,
        "value_actions_breakdown": {"zip": 25, "csv": 12, "drive_open": 30},
        "feedback_summary": {"avg_rating": 4.8, "total_count": 19},
        "funnel_counts": {
            "visited_sessions": 100,
            "searching_sessions": 80,
            "matched_sessions": 73,
            "value_sessions": 50,
        },
    }
    kpi_html = build_kpi_strip_html(sample_metrics)
    assert "ff-kpi-grid" in kpi_html
    assert "62.5%" in kpi_html
    assert "4.8" in kpi_html
    assert not any(ln.startswith("    ") for ln in kpi_html.splitlines())

    funnel_html = build_conversion_funnel_html(sample_metrics)
    assert "ff-funnel-card" in funnel_html
    assert "1. Sessions Landed" in funnel_html
    assert "4. Value Action (ZIP / CSV / Drive)" in funnel_html
    assert "50" in funnel_html
    assert not any(ln.startswith("    ") for ln in funnel_html.splitlines())

    bar_html = build_bar_card_html(
        kicker="Archive Demand",
        title="Folders",
        items=[{"folder_name": "<Desi Sync>", "hits": 30}, {"folder_name": "Nukkad", "hits": 10}],
        label_key="folder_name",
        value_key="hits",
        empty_text="None",
    )
    assert "ff-bar-card" in bar_html
    assert "&lt;Desi Sync&gt;" in bar_html
    assert "75.0%" in bar_html
    assert not any(ln.startswith("    ") for ln in bar_html.splitlines())

    empty_bar = build_bar_card_html(
        kicker="Archive",
        title="Empty",
        items=[],
        label_key="k",
        value_key="v",
        empty_text="Nothing yet",
    )
    assert "Nothing yet" in empty_bar

    assert build_daily_trend_chart([]) is None
    assert build_daily_trend_chart([{"day": "2026-12-18", "searches": 5}]) is None
    chart = build_daily_trend_chart(
        [
            {"day": "2026-12-18", "searches": 12, "matched_searches": 10},
            {"day": "2026-12-19", "searches": 48, "matched_searches": 44},
        ]
    )
    assert chart is not None
    spec = chart.to_dict()
    assert spec["mark"]["type"] == "area"


def test_review_cat_mascot_asset_loads():
    from facefind.product_views import (
        VERDICT_LABEL_TO_CODE,
        _get_review_cat_data_uri,
        _get_thankyou_cat_data_uri,
    )

    uri = _get_review_cat_data_uri()
    assert uri.startswith("data:image/jpeg;base64,")
    ty_uri = _get_thankyou_cat_data_uri()
    assert ty_uri.startswith("data:image/png;base64,")
    assert VERDICT_LABEL_TO_CODE == {
        "Found My Photos": "nailed_it",
        "Mixed in Someone Else": "missed_few",
        "Didn't Find Me": "missed_all",
    }


def test_similarity_buckets_and_top_match_highlights_df():
    from facefind.analytics import empty_public_metrics
    from facefind.product_views import build_similarity_buckets_html, build_top_match_highlights_df

    base = empty_public_metrics()
    assert "similarity_buckets" in base
    assert "peak_similarity_summary" in base
    assert "top_match_highlights" in base
    assert build_top_match_highlights_df(base).empty
    assert "Peak Similarity Distribution" in build_similarity_buckets_html(base)

    populated = {
        "peak_similarity_summary": {"max_score": 88.4, "avg_score": 74.2, "matched_searches": 5},
        "similarity_buckets": [
            {"bucket_label": "80–100% · Exact Lock", "searches": 2},
            {"bucket_label": "65–79% · Strong Match", "searches": 3},
        ],
        "top_match_highlights": [
            {
                "mode": "Culrav '25",
                "top_folder": "Desi Sync",
                "probe_count": 3,
                "matches_count": 14,
                "top_score": 88.4,
                "search_ms": 42.1,
            },
            {
                "mode": "Live Search",
                "top_folder": "Uploaded",
                "probe_count": 1,
                "matches_count": 4,
                "top_score": 71.5,
                "search_ms": 18.0,
            },
        ],
    }
    bucket_html = build_similarity_buckets_html(populated)
    assert "Best Peak: 88.4%" in bucket_html
    assert "Avg Top Match: 74.2%" in bucket_html
    assert "ff-fill-emerald" in bucket_html
    assert "ff-fill-sky" in bucket_html
    assert not any(ln.startswith("    ") for ln in bucket_html.splitlines())

    df = build_top_match_highlights_df(populated)
    assert list(df.columns) == [
        "Edition",
        "Top Event",
        "Angles",
        "Matches",
        "Peak Similarity",
        "Latency (ms)",
    ]
    assert len(df) == 2
    assert float(df.iloc[0]["Peak Similarity"]) == 88.4
    assert str(df.iloc[0]["Top Event"]) == "Desi Sync"


def test_live_proof_pill_html_desktop_and_mobile():
    from facefind.product_views import build_live_proof_pill_html

    assert build_live_proof_pill_html({"configured": False, "reachable": False}) == ""
    assert build_live_proof_pill_html(
        {
            "configured": True,
            "reachable": True,
            "total_real_searches": 2,
            "feedback_summary": {"total_count": 1, "avg_rating": 5.0},
        }
    ) == ""

    live = {
        "configured": True,
        "reachable": True,
        "total_real_searches": 7,
        "match_success_rate": 100.0,
        "median_search_ms": 61.8,
        "feedback_summary": {"total_count": 6, "avg_rating": 5.0},
    }
    desktop_html = build_live_proof_pill_html(live, mobile_only=False)
    assert "ff-top-proof-pill" in desktop_html
    assert "5.0 ★" in desktop_html and "6 reviews" in desktop_html and "61.8 ms" in desktop_html
    assert not any(ln.startswith("    ") for ln in desktop_html.splitlines())

    mobile_html = build_live_proof_pill_html(live, mobile_only=True)
    assert "ff-mobile-proof-wrap" in mobile_html
    assert "ff-proof-chip" in mobile_html
    assert "6 Reviews" in mobile_html and "61.8 ms" in mobile_html
    assert not any(ln.startswith("    ") for ln in mobile_html.splitlines())


def test_top10_see_more_lowlight_and_lightbox():
    import io

    from PIL import Image
    from streamlit.testing.v1 import AppTest

    from facefind.hero import LIGHTBOX_BRIDGE_HTML
    from facefind.styles import APPLE_CSS

    assert "ff-lightbox" in LIGHTBOX_BRIDGE_HTML
    assert "ff-lb-close" in LIGHTBOX_BRIDGE_HTML
    assert "ff-lb-save" in LIGHTBOX_BRIDGE_HTML
    assert "ff-lb-hint" in LIGHTBOX_BRIDGE_HTML
    assert "ff-gallery-card" in LIGHTBOX_BRIDGE_HTML
    assert "Escape" in LIGHTBOX_BRIDGE_HTML
    assert "repeat(5, minmax(0, 1fr))" in APPLE_CSS
    assert "repeat(2, minmax(0, 1fr))" in APPLE_CSS
    assert "ff-selfie-strip" in APPLE_CSS
    assert "ff_toggle_row" in APPLE_CSS
    assert "ff_dl_row" in APPLE_CSS

    buf = io.BytesIO()
    Image.new("RGB", (120, 90), color=(40, 110, 180)).save(buf, format="JPEG")
    thumb_bytes = buf.getvalue()

    import app as ff_app

    fake_upload = io.BytesIO(thumb_bytes)
    strip_html = ff_app._build_selfie_preview_strip_html([("1. Front", fake_upload), ("2. Left", None), ("3. Right", None)])
    assert "ff-selfie-strip" in strip_html
    assert "Ready" in strip_html
    assert strip_html.count("Optional") == 2
    assert not any(ln.startswith("    ") for ln in strip_html.splitlines())

    def _make_matches(n_high: int, n_low: int):
        items = []
        thumbs = {}
        for i in range(n_high):
            p = f"Desi Sync/best_{i:02d}.jpg"
            items.append({"path": p, "distance": 0.25 + i * 0.005, "score_percent": round(90.0 - i, 1), "bbox": [10, 10, 60, 60]})
            thumbs[p] = thumb_bytes
        for j in range(n_low):
            p = f"Nukkad/low_{j:02d}.jpg"
            items.append({"path": p, "distance": 0.62 + j * 0.005, "score_percent": round(65.0 - j, 1), "bbox": [10, 10, 60, 60]})
            thumbs[p] = thumb_bytes
        return items, thumbs

    # Case A: 14 Best Matches + 3 Possible
    # 1) Before submitting review: strictly Top 10 visible + unlock banner (remaining 7 gated)
    matches_a, thumbs_a = _make_matches(14, 3)
    at_a = AppTest.from_file("app.py", default_timeout=60)
    at_a.session_state["last_results"] = {
        "search_id": "test_a",
        "mode": "Culrav '25",
        "is_sample_demo": False,
        "matches": matches_a,
        "threshold": 0.66,
        "memory_thumbnails": thumbs_a,
        "pipeline_stats": {"search_ms": 12.0},
    }
    at_a.run()
    assert not at_a.exception
    grid_mds_locked = [m.value for m in at_a.markdown if m.value.startswith('<div class="ff-gallery-grid">')]
    assert len(grid_mds_locked) == 1
    assert grid_mds_locked[0].count('class="ff-gallery-card"') == 10
    assert any("ff-unlock-gate" in m.value and "See 7 More Photo(s)" in m.value for m in at_a.markdown)
    assert any("ff-lightbox-hook" in str(h.proto) for h in at_a.get("html"))

    # 2) Mandatory star rating: clicking submit without picking a rating warns & keeps locked
    sub_btn = [b for b in at_a.button if b.key == "fb_submit_test_a"][0]
    at_a = sub_btn.click().run()
    assert any("star rating" in w.value.lower() for w in at_a.warning)
    assert len([m.value for m in at_a.markdown if m.value.startswith('<div class="ff-gallery-grid">')]) == 1

    # 3) Pick a star rating ("5 ★") and submit -> unlocks See More (4) & More Possible Matches (3)
    rating_radio = [r for r in at_a.radio if r.key == "fb_rating_radio_test_a"][0]
    at_a = rating_radio.set_value("5 ★").run()
    sub_btn2 = [b for b in at_a.button if b.key == "fb_submit_test_a"][0]
    at_a = sub_btn2.click().run()
    assert not at_a.exception
    grid_mds_unlocked = [m.value for m in at_a.markdown if m.value.startswith('<div class="ff-gallery-grid">')]
    assert len(grid_mds_unlocked) == 3
    assert grid_mds_unlocked[0].count('class="ff-gallery-card"') == 10
    assert grid_mds_unlocked[1].count('class="ff-gallery-card"') == 4
    assert grid_mds_unlocked[2].count('class="ff-gallery-card"') == 3
    exp_labels_a = [e.label for e in at_a.expander]
    assert any("See More (4 more Best Matches · 14 total)" in lbl for lbl in exp_labels_a)
    assert any("More Possible Matches (3 Low-Light & Side Angles)" in lbl for lbl in exp_labels_a)

    # Case B: only 4 Best Matches + 5 Possible -> strictly 4 upfront (no padding), no See More, 5 in Low-Light once unlocked
    matches_b, thumbs_b = _make_matches(4, 5)
    at_b = AppTest.from_file("app.py", default_timeout=60)
    at_b.session_state["submitted_feedback_ids"] = {"test_b": "Saved"}
    at_b.session_state["last_results"] = {
        "search_id": "test_b",
        "mode": "Culrav '25",
        "is_sample_demo": False,
        "matches": matches_b,
        "threshold": 0.66,
        "memory_thumbnails": thumbs_b,
        "pipeline_stats": {"search_ms": 9.0},
    }
    at_b.run()
    assert not at_b.exception
    grid_mds_b = [m.value for m in at_b.markdown if m.value.startswith('<div class="ff-gallery-grid">')]
    assert len(grid_mds_b) == 2
    assert grid_mds_b[0].count('class="ff-gallery-card"') == 4
    assert grid_mds_b[1].count('class="ff-gallery-card"') == 5
    exp_labels_b = [e.label for e in at_b.expander]
    assert not any("See More" in lbl for lbl in exp_labels_b)
    assert any("More Possible Matches (5 Low-Light & Side Angles)" in lbl for lbl in exp_labels_b)


def test_fastapi_backend_endpoints_and_zip_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import io

    from fastapi.testclient import TestClient
    from PIL import Image

    from api import main as api_main
    from facefind.matcher import FaceIndex
    from facefind.vision import init_thumbnail_db, save_thumbnail_record

    # Prepare tiny isolated index + SQLite preview pack
    vec = np.zeros((2, 512), dtype=np.float32)
    vec[0, 0] = 1.0
    vec[1, 1] = 1.0
    fake_db = FaceIndex(
        paths=["Desi Sync/p1.jpg", "Nukkad/p2.jpg"],
        embeddings=vec,
        engine=PRIMARY_ENGINE,
        bboxes=[[20, 20, 100, 100], [30, 30, 90, 90]],
    )
    thumbs_db = tmp_path / "thumbs.db"
    conn = init_thumbnail_db(thumbs_db)
    save_thumbnail_record(conn, "Desi Sync/p1.jpg", np.full((120, 160, 3), 90, dtype=np.uint8))
    conn.commit()
    conn.close()

    img_buf = io.BytesIO()
    Image.new("RGB", (160, 120), color=(30, 90, 160)).save(img_buf, format="JPEG")

    monkeypatch.setattr(api_main, "_resolve_mode_assets", lambda mode: ("fake.npz", str(thumbs_db)) if mode == "Culrav '25" else (None, None))
    monkeypatch.setattr(api_main, "get_cached_index", lambda _p: fake_db)
    monkeypatch.setattr(api_main, "get_cached_engine", lambda _e=PRIMARY_ENGINE: {"engine": PRIMARY_ENGINE})
    monkeypatch.setattr(api_main, "extract_selfie_embeddings", lambda *args, **kwargs: [vec[0]])

    client = TestClient(api_main.app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["ok"] is True
    assert h.json()["modes"]["Culrav '25"]["ready"] is True

    cfg = client.get("/api/config")
    assert cfg.status_code == 200
    assert cfg.json()["modes"][0]["id"] == "Culrav '25"

    search_resp = client.post(
        "/api/search",
        data={"mode": "Culrav '25", "threshold": "0.66", "preset": "Balanced (Recommended)", "session_id": "s_api"},
        files=[("files", ("front.jpg", img_buf.getvalue(), "image/jpeg"))],
    )
    assert search_resp.status_code == 200
    sjson = search_resp.json()
    assert len(sjson["matches"]) == 1
    assert sjson["matches"][0]["path"] == "Desi Sync/p1.jpg"
    assert sjson["matches"][0]["tier"] == "best"
    assert sjson["matches"][0]["preview_b64"].startswith("data:image/jpeg;base64,")
    assert sjson["matches"][0]["bbox_pct"] is not None

    # Path traversal guard on /api/zip
    bad_zip = client.post("/api/zip", json={"mode": "Culrav '25", "paths": ["../../etc/passwd"]})
    assert bad_zip.status_code == 400

    good_zip = client.post("/api/zip", json={"mode": "Culrav '25", "paths": ["Desi Sync/p1.jpg"]})
    assert good_zip.status_code == 200
    assert good_zip.headers["content-type"] == "application/zip"

    # Mandatory rating validation on /api/feedback
    bad_fb = client.post(
        "/api/feedback",
        json={"session_id": "s_api", "search_id": "123", "mode": "Culrav '25", "verdict": "nailed_it"},
    )
    assert bad_fb.status_code == 422

    # Admin auth rejection when unconfigured or invalid PIN
    admin_unauth = client.post("/api/admin/verify", json={"pin": "wrong"})
    assert admin_unauth.status_code in (401, 503)

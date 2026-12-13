"""FaceFind — Mobile-first AI Event Photo Search with Guided 3-Angle Capture & Live Visualizer."""

from __future__ import annotations

import io
import os
import tempfile
import time
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image

from facefind.config import (
    CULRAV_25_NPZ_PATH,
    CULRAV_25_THUMBS_PATH,
    CULRAV_26_NPZ_PATH,
    CULRAV_26_PKL_PATH,
    CULRAV_26_THUMBS_PATH,
    DEFAULT_DB_PATH,
    DEMO_GALLERY_DIR,
    DEMO_INDEX_PATH,
    DEMO_SELFIE_PATH,
    LEGACY_DEMO_INDEX_PATH,
    MAX_CLOUD_GALLERY_FILES,
    MAX_SELFIE_FILES,
    MAX_THRESHOLD,
    MIN_THRESHOLD,
    ONEDRIVE_URL,
    PRIMARY_ENGINE,
    THUMBNAIL_MAX_SIZE,
)
from facefind.hero import (
    build_live_pipeline_html,
    render_apple_hero,
    render_neural_deep_dive,
)
from facefind.matcher import (
    FaceIndex,
    find_matches,
    load_face_index,
    load_index_from_bytes,
    split_folder_and_name,
)
from facefind.styles import APPLE_CSS
from facefind.vision import (
    assess_selfie_quality,
    build_matches_zip,
    draw_face_box_overlay,
    extract_embeddings,
    extract_selfie_embeddings,
    index_uploaded_gallery,
    load_face_models,
    load_image_from_path,
    load_thumbnails_from_sqlite,
)

MODE_DEMO = "Demo Gallery"
MODE_LIVE = "Live Search"
MODE_CULRAV_25 = "Culrav '25"
MODE_CULRAV_26 = "Culrav '26 / Custom"

SENSITIVITY_PRESETS = {
    "Strict (Closest Matches Only)": 0.55,
    "Balanced (Recommended)": 0.66,
    "Wide Search (Stage / Drama / Low-Light)": 0.72,
}

st.set_page_config(
    page_title="FaceFind — Find Your Event Photos",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(APPLE_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False, max_entries=1)
def get_cached_engine(engine_name: str) -> dict[str, Any]:
    """Keep only the active AI engine in memory so Cloud stays fast and reliable."""
    return load_face_models(engine_name=engine_name)


@st.cache_data(show_spinner=False, max_entries=2)
def get_cached_index(db_path: str) -> FaceIndex:
    """Load and cache a saved photo index from disk."""
    return load_face_index(db_path)


def _render_selfie_guide() -> None:
    """Display a clean, beginner-friendly visual guide for getting maximum match accuracy."""
    with st.expander("✨ How to get the best matches (30-second guide)", expanded=False):
        g1, g2, g3 = st.columns(3)
        with g1:
            st.markdown(
                """
                <div class="bento-card">
                  <div class="bento-kicker">Tip 01 · Clear Photo</div>
                  <div class="bento-title">Use a Crisp Selfie</div>
                  <div class="bento-copy">Avoid tiny compressed WhatsApp profile icons (&lt;35 KB). A quick phone camera snap works best.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with g2:
            st.markdown(
                """
                <div class="bento-card">
                  <div class="bento-kicker">Tip 02 · Stage &amp; Drama</div>
                  <div class="bento-title">Add Left &amp; Right Angles</div>
                  <div class="bento-copy">Performing on stage? Adding optional side-angle selfies helps catch candids and dramatic expressions.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with g3:
            st.markdown(
                """
                <div class="bento-card">
                  <div class="bento-kicker">Tip 03 · Low Light</div>
                  <div class="bento-title">Try Wide Search</div>
                  <div class="bento-copy">If dark concert shots are missed, open Settings (top-left) and switch Match Mode to <b>Wide Search</b>.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_bento_features() -> None:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="bento-card">
              <div class="bento-kicker">Smart Vision</div>
              <div class="bento-title">Built for Stage Lights</div>
              <div class="bento-copy">Automatically boosts clarity on dark concert stages, spotlights, and crowded group photos.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="bento-card">
              <div class="bento-kicker">Angle Aware</div>
              <div class="bento-title">Catches Candid Shots</div>
              <div class="bento-copy">Guided Front, Left, and Right selfie angles find your face across smiles, glasses, and side profiles.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="bento-card">
              <div class="bento-kicker">Zero Scrolling</div>
              <div class="bento-title">One-Click ZIP &amp; Previews</div>
              <div class="bento-copy">Preview matched shots immediately and download them in one ZIP or jump straight to the exact file name.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_photo_grid(
    items: list[dict[str, Any]],
    show_boxes: bool,
    memory_thumbnails: dict[str, bytes] | None,
    source_shapes: dict[str, tuple[int, int]] | None,
) -> None:
    cols = st.columns(4)
    for idx, match in enumerate(items):
        path = match["path"]
        score = match["score_percent"]
        bbox = match.get("bbox")
        is_mem = bool(memory_thumbnails and path in memory_thumbnails)
        folder_name, file_name = split_folder_and_name(
            path,
            default_folder="Uploaded" if is_mem else "Gallery",
        )
        with cols[idx % 4]:
            try:
                if is_mem:
                    with Image.open(io.BytesIO(memory_thumbnails[path])) as im:  # type: ignore[index]
                        pil_img = im.convert("RGB")
                    src_shape = source_shapes.get(path) if source_shapes else None
                    caption_folder = folder_name if "/" in path or "\\" in path else "Uploaded"
                else:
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
                    caption_folder = folder_name

                if show_boxes and bbox is not None:
                    pil_img = draw_face_box_overlay(
                        pil_img,
                        bbox,
                        score_percent=score,
                        source_shape=src_shape,
                    )

                st.image(pil_img, width="stretch")
                st.caption(f"📂 {caption_folder} / {file_name} · {score}% match")
            except Exception:
                st.warning(f"Could not preview `{file_name}`.")


def _render_results(payload: dict[str, Any], top_n: int, show_boxes: bool) -> None:
    all_matches: list[dict[str, Any]] = payload["matches"]
    total_faces: int = payload["total_faces"]
    threshold_used: float = payload["threshold"]
    memory_thumbnails: dict[str, bytes] | None = payload.get("memory_thumbnails")
    source_shapes: dict[str, tuple[int, int]] | None = payload.get("source_shapes")
    pipeline_stats: dict[str, Any] = payload.get("pipeline_stats") or {}

    if pipeline_stats:
        st.markdown(build_live_pipeline_html(active_stage=5, stats=pipeline_stats), unsafe_allow_html=True)

    folder_map: list[str] = []
    for m in all_matches:
        is_mem = bool(memory_thumbnails and m["path"] in memory_thumbnails)
        folder, _ = split_folder_and_name(m["path"], default_folder="Uploaded" if is_mem else "Gallery")
        if folder not in folder_map:
            folder_map.append(folder)

    ctrl1, ctrl2 = st.columns([2, 1])
    with ctrl1:
        selected_folders = (
            st.multiselect(
                "Filter by Event Folder",
                options=folder_map,
                default=folder_map,
                key="event_folder_filter",
            )
            if len(folder_map) > 1
            else folder_map
        )
    with ctrl2:
        show_boxes_inline = st.toggle(
            "Show Detected Face Boxes",
            value=show_boxes,
            key="show_boxes_inline",
        )

    filtered = [
        m
        for m in all_matches
        if split_folder_and_name(
            m["path"],
            default_folder="Uploaded" if (memory_thumbnails and m["path"] in memory_thumbnails) else "Gallery",
        )[0]
        in selected_folders
    ][:top_n]

    if not filtered:
        st.info("No photos match the selected event folder filter.")
        return

    m1, m2, m3 = st.columns(3)
    m1.metric("Photos Found", len(filtered))
    m2.metric("Faces Checked", f"{total_faces:,}")
    search_ms = pipeline_stats.get("search_ms")
    m3.metric("Search Speed", f"{search_ms:.1f} ms" if search_ms is not None else "Instant")

    renderable = [
        m
        for m in filtered
        if (memory_thumbnails and m["path"] in memory_thumbnails) or os.path.exists(m["path"])
    ]

    high_conf_cutoff = max(0.50, threshold_used - 0.10)
    high_conf = [m for m in filtered if m["distance"] <= high_conf_cutoff]
    possible = [m for m in filtered if m["distance"] > high_conf_cutoff]

    if renderable:
        renderable_high = [m for m in high_conf if m in renderable]
        renderable_possible = [m for m in possible if m in renderable]

        if renderable_high:
            st.markdown(f"#### High-Confidence Matches ({len(renderable_high)})")
            _render_photo_grid(renderable_high, show_boxes_inline, memory_thumbnails, source_shapes)

        if renderable_possible:
            with st.expander(
                f"Possible Matches — Low-Light & Side-Profile ({len(renderable_possible)})",
                expanded=(len(renderable_high) == 0),
            ):
                _render_photo_grid(renderable_possible, show_boxes_inline, memory_thumbnails, source_shapes)
    else:
        st.info(
            "📍 **Where to grab your HD photos:** Raw festival photos aren't stored directly on this web page, "
            "so we've listed the exact **Event Folder** and **File Name** below. Copy any file name to grab it from the drive!"
        )

    st.divider()
    st.markdown("### Exact Folder & File Names")

    def _to_rows(subset: list[dict[str, Any]], tier_label: str) -> list[dict[str, Any]]:
        rows = []
        for rank, match in enumerate(subset, start=1):
            path = match["path"]
            is_mem = bool(memory_thumbnails and path in memory_thumbnails)
            folder_name, file_name = (
                ("Uploaded", os.path.basename(path))
                if (is_mem and "/" not in path and "\\" not in path)
                else split_folder_and_name(path)
            )
            rows.append(
                {
                    "Rank": rank,
                    "Tier": tier_label,
                    "Event Folder": folder_name,
                    "File Name": file_name,
                    "Match Confidence": f"{match['score_percent']}%",
                }
            )
        return rows

    rows = _to_rows(high_conf, "High Confidence") + _to_rows(possible, "Possible (Side/Stage)")
    df = pd.DataFrame(rows)
    st.dataframe(df, width="stretch", hide_index=True)

    dl1, dl2 = st.columns(2)
    with dl1:
        csv_buf = io.StringIO()
        df.to_csv(csv_buf, index=False)
        st.download_button(
            label="⬇️ Download Photo List (.csv)",
            data=csv_buf.getvalue(),
            file_name="facefind_matches.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl2:
        if renderable:
            zip_bytes = build_matches_zip(renderable, memory_thumbnails=memory_thumbnails)
            if zip_bytes:
                st.download_button(
                    label=f"📦 Download All Matches ({len(renderable)} photos .zip)",
                    data=zip_bytes,
                    file_name="facefind_matched_photos.zip",
                    mime="application/zip",
                    width="stretch",
                )


def _list_demo_gallery_paths() -> list[str]:
    if not os.path.isdir(DEMO_GALLERY_DIR):
        return []
    return sorted(
        os.path.join(DEMO_GALLERY_DIR, name)
        for name in os.listdir(DEMO_GALLERY_DIR)
        if name.lower().endswith((".jpg", ".jpeg", ".png"))
    )


def _resolve_demo_index_path() -> str | None:
    if os.path.exists(DEMO_INDEX_PATH):
        return DEMO_INDEX_PATH
    if os.path.exists(LEGACY_DEMO_INDEX_PATH):
        return LEGACY_DEMO_INDEX_PATH
    return None


def _resolve_culrav25_path() -> str | None:
    if os.path.exists(CULRAV_25_NPZ_PATH):
        return CULRAV_25_NPZ_PATH
    if os.path.exists(DEFAULT_DB_PATH):
        return DEFAULT_DB_PATH
    return None


def _resolve_culrav26_path() -> str | None:
    if os.path.exists(CULRAV_26_NPZ_PATH):
        return CULRAV_26_NPZ_PATH
    if os.path.exists(CULRAV_26_PKL_PATH):
        return CULRAV_26_PKL_PATH
    return None


def _load_archive_match_thumbs(
    matches: list[dict[str, Any]],
    thumbs_db_path: str | None,
    uploaded_thumbs_file: Any | None,
) -> dict[str, bytes] | None:
    """Fetch only the matched preview thumbnails (~10-20 KB each) from a SQLite pack."""
    matched_paths = [m["path"] for m in matches]
    if not matched_paths:
        return None

    if uploaded_thumbs_file is not None:
        uploaded_thumbs_file.seek(0)
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
            tmp.write(uploaded_thumbs_file.read())
            tmp_path = tmp.name
        try:
            thumbs = load_thumbnails_from_sqlite(tmp_path, matched_paths)
            return thumbs or None
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    if thumbs_db_path and os.path.exists(thumbs_db_path):
        thumbs = load_thumbnails_from_sqlite(thumbs_db_path, matched_paths)
        return thumbs or None

    return None


def main() -> None:
    demo_index_path = _resolve_demo_index_path()
    demo_available = demo_index_path is not None and bool(_list_demo_gallery_paths())
    culrav25_path = _resolve_culrav25_path()
    culrav26_path = _resolve_culrav26_path()

    render_apple_hero()

    mode = st.radio(
        "Choose Mode",
        options=[MODE_DEMO, MODE_LIVE, MODE_CULRAV_25, MODE_CULRAV_26],
        index=0,
        horizontal=True,
        label_visibility="collapsed",
    )

    with st.sidebar:
        st.markdown("## ⚙️ Search Settings")
        st.caption("Optional fine-tuning for tricky stage lighting or side angles.")
        preset = st.selectbox(
            "Match Mode",
            options=list(SENSITIVITY_PRESETS.keys()),
            index=1,
        )
        default_t = SENSITIVITY_PRESETS[preset]
        threshold = st.slider(
            "Search Flexibility",
            min_value=MIN_THRESHOLD,
            max_value=MAX_THRESHOLD,
            value=default_t,
            step=0.01,
            help="Slide right to catch harder side-angles & dim stage lighting; slide left for stricter matches.",
        )
        top_n = st.slider("Max photos to show", min_value=5, max_value=100, value=30)
        default_show_boxes = st.toggle("Show Detected Face Boxes by default", value=True)

    uploaded_gallery = None
    uploaded_index_file = None
    uploaded_thumbs_file = None
    use_sample_selfie = False
    selfie_front = None
    selfie_left = None
    selfie_right = None
    camera_photo = None

    with st.container(border=True):
        if mode == MODE_LIVE:
            st.markdown("#### 1. Add Group / Event Photos")
            uploaded_gallery = st.file_uploader(
                f"Drop up to {MAX_CLOUD_GALLERY_FILES} event photos to scan",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                help="Photos are resized cleanly while keeping facial details sharp.",
            )
        elif mode == MODE_CULRAV_25:
            col_a, col_b = st.columns([2, 1])
            with col_a:
                if culrav25_path:
                    st.success("🎉 Culrav '25 Archive ready — 10,305 festival faces indexed.")
                else:
                    uploaded_index_file = st.file_uploader(
                        "Upload Culrav '25 photo index (.npz / .pkl)",
                        type=["npz", "pkl"],
                        accept_multiple_files=False,
                    )
            with col_b:
                st.link_button(
                    "☁️ Open Culrav '25 Drive",
                    ONEDRIVE_URL,
                    type="secondary",
                    width="stretch",
                )
        elif mode == MODE_CULRAV_26:
            if culrav26_path:
                st.success("🚀 Culrav '26 Archive ready!")
            else:
                st.info(
                    "🚀 **Culrav '26 Archive Portal:** Once Culrav '26 photos are edited and scanned with "
                    "`scripts/build_index.py`, students will drop their selfie here to get exact folders, file names, "
                    "and instant compressed preview cards before grabbing the 25–30 MB originals."
                )
            u1, u2 = st.columns(2)
            with u1:
                uploaded_index_file = st.file_uploader(
                    "Upload saved photo index (.npz or .pkl)",
                    type=["npz", "pkl"],
                    accept_multiple_files=False,
                )
            with u2:
                uploaded_thumbs_file = st.file_uploader(
                    "Optional: Upload preview thumbnail pack (.db)",
                    type=["db", "sqlite"],
                    accept_multiple_files=False,
                    help="Tiny ~10-20 KB previews per photo so students can visually verify matches.",
                )

        st.markdown("#### Add Your Selfie")
        _render_selfie_guide()

        tab_upload, tab_camera = st.tabs(["📤 Guided Multi-Angle Upload", "📷 Take Selfie (Camera)"])

        with tab_upload:
            if mode == MODE_DEMO:
                c_chk, c_prev = st.columns([2, 1])
                with c_chk:
                    use_sample_selfie = st.checkbox(
                        "Use built-in stage selfie (1-click demo)",
                        value=os.path.exists(DEMO_SELFIE_PATH),
                    )
                with c_prev:
                    if use_sample_selfie and os.path.exists(DEMO_SELFIE_PATH):
                        st.image(DEMO_SELFIE_PATH, caption="Sample Stage Selfie", width=130)

            if not use_sample_selfie:
                s1, s2, s3 = st.columns(3)
                with s1:
                    selfie_front = st.file_uploader(
                        "1. Front Face (Required)",
                        type=["jpg", "jpeg", "png"],
                        key="selfie_front_slot",
                        help="Clear, well-lit photo looking forward.",
                    )
                with s2:
                    selfie_left = st.file_uploader(
                        "2. Left Angle (Optional Boost)",
                        type=["jpg", "jpeg", "png"],
                        key="selfie_left_slot",
                        help="Helps match left-facing stage & drama shots.",
                    )
                with s3:
                    selfie_right = st.file_uploader(
                        "3. Right / Candid (Optional Boost)",
                        type=["jpg", "jpeg", "png"],
                        key="selfie_right_slot",
                        help="Helps match right-facing or smiling shots.",
                    )

        with tab_camera:
            camera_photo = st.camera_input("Snap a crisp selfie right from your phone or webcam")
            if camera_photo is not None:
                use_sample_selfie = False

        # Live Selfie Quality Check as soon as user provides a front/camera photo
        primary_check_file = camera_photo or selfie_front
        if primary_check_file is not None and not use_sample_selfie:
            try:
                primary_check_file.seek(0)
                q_report = assess_selfie_quality(
                    primary_check_file.read(),
                    loaded_engine=get_cached_engine(PRIMARY_ENGINE),
                )
                primary_check_file.seek(0)
                if not q_report["ok"]:
                    st.error(f"⚠️ {q_report['message']}")
                elif q_report["warnings"]:
                    st.warning(f"⚠️ {q_report['message']} " + " ".join(q_report["warnings"]))
                else:
                    st.success(f"✅ {q_report['message']}")
            except Exception:
                pass

        search_clicked = st.button("⚡ Find My Photos", type="primary", width="stretch")

    if mode == MODE_DEMO and demo_available:
        with st.expander("Preview Sample Gallery Photos", expanded=False):
            demo_paths = _list_demo_gallery_paths()
            preview_cols = st.columns(min(4, max(1, len(demo_paths))))
            for idx, img_path in enumerate(demo_paths):
                with preview_cols[idx % len(preview_cols)]:
                    st.image(img_path, caption=os.path.basename(img_path), width="stretch")

    target_selfie_files = [
        f for f in (camera_photo, selfie_front, selfie_left, selfie_right) if f is not None
    ]

    if search_clicked:
        valid_to_run = True
        if mode == MODE_DEMO and not demo_available:
            st.error("Sample gallery photos are missing under `sample_data/`.")
            valid_to_run = False
        elif mode == MODE_LIVE and not uploaded_gallery:
            st.warning("Please add at least 1 group or event photo above first.")
            valid_to_run = False
        elif mode == MODE_CULRAV_25 and not culrav25_path and not uploaded_index_file:
            st.error("Culrav '25 index file is missing. Please upload a `.npz` or `.pkl` file.")
            valid_to_run = False
        elif mode == MODE_CULRAV_26 and not culrav26_path and not uploaded_index_file:
            st.warning("Upload a `.npz` or `.pkl` archive above (or wait for Culrav '26 to go live).")
            valid_to_run = False
        elif not use_sample_selfie and not target_selfie_files:
            st.warning("Please upload or snap a selfie above (or check the sample selfie in Demo Gallery).")
            valid_to_run = False

        if valid_to_run:
            if len(target_selfie_files) > MAX_SELFIE_FILES:
                target_selfie_files = target_selfie_files[:MAX_SELFIE_FILES]

            pipe_box = st.empty()
            live_stats: dict[str, Any] = {}

            try:
                database: FaceIndex
                memory_thumbnails: dict[str, bytes] | None = None
                source_shapes: dict[str, tuple[int, int]] | None = None
                verify_paths = False
                thumbs_db_candidate: str | None = None

                if mode == MODE_DEMO and demo_index_path:
                    pipe_box.markdown(build_live_pipeline_html(1, live_stats), unsafe_allow_html=True)
                    database = get_cached_index(demo_index_path)
                    verify_paths = True
                    live_stats["faces_detected"] = len(database)
                    live_stats["vectors_total"] = len(database)
                elif mode == MODE_CULRAV_25:
                    pipe_box.markdown(build_live_pipeline_html(1, live_stats), unsafe_allow_html=True)
                    if culrav25_path:
                        database = get_cached_index(culrav25_path)
                    else:
                        uploaded_index_file.seek(0)
                        database = load_index_from_bytes(uploaded_index_file.read(), uploaded_index_file.name)
                    thumbs_db_candidate = CULRAV_25_THUMBS_PATH
                    live_stats["vectors_total"] = len(database)
                elif mode == MODE_CULRAV_26:
                    pipe_box.markdown(build_live_pipeline_html(1, live_stats), unsafe_allow_html=True)
                    if uploaded_index_file is not None:
                        uploaded_index_file.seek(0)
                        database = load_index_from_bytes(uploaded_index_file.read(), uploaded_index_file.name)
                    else:
                        database = get_cached_index(culrav26_path)  # type: ignore[arg-type]
                    thumbs_db_candidate = CULRAV_26_THUMBS_PATH
                    live_stats["vectors_total"] = len(database)
                else:  # MODE_LIVE
                    if len(uploaded_gallery) > MAX_CLOUD_GALLERY_FILES:
                        st.warning(f"Scanning the first {MAX_CLOUD_GALLERY_FILES} uploaded photos.")

                    pipe_box.markdown(
                        build_live_pipeline_html(1, {"photos_total": min(len(uploaded_gallery), MAX_CLOUD_GALLERY_FILES)}),
                        unsafe_allow_html=True,
                    )
                    engine_ctx = get_cached_engine(PRIMARY_ENGINE)

                    def _on_progress(current: int, total: int, filename: str, faces_so_far: int) -> None:
                        pipe_box.markdown(
                            build_live_pipeline_html(
                                2,
                                {
                                    "photos_done": current,
                                    "photos_total": total,
                                    "current_file": filename,
                                    "faces_detected": faces_so_far,
                                    "vectors_total": faces_so_far,
                                },
                            ),
                            unsafe_allow_html=True,
                        )

                    database, memory_thumbnails, source_shapes, skipped, live_stats = index_uploaded_gallery(
                        uploaded_gallery,
                        loaded_engine=engine_ctx,
                        max_files=MAX_CLOUD_GALLERY_FILES,
                        progress_callback=_on_progress,
                    )
                    live_stats["photos_done"] = live_stats["photos_scanned"]
                    live_stats["photos_total"] = live_stats["photos_scanned"]
                    live_stats["vectors_total"] = len(database)

                    if skipped:
                        st.warning(f"Couldn't spot a clear face in {len(skipped)} photo(s): {', '.join(skipped)}")
                    if len(database) == 0:
                        pipe_box.empty()
                        st.error("No faces were detected in the uploaded group photos.")
                        database = FaceIndex(paths=[], embeddings=database.embeddings)

                if len(database) > 0:
                    active_engine_name = database.engine or PRIMARY_ENGINE
                    pipe_box.markdown(build_live_pipeline_html(3, live_stats), unsafe_allow_html=True)
                    loaded_engine = get_cached_engine(active_engine_name)

                    if use_sample_selfie and os.path.exists(DEMO_SELFIE_PATH):
                        sample_img = load_image_from_path(DEMO_SELFIE_PATH)
                        selfie_vectors = extract_embeddings(
                            sample_img,
                            loaded_engine=loaded_engine,
                            engine_name=active_engine_name,
                            enforce_detection=True,
                            use_tta=(active_engine_name == PRIMARY_ENGINE),
                        )[:1]
                    else:
                        selfie_vectors = extract_selfie_embeddings(
                            target_selfie_files,
                            loaded_engine=loaded_engine,
                            engine_name=active_engine_name,
                        )

                    pipe_box.markdown(build_live_pipeline_html(4, live_stats), unsafe_allow_html=True)
                    t_search0 = time.perf_counter()
                    matches = find_matches(
                        selfie_embeddings=selfie_vectors,
                        database=database,
                        threshold=threshold,
                        top_n=top_n,
                        verify_paths=verify_paths,
                    )
                    live_stats["search_ms"] = (time.perf_counter() - t_search0) * 1000.0
                    pipe_box.empty()

                    if memory_thumbnails is None and matches:
                        memory_thumbnails = _load_archive_match_thumbs(
                            matches,
                            thumbs_db_path=thumbs_db_candidate,
                            uploaded_thumbs_file=uploaded_thumbs_file,
                        )

                    if not matches:
                        st.session_state.pop("last_results", None)
                        st.markdown(build_live_pipeline_html(5, live_stats), unsafe_allow_html=True)
                        st.info(
                            "No matches found with the current setting. "
                            "Open **Search Settings** (top-left `>>`) and try **Wide Search**, or add Left/Right selfie angles."
                        )
                    else:
                        st.session_state["last_results"] = {
                            "mode": mode,
                            "matches": matches,
                            "total_faces": len(database),
                            "threshold": threshold,
                            "memory_thumbnails": memory_thumbnails,
                            "source_shapes": source_shapes,
                            "pipeline_stats": live_stats,
                        }

            except ValueError as exc:
                pipe_box.empty()
                st.error(f"Couldn't process photo: {exc}")
            except FileNotFoundError as exc:
                pipe_box.empty()
                st.error(f"Missing file: {exc}")
            except Exception as exc:
                pipe_box.empty()
                st.error(f"Something went wrong while searching: {exc}")

    cached_res = st.session_state.get("last_results")
    if cached_res and cached_res.get("mode") == mode:
        st.success(f"Found {len(cached_res['matches'])} photo(s) with you in them!")
        _render_results(cached_res, top_n=top_n, show_boxes=default_show_boxes)
    elif not search_clicked:
        _render_bento_features()

    st.divider()
    render_neural_deep_dive()


if __name__ == "__main__":
    main()

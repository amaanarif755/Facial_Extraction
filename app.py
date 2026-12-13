"""FaceFind — Friendly AI Event Photo Search with an Apple-style UI & Neural Deep-Dive."""

from __future__ import annotations

import io
import os
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image

from facefind.config import (
    CULRAV_25_NPZ_PATH,
    CULRAV_26_NPZ_PATH,
    CULRAV_26_PKL_PATH,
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
from facefind.hero import render_apple_hero, render_neural_deep_dive
from facefind.matcher import (
    FaceIndex,
    find_matches,
    load_face_index,
    load_index_from_bytes,
    split_folder_and_name,
)
from facefind.styles import APPLE_CSS
from facefind.vision import (
    extract_embeddings,
    extract_selfie_embeddings,
    index_uploaded_gallery,
    load_face_models,
    load_image_from_path,
)

MODE_DEMO = "Demo Gallery"
MODE_LIVE = "Live Search"
MODE_CULRAV_25 = "Culrav '25"
MODE_CULRAV_26 = "Culrav '26 / Custom"

SENSITIVITY_PRESETS = {
    "Strict (Closest Matches Only)": 0.52,
    "Balanced (Recommended)": 0.62,
    "Wide Search (Side Angles & Dim Lights)": 0.70,
}

st.set_page_config(
    page_title="FaceFind — Find Your Event Photos",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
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
              <div class="bento-copy">Recognizes your face across smiles, glasses, microphones, and side-profile angles.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="bento-card">
              <div class="bento-kicker">Zero Scrolling</div>
              <div class="bento-title">Exact Folder &amp; File</div>
              <div class="bento-copy">Skip digging through thousands of drive photos—jump straight to the exact file name.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_results(
    matches: list[dict[str, Any]],
    top_n: int,
    total_faces: int,
    memory_thumbnails: dict[str, bytes] | None = None,
) -> None:
    displayed = matches[:top_n]
    m1, m2, m3 = st.columns(3)
    m1.metric("Photos Found", len(matches))
    m2.metric("Showing Top", len(displayed))
    m3.metric("Faces Checked", f"{total_faces:,}")

    renderable = [
        m
        for m in displayed
        if (memory_thumbnails and m["path"] in memory_thumbnails) or os.path.exists(m["path"])
    ]

    if renderable:
        cols = st.columns(4)
        for idx, match in enumerate(renderable):
            path = match["path"]
            score = match["score_percent"]
            folder_name, file_name = split_folder_and_name(
                path,
                default_folder="Uploaded" if (memory_thumbnails and path in memory_thumbnails) else "Gallery",
            )
            with cols[idx % 4]:
                try:
                    if memory_thumbnails and path in memory_thumbnails:
                        st.image(memory_thumbnails[path], width="stretch")
                        caption_folder = "Uploaded"
                    else:
                        with Image.open(path) as img:
                            img.thumbnail(THUMBNAIL_MAX_SIZE)
                            st.image(img.copy(), width="stretch")
                        caption_folder = folder_name
                    st.caption(f"📂 {caption_folder} / {file_name} · {score}% match")
                except Exception:
                    st.warning(f"Could not preview `{file_name}`.")
    else:
        st.info(
            "📍 **Where to grab your HD photos:** Raw festival photos aren't stored directly on this web page, "
            "so we've listed the exact **Event Folder** and **File Name** below. Copy any file name to find it in the drive!"
        )

    st.divider()
    st.markdown("### Your Photo Locations")
    table_rows = []
    for rank, match in enumerate(displayed, start=1):
        path = match["path"]
        if memory_thumbnails and path in memory_thumbnails:
            folder_name, file_name = "Uploaded", os.path.basename(path)
        else:
            folder_name, file_name = split_folder_and_name(path)
        table_rows.append(
            {
                "Rank": rank,
                "Event Folder": folder_name,
                "File Name": file_name,
                "Match Confidence": f"{match['score_percent']}%",
            }
        )

    df = pd.DataFrame(table_rows)
    st.dataframe(df, width="stretch", hide_index=True)

    csv_buf = io.StringIO()
    df.to_csv(csv_buf, index=False)
    st.download_button(
        label="⬇️ Download Photo List (CSV)",
        data=csv_buf.getvalue(),
        file_name="facefind_matches.csv",
        mime="text/csv",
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


def main() -> None:
    demo_index_path = _resolve_demo_index_path()
    demo_available = demo_index_path is not None and bool(_list_demo_gallery_paths())
    culrav25_path = _resolve_culrav25_path()
    culrav26_path = _resolve_culrav26_path()

    # Kinetic Apple-style hero showcase
    render_apple_hero()

    # Clean top segmented mode selector
    mode = st.segmented_control(
        "Choose Mode",
        options=[MODE_DEMO, MODE_LIVE, MODE_CULRAV_25, MODE_CULRAV_26],
        default=MODE_DEMO,
        label_visibility="collapsed",
        width="stretch",
    )
    if mode is None:
        mode = MODE_DEMO

    with st.sidebar:
        st.markdown("## ◈ FaceFind")
        st.caption("Upload a selfie and find your photos in seconds.")
        st.divider()

        uploaded_gallery = None
        uploaded_index_file = None
        use_sample_selfie = False
        uploaded_selfies = None

        if mode == MODE_DEMO:
            st.markdown("### Your Sample Selfie")
            use_sample_selfie = st.checkbox(
                "Use built-in stage selfie",
                value=os.path.exists(DEMO_SELFIE_PATH),
                help="Try FaceFind right away using the built-in stage photo.",
            )
            if use_sample_selfie and os.path.exists(DEMO_SELFIE_PATH):
                st.image(DEMO_SELFIE_PATH, caption="Sample Stage Selfie", width=165)
            else:
                uploaded_selfies = st.file_uploader(
                    "Or upload 1–3 selfies",
                    type=["jpg", "jpeg", "png"],
                    accept_multiple_files=True,
                )

        elif mode == MODE_LIVE:
            st.markdown("### 1. Upload Event Photos")
            uploaded_gallery = st.file_uploader(
                f"Drop up to {MAX_CLOUD_GALLERY_FILES} group photos",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                help="High-res photos are automatically optimized while preserving facial detail.",
            )
            st.markdown("### 2. Upload Your Selfie")
            uploaded_selfies = st.file_uploader(
                f"Drop 1–{MAX_SELFIE_FILES} clear selfies",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )

        elif mode == MODE_CULRAV_25:
            st.markdown("### Culrav '25 Photos")
            if culrav25_path:
                st.success("10,305 festival faces ready to search!")
            else:
                uploaded_index_file = st.file_uploader(
                    "Upload Culrav '25 photo index (.npz / .pkl)",
                    type=["npz", "pkl"],
                    accept_multiple_files=False,
                )
            st.markdown("### Upload Your Selfie")
            uploaded_selfies = st.file_uploader(
                f"Drop 1–{MAX_SELFIE_FILES} clear selfies",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )

        else:  # MODE_CULRAV_26
            st.markdown("### Culrav '26 / Custom Archive")
            if culrav26_path:
                st.success("Culrav '26 photo archive ready!")
            uploaded_index_file = st.file_uploader(
                "Upload a saved photo index (.npz or .pkl)",
                type=["npz", "pkl"],
                accept_multiple_files=False,
                help="For event organizers uploading large pre-scanned fest archives (up to 500 MB).",
            )
            st.markdown("### Upload Your Selfie")
            uploaded_selfies = st.file_uploader(
                f"Drop 1–{MAX_SELFIE_FILES} clear selfies",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )

        st.divider()
        st.markdown("### Search Accuracy")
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

        search_clicked = st.button("⚡ Find My Photos", type="primary", width="stretch")

    if mode == MODE_CULRAV_25:
        st.link_button("☁️ Open Culrav '25 Google/OneDrive Folder", ONEDRIVE_URL, type="secondary")

    if mode == MODE_DEMO and demo_available:
        with st.expander("Preview Sample Gallery Photos", expanded=not search_clicked):
            demo_paths = _list_demo_gallery_paths()
            preview_cols = st.columns(min(4, max(1, len(demo_paths))))
            for idx, img_path in enumerate(demo_paths):
                with preview_cols[idx % len(preview_cols)]:
                    st.image(img_path, caption=os.path.basename(img_path), width="stretch")

    if mode == MODE_CULRAV_26 and not culrav26_path and not uploaded_index_file:
        st.info(
            "🚀 **Culrav '26 Coming Soon:** Once Culrav '26 photos are scanned and uploaded, "
            "students can drop a single selfie here to get the exact folder and file name of every shot they're in."
        )

    if not search_clicked:
        _render_bento_features()
        st.caption("Pick a selfie on the left and click **Find My Photos** to start.")
    else:
        # --- VALIDATION ---
        valid_to_run = True
        if mode == MODE_DEMO and not demo_available:
            st.error("Sample gallery photos are missing under `sample_data/`.")
            valid_to_run = False
        elif mode == MODE_LIVE and not uploaded_gallery:
            st.warning("Please upload at least 1 group photo on the left first.")
            valid_to_run = False
        elif mode == MODE_CULRAV_25 and not culrav25_path and not uploaded_index_file:
            st.error("Culrav '25 index file is missing. Upload a `.npz` or `.pkl` file on the left.")
            valid_to_run = False
        elif mode == MODE_CULRAV_26 and not culrav26_path and not uploaded_index_file:
            st.warning("Culrav '26 isn't live yet—upload a `.npz` or `.pkl` archive on the left to search it.")
            valid_to_run = False
        elif not use_sample_selfie and not uploaded_selfies:
            st.warning("Please upload at least 1 selfie on the left (or enable the sample selfie in Demo Gallery).")
            valid_to_run = False

        if valid_to_run:
            if uploaded_selfies and len(uploaded_selfies) > MAX_SELFIE_FILES:
                st.warning(f"Using your first {MAX_SELFIE_FILES} selfies for best accuracy.")
                uploaded_selfies = uploaded_selfies[:MAX_SELFIE_FILES]

            try:
                database: FaceIndex
                memory_thumbnails: dict[str, bytes] | None = None
                verify_paths = False

                if mode == MODE_DEMO and demo_index_path:
                    database = get_cached_index(demo_index_path)
                    verify_paths = True
                elif mode == MODE_CULRAV_25:
                    with st.spinner("Opening Culrav '25 photo index..."):
                        if culrav25_path:
                            database = get_cached_index(culrav25_path)
                        else:
                            uploaded_index_file.seek(0)
                            database = load_index_from_bytes(uploaded_index_file.read(), uploaded_index_file.name)
                elif mode == MODE_CULRAV_26:
                    with st.spinner("Loading photo archive..."):
                        if uploaded_index_file is not None:
                            uploaded_index_file.seek(0)
                            database = load_index_from_bytes(uploaded_index_file.read(), uploaded_index_file.name)
                        else:
                            database = get_cached_index(culrav26_path)  # type: ignore[arg-type]
                else:  # MODE_LIVE
                    if len(uploaded_gallery) > MAX_CLOUD_GALLERY_FILES:
                        st.warning(f"Scanning the first {MAX_CLOUD_GALLERY_FILES} uploaded photos.")
                    with st.spinner("Waking up FaceFind AI..."):
                        engine_ctx = get_cached_engine(PRIMARY_ENGINE)

                    progress_bar = st.progress(0.0, text="Scanning your uploaded photos...")

                    def _on_progress(current: int, total: int, filename: str) -> None:
                        progress_bar.progress(current / total, text=f"Scanning photo {current} of {total}: {filename}")

                    database, memory_thumbnails, skipped = index_uploaded_gallery(
                        uploaded_gallery,
                        loaded_engine=engine_ctx,
                        max_files=MAX_CLOUD_GALLERY_FILES,
                        progress_callback=_on_progress,
                    )
                    progress_bar.empty()

                    if skipped:
                        st.warning(f"Couldn't spot a clear face in {len(skipped)} photo(s): {', '.join(skipped)}")
                    if len(database) == 0:
                        st.error("No faces were detected in the uploaded group photos.")
                        database = FaceIndex(paths=[], embeddings=database.embeddings)

                if len(database) > 0:
                    active_engine_name = database.engine or PRIMARY_ENGINE
                    with st.spinner("Studying your selfie..."):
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
                                uploaded_selfies or [],
                                loaded_engine=loaded_engine,
                                engine_name=active_engine_name,
                            )

                    with st.spinner(f"Searching across {len(database):,} faces..."):
                        matches = find_matches(
                            selfie_embeddings=selfie_vectors,
                            database=database,
                            threshold=threshold,
                            top_n=top_n,
                            verify_paths=verify_paths,
                        )

                    if not matches:
                        st.info(
                            "No matches found with the current setting. "
                            "Try switching Match Mode to **Wide Search** or sliding **Search Flexibility** to the right."
                        )
                    else:
                        st.success(f"Found {len(matches)} photo(s) with you in them!")
                        _render_results(
                            matches=matches,
                            top_n=top_n,
                            total_faces=len(database),
                            memory_thumbnails=memory_thumbnails,
                        )

            except ValueError as exc:
                st.error(f"Couldn't process photo: {exc}")
            except FileNotFoundError as exc:
                st.error(f"Missing file: {exc}")
            except Exception as exc:
                st.error(f"Something went wrong while searching: {exc}")

    # Bottom interactive Neural Network Deep-Dive for curious visitors scrolling down
    st.divider()
    render_neural_deep_dive()


if __name__ == "__main__":
    main()

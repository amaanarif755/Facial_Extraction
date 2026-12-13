"""FaceFind — Apple-inspired AI Event Photo Search powered by InsightFace + FAISS."""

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
    DEFAULT_THRESHOLD,
    DEMO_GALLERY_DIR,
    DEMO_INDEX_PATH,
    DEMO_SELFIE_PATH,
    LEGACY_DEMO_INDEX_PATH,
    LEGACY_ENGINE,
    MAX_CLOUD_GALLERY_FILES,
    MAX_SELFIE_FILES,
    MAX_THRESHOLD,
    MIN_THRESHOLD,
    ONEDRIVE_URL,
    PRIMARY_ENGINE,
    THUMBNAIL_MAX_SIZE,
)
from facefind.hero import render_apple_hero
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
    "Strict (Fewer False Positives)": 0.52,
    "Balanced (Recommended)": 0.62,
    "High Recall (Side Angles / Stage Lights)": 0.70,
}

st.set_page_config(
    page_title="FaceFind — AI Event Photo Search",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(APPLE_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False, max_entries=1)
def get_cached_engine(engine_name: str) -> dict[str, Any]:
    """Keep only the active neural engine in RAM so Cloud stays safely under 1 GB."""
    return load_face_models(engine_name=engine_name)


@st.cache_data(show_spinner=False, max_entries=2)
def get_cached_index(db_path: str) -> FaceIndex:
    """Load and cache a FAISS-ready FaceIndex from disk."""
    return load_face_index(db_path)


def _render_bento_features() -> None:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="bento-card">
              <div class="bento-kicker">Precision Detection</div>
              <div class="bento-title">SCRFD-10G + Dense Pass</div>
              <div class="bento-copy">Automatically escalates to a 1024px detector grid when distant stage or crowd faces are subtle.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="bento-card">
              <div class="bento-kicker">Pose Robustness</div>
              <div class="bento-title">Flip TTA + Prototype Fusion</div>
              <div class="bento-copy">Averages original and horizontally mirrored selfie embeddings to match both left and right stage angles.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="bento-card">
              <div class="bento-kicker">Massive Scale</div>
              <div class="bento-title">FAISS + Compressed .npz</div>
              <div class="bento-copy">Compresses 200+ MB .pkl archives ~80% and searches 10,000+ event photos in under 2 milliseconds.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_results(
    matches: list[dict[str, Any]],
    top_n: int,
    total_faces: int,
    engine_used: str,
    memory_thumbnails: dict[str, bytes] | None = None,
) -> None:
    displayed = matches[:top_n]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Unique Photos Matched", len(matches))
    m2.metric("Showing Top Results", len(displayed))
    m3.metric("Faces Indexed", f"{total_faces:,}")
    m4.metric("Engine", "ArcFace R50 ONNX" if engine_used == PRIMARY_ENGINE else "ArcFace Legacy")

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
                    st.warning(f"Could not render preview for `{file_name}`.")
    else:
        st.info(
            "📍 **Cloud Archive Index Mode:** Raw festival photos stay private off-cloud, "
            "so exact **Event / Folder** and **File Name** locations are listed below—copy any filename to download the HD original."
        )

    st.divider()
    st.markdown("### Exact Photo Locations")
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
                "Event / Folder": folder_name,
                "File Name": file_name,
                "Cosine Distance": round(match["distance"], 4),
                "Similarity": f"{match['score_percent']}%",
            }
        )

    df = pd.DataFrame(table_rows)
    st.dataframe(df, width="stretch", hide_index=True)

    csv_buf = io.StringIO()
    df.to_csv(csv_buf, index=False)
    st.download_button(
        label="⬇️ Download Match Locations (CSV)",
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
        "Workspace Mode",
        options=[MODE_DEMO, MODE_LIVE, MODE_CULRAV_25, MODE_CULRAV_26],
        default=MODE_DEMO,
        label_visibility="collapsed",
        width="stretch",
    )
    if mode is None:
        mode = MODE_DEMO

    with st.sidebar:
        st.markdown("## ◈ FaceFind Studio")
        st.caption("InsightFace SCRFD + ArcFace R50 + FAISS")
        st.divider()

        uploaded_gallery = None
        uploaded_index_file = None
        use_sample_selfie = False
        uploaded_selfies = None

        if mode == MODE_DEMO:
            st.markdown("### Sample Selfie")
            use_sample_selfie = st.checkbox(
                "Use built-in stage selfie",
                value=os.path.exists(DEMO_SELFIE_PATH),
                help="Tests FaceFind instantly with the built-in sample selfie against the demo gallery.",
            )
            if use_sample_selfie and os.path.exists(DEMO_SELFIE_PATH):
                st.image(DEMO_SELFIE_PATH, caption="Built-in Sample Selfie", width=165)
            else:
                uploaded_selfies = st.file_uploader(
                    "Or upload 1–3 selfies",
                    type=["jpg", "jpeg", "png"],
                    accept_multiple_files=True,
                )

        elif mode == MODE_LIVE:
            st.markdown("### 1. Event / Group Photos")
            uploaded_gallery = st.file_uploader(
                f"Upload up to {MAX_CLOUD_GALLERY_FILES} photos",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                help="Processed at up to 1600px with adaptive dense detection inside ~300 MB RAM.",
            )
            st.markdown("### 2. Your Selfie(s)")
            uploaded_selfies = st.file_uploader(
                f"Upload 1–{MAX_SELFIE_FILES} clear selfies",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )

        elif mode == MODE_CULRAV_25:
            st.markdown("### Culrav '25 Archive")
            if culrav25_path:
                st.success("10,305 pre-trained festival faces ready.")
            else:
                uploaded_index_file = st.file_uploader(
                    "Upload Culrav '25 index (.npz / .pkl)",
                    type=["npz", "pkl"],
                    accept_multiple_files=False,
                )
            st.markdown("### Your Selfie(s)")
            uploaded_selfies = st.file_uploader(
                f"Upload 1–{MAX_SELFIE_FILES} clear selfies",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )

        else:  # MODE_CULRAV_26
            st.markdown("### Culrav '26 / Custom Index")
            if culrav26_path:
                st.success("Pre-trained Culrav '26 archive ready.")
            uploaded_index_file = st.file_uploader(
                "Upload trained .npz or .pkl index (up to 500 MB)",
                type=["npz", "pkl"],
                accept_multiple_files=False,
                help="Tip: Run `python scripts/build_index.py` locally to create a compact .npz index for 10,000+ photos.",
            )
            st.markdown("### Your Selfie(s)")
            uploaded_selfies = st.file_uploader(
                f"Upload 1–{MAX_SELFIE_FILES} clear selfies",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )

        st.divider()
        st.markdown("### Matching Precision")
        preset = st.selectbox(
            "Sensitivity Preset",
            options=list(SENSITIVITY_PRESETS.keys()),
            index=1,
        )
        default_t = SENSITIVITY_PRESETS[preset]
        threshold = st.slider(
            "Max Cosine Distance",
            min_value=MIN_THRESHOLD,
            max_value=MAX_THRESHOLD,
            value=default_t,
            step=0.01,
            help="Higher values catch harder side-angles & stage lighting; lower values enforce stricter matches.",
        )
        top_n = st.slider("Max photos to display", min_value=5, max_value=100, value=30)

        search_clicked = st.button("⚡ Find My Photos", type="primary", width="stretch")

    if mode == MODE_CULRAV_25:
        st.link_button("☁️ Open Culrav '25 OneDrive Archive", ONEDRIVE_URL, type="secondary")

    if mode == MODE_DEMO and demo_available:
        with st.expander("Preview Built-in Sample Gallery", expanded=not search_clicked):
            demo_paths = _list_demo_gallery_paths()
            preview_cols = st.columns(min(4, max(1, len(demo_paths))))
            for idx, img_path in enumerate(demo_paths):
                with preview_cols[idx % len(preview_cols)]:
                    st.image(img_path, caption=os.path.basename(img_path), width="stretch")

    if mode == MODE_CULRAV_26 and not culrav26_path and not uploaded_index_file:
        st.info(
            "🚀 **Culrav '26 & Large Archive Portal:** Upload any locally trained `.pkl` or `.npz` index (up to 500 MB) "
            "in the sidebar—or build a compact `.npz` for 10,000+ photos with `scripts/build_index.py`—to search with FAISS in under 2 ms."
        )

    if not search_clicked:
        _render_bento_features()
        st.caption("Select your selfie in the left studio panel and click **Find My Photos** to run.")
        return

    # --- VALIDATION ---
    if mode == MODE_DEMO and not demo_available:
        st.error("Demo gallery assets are missing under `sample_data/`.")
        return
    if mode == MODE_LIVE and not uploaded_gallery:
        st.warning("Upload at least 1 event/group photo in the sidebar first.")
        return
    if mode == MODE_CULRAV_25 and not culrav25_path and not uploaded_index_file:
        st.error("Culrav '25 index file is missing. Upload a `.npz` or `.pkl` index in the sidebar.")
        return
    if mode == MODE_CULRAV_26 and not culrav26_path and not uploaded_index_file:
        st.warning("Upload a `.npz` or `.pkl` trained index in the sidebar (or add `databases/culrav_26_index.npz`).")
        return
    if not use_sample_selfie and not uploaded_selfies:
        st.warning("Upload at least 1 selfie (or enable the built-in stage selfie in Demo Gallery).")
        return

    if uploaded_selfies and len(uploaded_selfies) > MAX_SELFIE_FILES:
        st.warning(f"Using the first {MAX_SELFIE_FILES} selfies for balanced prototype fusion.")
        uploaded_selfies = uploaded_selfies[:MAX_SELFIE_FILES]

    # --- EXECUTION ---
    try:
        database: FaceIndex
        memory_thumbnails: dict[str, bytes] | None = None
        verify_paths = False

        if mode == MODE_DEMO and demo_index_path:
            database = get_cached_index(demo_index_path)
            verify_paths = True
        elif mode == MODE_CULRAV_25:
            with st.spinner("Loading Culrav '25 FAISS vector index..."):
                if culrav25_path:
                    database = get_cached_index(culrav25_path)
                else:
                    uploaded_index_file.seek(0)
                    database = load_index_from_bytes(uploaded_index_file.read(), uploaded_index_file.name)
        elif mode == MODE_CULRAV_26:
            with st.spinner("Loading FAISS vector index..."):
                if uploaded_index_file is not None:
                    uploaded_index_file.seek(0)
                    database = load_index_from_bytes(uploaded_index_file.read(), uploaded_index_file.name)
                else:
                    database = get_cached_index(culrav26_path)  # type: ignore[arg-type]
        else:  # MODE_LIVE
            if len(uploaded_gallery) > MAX_CLOUD_GALLERY_FILES:
                st.warning(f"Scanning the first {MAX_CLOUD_GALLERY_FILES} uploaded photos to stay within Cloud RAM.")
            with st.spinner("Loading InsightFace SCRFD-10G + ArcFace R50 (ONNX)..."):
                engine_ctx = get_cached_engine(PRIMARY_ENGINE)

            progress_bar = st.progress(0.0, text="Detecting & aligning faces...")

            def _on_progress(current: int, total: int, filename: str) -> None:
                progress_bar.progress(current / total, text=f"Scanning {current}/{total}: {filename}")

            database, memory_thumbnails, skipped = index_uploaded_gallery(
                uploaded_gallery,
                loaded_engine=engine_ctx,
                max_files=MAX_CLOUD_GALLERY_FILES,
                progress_callback=_on_progress,
            )
            progress_bar.empty()

            if skipped:
                st.warning(f"No detectable faces found in {len(skipped)} file(s): {', '.join(skipped)}")
            if len(database) == 0:
                st.error("No detectable faces were found in the uploaded gallery photos.")
                return

        active_engine_name = database.engine or PRIMARY_ENGINE
        engine_label = (
            "InsightFace SCRFD + ArcFace R50"
            if active_engine_name == PRIMARY_ENGINE
            else "Legacy DeepFace ArcFace (for Culrav '25 compatibility)"
        )

        with st.spinner(f"Extracting target selfie geometry ({engine_label})..."):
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

        with st.spinner(f"Searching {len(database):,} indexed faces via FAISS..."):
            matches = find_matches(
                selfie_embeddings=selfie_vectors,
                database=database,
                threshold=threshold,
                top_n=top_n,
                verify_paths=verify_paths,
            )

        if not matches:
            st.info(
                "No matches found below the current distance threshold. "
                "Try switching Sensitivity Preset to **High Recall** or raising Max Cosine Distance."
            )
            return

        st.success(f"Found {len(matches)} matching photo(s)!")
        _render_results(
            matches=matches,
            top_n=top_n,
            total_faces=len(database),
            engine_used=active_engine_name,
            memory_thumbnails=memory_thumbnails,
        )

    except ValueError as exc:
        st.error(f"Face processing error: {exc}")
    except FileNotFoundError as exc:
        st.error(f"Missing file error: {exc}")
    except Exception as exc:
        st.error(f"Unexpected error during face search: {exc}")


if __name__ == "__main__":
    main()

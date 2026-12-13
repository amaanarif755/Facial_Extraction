"""FaceFind — Streamlit entrypoint for AI-powered event photo face search."""

from __future__ import annotations

import io
import os
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image

from facefind.config import (
    DEFAULT_DB_PATH,
    DEFAULT_THRESHOLD,
    DEMO_GALLERY_DIR,
    DEMO_INDEX_PATH,
    DEMO_SELFIE_PATH,
    MAX_CLOUD_GALLERY_FILES,
    MAX_SELFIE_FILES,
    MAX_THRESHOLD,
    MIN_THRESHOLD,
    ONEDRIVE_URL,
    THUMBNAIL_MAX_SIZE,
)
from facefind.matcher import find_matches, load_pickle_database
from facefind.styles import CUSTOM_CSS
from facefind.vision import (
    extract_embeddings,
    extract_selfie_embeddings,
    index_uploaded_gallery,
    load_face_models,
    load_image_from_path,
)

st.set_page_config(
    page_title="FaceFind — AI Event Photo Search",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_cached_models() -> dict[str, Any]:
    """Load and cache ArcFace + MTCNN models once per Streamlit worker."""
    return load_face_models()


@st.cache_data(show_spinner=False, max_entries=2)
def get_cached_database(db_path: str) -> list[dict[str, Any]]:
    """Load a precomputed embedding index from disk with bounded cache size."""
    return load_pickle_database(db_path)


def _render_results(
    matches: list[dict[str, Any]],
    top_n: int,
    total_faces: int,
    memory_thumbnails: dict[str, bytes] | None = None,
) -> None:
    """Render matched photo grid, summary stats, and downloadable results table."""
    displayed = matches[:top_n]
    m1, m2, m3 = st.columns(3)
    m1.metric("Unique Photos Matched", len(matches))
    m2.metric("Showing Top Results", len(displayed))
    m3.metric("Faces Searched", f"{total_faces:,}")

    cols = st.columns(4)
    for idx, match in enumerate(displayed):
        path = match["path"]
        score = match["score_percent"]
        with cols[idx % 4]:
            try:
                if memory_thumbnails and path in memory_thumbnails:
                    st.image(memory_thumbnails[path], width="stretch")
                    label_dir = "Uploaded"
                else:
                    with Image.open(path) as img:
                        img.thumbnail(THUMBNAIL_MAX_SIZE)
                        st.image(img.copy(), width="stretch")
                    label_dir = os.path.basename(os.path.dirname(path)) or "Gallery"
                st.caption(f"📂 {label_dir} | Match: {score}%")
            except Exception:
                st.warning(f"Could not render preview for `{os.path.basename(path)}`.")

    st.divider()
    st.markdown("### 📋 Match Results Table")
    table_rows = []
    for rank, match in enumerate(displayed, start=1):
        path = match["path"]
        folder_name = (
            "Uploaded"
            if (memory_thumbnails and path in memory_thumbnails)
            else (os.path.basename(os.path.dirname(path)) or "Gallery")
        )
        table_rows.append(
            {
                "Rank": rank,
                "Event / Folder": folder_name,
                "File Name": os.path.basename(path),
                "Cosine Distance": round(match["distance"], 4),
                "Match Confidence": f"{match['score_percent']}%",
            }
        )

    df = pd.DataFrame(table_rows)
    st.dataframe(df, width="stretch", hide_index=True)

    csv_buf = io.StringIO()
    df.to_csv(csv_buf, index=False)
    st.download_button(
        label="⬇️ Download Match Results (CSV)",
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


def main() -> None:
    local_db_available = os.path.exists(DEFAULT_DB_PATH)
    demo_available = os.path.exists(DEMO_INDEX_PATH) and bool(_list_demo_gallery_paths())

    mode_options = ["Demo Gallery (Built-in Sample)", "Live Upload (Group Photos + Selfie)"]
    if local_db_available:
        mode_options.append("Local Master Index (Full Fest Archive)")

    with st.sidebar:
        st.markdown(
            "<h2 style='font-family: Share Tech Mono; color: #00e5ff; font-size: 2.3rem;'>◈ FaceFind</h2>",
            unsafe_allow_html=True,
        )
        st.caption("ArcFace 512-D + MTCNN + OpenCV Dynamic Resizing")
        st.divider()

        mode = st.radio("Select Mode", options=mode_options, index=0)
        st.divider()

        uploaded_gallery = None
        use_sample_selfie = False
        uploaded_selfies = None

        if mode == "Demo Gallery (Built-in Sample)":
            st.markdown("### 🧪 Demo Target Selfie")
            use_sample_selfie = st.checkbox(
                "Use built-in sample selfie",
                value=os.path.exists(DEMO_SELFIE_PATH),
                help="Tests FaceFind instantly with a synthetic sample selfie against the demo gallery.",
            )
            if use_sample_selfie and os.path.exists(DEMO_SELFIE_PATH):
                st.image(DEMO_SELFIE_PATH, caption="Built-in Sample Selfie", width=160)
            else:
                uploaded_selfies = st.file_uploader(
                    "Or upload 1–3 selfies",
                    type=["jpg", "jpeg", "png"],
                    accept_multiple_files=True,
                )

        elif mode == "Live Upload (Group Photos + Selfie)":
            st.markdown("### 🖼️ 1. Upload Group Photos")
            uploaded_gallery = st.file_uploader(
                f"Upload up to {MAX_CLOUD_GALLERY_FILES} event photos",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                help="Photos are resized to max 1024px in RAM to run smoothly within ~1 GB Cloud memory.",
            )
            st.markdown("### 📸 2. Upload Target Selfie(s)")
            uploaded_selfies = st.file_uploader(
                f"Upload 1–{MAX_SELFIE_FILES} clear selfies",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )

        else:
            st.markdown("### 📸 Upload Target Selfie(s)")
            uploaded_selfies = st.file_uploader(
                f"Upload 1–{MAX_SELFIE_FILES} clear selfies",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )

        st.markdown("### 🎯 Search Strictness")
        top_n = st.slider("Max results to display", min_value=3, max_value=100, value=24)
        threshold = st.slider(
            "Cosine Distance Threshold (Recommended: 0.55–0.65)",
            min_value=MIN_THRESHOLD,
            max_value=MAX_THRESHOLD,
            value=DEFAULT_THRESHOLD,
            step=0.01,
        )

        search_clicked = st.button("⚡ FIND MY FACE", type="primary", width="stretch")
        st.divider()
        st.caption("Built by **Amaan Arif** · [GitHub Repo](https://github.com/amaanarif755/Facial_Extraction)")

    # --- MAIN STAGE ---
    st.markdown("<div class='hero-title'>FaceFind</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='subtitle'>High-speed facial search across event photography using "
        "OpenCV dynamic downscaling, MTCNN detection, and 512-D ArcFace embeddings.</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <span class='tech-pill'>⚡ ArcFace 512-D</span>
        <span class='tech-pill'>🎯 MTCNN Detector</span>
        <span class='tech-pill'>📐 1024px Dynamic Resize (~36x Speedup)</span>
        <span class='tech-pill'>🧠 @st.cache_resource</span>
        """,
        unsafe_allow_html=True,
    )

    if local_db_available and mode == "Local Master Index (Full Fest Archive)":
        st.link_button("☁️ Open Culrav '25 OneDrive Archive", ONEDRIVE_URL, type="secondary")

    st.divider()

    if mode == "Demo Gallery (Built-in Sample)" and demo_available:
        with st.expander("👀 Preview Built-in Sample Festival Gallery", expanded=not search_clicked):
            demo_paths = _list_demo_gallery_paths()
            preview_cols = st.columns(min(4, max(1, len(demo_paths))))
            for idx, img_path in enumerate(demo_paths):
                with preview_cols[idx % len(preview_cols)]:
                    st.image(img_path, caption=os.path.basename(img_path), width="stretch")

    if not search_clicked:
        st.info("👈 Choose a mode and selfie in the sidebar, then click **FIND MY FACE**.")
        return

    # --- VALIDATION ---
    if mode == "Demo Gallery (Built-in Sample)" and not demo_available:
        st.error("Demo gallery assets are missing under `sample_data/`.")
        return

    if mode == "Live Upload (Group Photos + Selfie)" and not uploaded_gallery:
        st.warning("Please upload at least 1 group/event photo to scan.")
        return

    if not use_sample_selfie and not uploaded_selfies:
        st.warning("Please upload at least 1 selfie (or enable the built-in sample selfie in Demo Mode).")
        return

    if uploaded_selfies and len(uploaded_selfies) > MAX_SELFIE_FILES:
        st.warning(f"Using the first {MAX_SELFIE_FILES} selfies to keep memory usage low.")
        uploaded_selfies = uploaded_selfies[:MAX_SELFIE_FILES]

    # --- EXECUTION ---
    try:
        database: list[dict[str, Any]] = []
        memory_thumbnails: dict[str, bytes] | None = None
        verify_paths = True

        if mode == "Demo Gallery (Built-in Sample)":
            database = get_cached_database(DEMO_INDEX_PATH)
        elif mode == "Local Master Index (Full Fest Archive)":
            with st.spinner("Loading local master face index..."):
                database = get_cached_database(DEFAULT_DB_PATH)
        else:
            if len(uploaded_gallery) > MAX_CLOUD_GALLERY_FILES:
                st.warning(
                    f"Cloud memory limit: scanning the first {MAX_CLOUD_GALLERY_FILES} uploaded photos."
                )
            with st.spinner("Warming up ArcFace + MTCNN models (cached across runs)..."):
                get_cached_models()

            progress_bar = st.progress(0.0, text="Indexing uploaded group photos...")

            def _on_progress(current: int, total: int, filename: str) -> None:
                progress_bar.progress(current / total, text=f"Scanning {current}/{total}: {filename}")

            database, memory_thumbnails, skipped = index_uploaded_gallery(
                uploaded_gallery,
                max_files=MAX_CLOUD_GALLERY_FILES,
                progress_callback=_on_progress,
            )
            progress_bar.empty()
            verify_paths = False

            if skipped:
                st.warning(f"Skipped {len(skipped)} file(s) with no detectable faces: {', '.join(skipped)}")
            if not database:
                st.error("No detectable faces were found in the uploaded gallery photos.")
                return

        # Extract target selfie vectors
        with st.spinner("Extracting 512-D ArcFace facial embedding from target selfie..."):
            get_cached_models()
            if use_sample_selfie and os.path.exists(DEMO_SELFIE_PATH):
                sample_img = load_image_from_path(DEMO_SELFIE_PATH)
                selfie_vectors = extract_embeddings(sample_img, enforce_detection=True)[:1]
            else:
                selfie_vectors = extract_selfie_embeddings(uploaded_selfies or [])

        # Cosine similarity search
        with st.spinner(f"Comparing against {len(database):,} indexed faces..."):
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
                "Try increasing the Cosine Distance Threshold slider slightly (e.g., 0.65)."
            )
            return

        st.success(f"Found {len(matches)} matching photo(s)!")
        _render_results(
            matches=matches,
            top_n=top_n,
            total_faces=len(database),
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

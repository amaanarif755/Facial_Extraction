"""FaceFind — Streamlit entrypoint for AI-powered event photo face search."""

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
    MAX_CLOUD_GALLERY_FILES,
    MAX_SELFIE_FILES,
    MAX_THRESHOLD,
    MIN_THRESHOLD,
    ONEDRIVE_URL,
    THUMBNAIL_MAX_SIZE,
)
from facefind.matcher import (
    FaceIndex,
    find_matches,
    load_face_index,
    load_index_from_bytes,
    split_folder_and_name,
)
from facefind.styles import CUSTOM_CSS
from facefind.vision import (
    extract_embeddings,
    extract_selfie_embeddings,
    index_uploaded_gallery,
    load_face_models,
    load_image_from_path,
)

MODE_DEMO = "Demo Gallery (Built-in Sample)"
MODE_LIVE = "Live Upload (Photos + Selfie)"
MODE_UPLOAD_INDEX = "Upload Training Index (.pkl / .npz)"
MODE_CULRAV_25 = "Culrav '25 (Pre-Trained Archive)"
MODE_CULRAV_26 = "Culrav '26 (Pre-Trained Archive)"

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


@st.cache_data(show_spinner=False, max_entries=3)
def get_cached_index(db_path: str) -> FaceIndex:
    """Load a precomputed .npz or .pkl embedding index with bounded cache size."""
    return load_face_index(db_path)


def _render_results(
    matches: list[dict[str, Any]],
    top_n: int,
    total_faces: int,
    memory_thumbnails: dict[str, bytes] | None = None,
) -> None:
    """Render matched photo previews (when available) plus folder/filename results table."""
    displayed = matches[:top_n]
    m1, m2, m3 = st.columns(3)
    m1.metric("Unique Photos Matched", len(matches))
    m2.metric("Showing Top Results", len(displayed))
    m3.metric("Faces Searched", f"{total_faces:,}")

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
                    st.caption(f"📂 {caption_folder} / {file_name} | Match: {score}%")
                except Exception:
                    st.warning(f"Could not render preview for `{file_name}`.")
    else:
        st.info(
            "📍 **Index-Only Match Mode (Cloud):** Raw festival images are not stored on the Cloud server, "
            "so exact **Event / Folder** and **File Name** locations are listed below—copy any file name to grab the HD original."
        )

    st.divider()
    st.markdown("### 📋 Where to Find Your Photos (Folder & File Name)")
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
    demo_available = os.path.exists(DEMO_INDEX_PATH) and bool(_list_demo_gallery_paths())
    culrav25_path = _resolve_culrav25_path()
    culrav26_path = _resolve_culrav26_path()

    mode_options = [
        MODE_DEMO,
        MODE_LIVE,
        MODE_UPLOAD_INDEX,
        MODE_CULRAV_25,
        MODE_CULRAV_26,
    ]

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
        uploaded_index_file = None
        use_sample_selfie = False
        uploaded_selfies = None

        if mode == MODE_DEMO:
            st.markdown("### 🧪 Demo Target Selfie")
            use_sample_selfie = st.checkbox(
                "Use built-in sample selfie",
                value=os.path.exists(DEMO_SELFIE_PATH),
                help="Tests FaceFind instantly with the built-in sample selfie against the demo gallery.",
            )
            if use_sample_selfie and os.path.exists(DEMO_SELFIE_PATH):
                st.image(DEMO_SELFIE_PATH, caption="Built-in Sample Selfie", width=160)
            else:
                uploaded_selfies = st.file_uploader(
                    "Or upload 1–3 selfies",
                    type=["jpg", "jpeg", "png"],
                    accept_multiple_files=True,
                )

        elif mode == MODE_LIVE:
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

        elif mode == MODE_UPLOAD_INDEX:
            st.markdown("### 📦 1. Upload Trained Index")
            uploaded_index_file = st.file_uploader(
                "Upload pre-trained .npz or .pkl face vectors",
                type=["npz", "pkl"],
                accept_multiple_files=False,
                help="Generated locally via index_photos.ipynb or compressed with scripts/export_index.py.",
            )
            st.markdown("### 📸 2. Upload Target Selfie(s)")
            uploaded_selfies = st.file_uploader(
                f"Upload 1–{MAX_SELFIE_FILES} clear selfies",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )

        elif mode == MODE_CULRAV_25:
            st.markdown("### 🎉 Culrav '25 Archive")
            if culrav25_path:
                st.success("Pre-trained Culrav '25 face index loaded (10,305 faces).")
            else:
                st.warning("Built-in Culrav '25 index not found. Upload `.npz`/`.pkl` below:")
                uploaded_index_file = st.file_uploader(
                    "Upload Culrav '25 index (.npz / .pkl)",
                    type=["npz", "pkl"],
                    accept_multiple_files=False,
                )
            st.markdown("### 📸 Upload Your Selfie(s)")
            uploaded_selfies = st.file_uploader(
                f"Upload 1–{MAX_SELFIE_FILES} clear selfies",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )

        else:  # MODE_CULRAV_26
            st.markdown("### 🚀 Culrav '26 Archive")
            if culrav26_path:
                st.success("Pre-trained Culrav '26 face index ready!")
            else:
                st.info(
                    "Culrav '26 photos will be indexed locally after the fest. "
                    "You can also upload a `.npz`/`.pkl` index directly below to test."
                )
                uploaded_index_file = st.file_uploader(
                    "Optional: Upload Culrav '26 index (.npz / .pkl)",
                    type=["npz", "pkl"],
                    accept_multiple_files=False,
                )
            st.markdown("### 📸 Upload Your Selfie(s)")
            uploaded_selfies = st.file_uploader(
                f"Upload 1–{MAX_SELFIE_FILES} clear selfies",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )

        st.markdown("### 🎯 Search Strictness")
        top_n = st.slider("Max results to display", min_value=3, max_value=100, value=30)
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

    if mode == MODE_CULRAV_25:
        st.link_button("☁️ Open Culrav '25 OneDrive Archive", ONEDRIVE_URL, type="secondary")

    st.divider()

    if mode == MODE_DEMO and demo_available:
        with st.expander("👀 Preview Built-in Sample Festival Gallery", expanded=not search_clicked):
            demo_paths = _list_demo_gallery_paths()
            preview_cols = st.columns(min(4, max(1, len(demo_paths))))
            for idx, img_path in enumerate(demo_paths):
                with preview_cols[idx % len(preview_cols)]:
                    st.image(img_path, caption=os.path.basename(img_path), width="stretch")

    if mode == MODE_CULRAV_26 and not culrav26_path and not uploaded_index_file:
        st.info(
            "🚀 **Culrav '26 Section Ready:** Once Culrav '26 photography is captured and indexed locally "
            "via `index_photos.ipynb` + `scripts/export_index.py` into `databases/culrav_26_index.npz` "
            "(or uploaded in the sidebar), students can drop a single selfie to get exact folder & file names."
        )

    if not search_clicked:
        st.info("👈 Choose a mode and upload a selfie in the sidebar, then click **FIND MY FACE**.")
        return

    # --- VALIDATION ---
    if mode == MODE_DEMO and not demo_available:
        st.error("Demo gallery assets are missing under `sample_data/`.")
        return

    if mode == MODE_LIVE and not uploaded_gallery:
        st.warning("Please upload at least 1 group/event photo to scan.")
        return

    if mode == MODE_UPLOAD_INDEX and not uploaded_index_file:
        st.warning("Please upload a trained `.npz` or `.pkl` index file first.")
        return

    if mode == MODE_CULRAV_25 and not culrav25_path and not uploaded_index_file:
        st.error("Culrav '25 index file is missing. Please upload a `.npz` or `.pkl` index in the sidebar.")
        return

    if mode == MODE_CULRAV_26 and not culrav26_path and not uploaded_index_file:
        st.warning(
            "Culrav '26 pre-trained vectors are not published yet. "
            "Upload a `.npz`/`.pkl` index in the sidebar or add `databases/culrav_26_index.npz`."
        )
        return

    if not use_sample_selfie and not uploaded_selfies:
        st.warning("Please upload at least 1 selfie (or enable the built-in sample selfie in Demo Mode).")
        return

    if uploaded_selfies and len(uploaded_selfies) > MAX_SELFIE_FILES:
        st.warning(f"Using the first {MAX_SELFIE_FILES} selfies to keep memory usage low.")
        uploaded_selfies = uploaded_selfies[:MAX_SELFIE_FILES]

    # --- EXECUTION ---
    try:
        database: FaceIndex | list[dict[str, Any]]
        memory_thumbnails: dict[str, bytes] | None = None
        verify_paths = False

        if mode == MODE_DEMO:
            database = get_cached_index(DEMO_INDEX_PATH)
            verify_paths = True
        elif mode == MODE_CULRAV_25:
            with st.spinner("Loading Culrav '25 pre-trained facial vector archive..."):
                if culrav25_path:
                    database = get_cached_index(culrav25_path)
                else:
                    uploaded_index_file.seek(0)
                    database = load_index_from_bytes(uploaded_index_file.read(), uploaded_index_file.name)
        elif mode == MODE_CULRAV_26:
            with st.spinner("Loading Culrav '26 pre-trained facial vector archive..."):
                if culrav26_path and not uploaded_index_file:
                    database = get_cached_index(culrav26_path)
                else:
                    uploaded_index_file.seek(0)
                    database = load_index_from_bytes(uploaded_index_file.read(), uploaded_index_file.name)
        elif mode == MODE_UPLOAD_INDEX:
            with st.spinner(f"Loading trained index `{uploaded_index_file.name}`..."):
                uploaded_index_file.seek(0)
                database = load_index_from_bytes(uploaded_index_file.read(), uploaded_index_file.name)
        else:  # MODE_LIVE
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

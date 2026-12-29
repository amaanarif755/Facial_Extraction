"""FaceFind — Clean AI Event Photo Search with Color-Shifting Neural Backdrop."""

from __future__ import annotations

import base64
import gc
import html
import importlib
import io
import os
import time
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import facefind.hero as _hero_mod
import facefind.styles as _styles_mod

if not hasattr(_hero_mod, "render_lightbox_bridge"):
    importlib.reload(_styles_mod)
    importlib.reload(_hero_mod)

from facefind.analytics import (
    build_drive_click_tracker_html,
    detect_device_and_bot,
    new_session_id,
    sanitize_utm_source,
    track_event,
)
from facefind.config import (
    CULRAV_25_NPZ_PATH,
    CULRAV_25_THUMBS_PATH,
    CULRAV_26_NPZ_PATH,
    CULRAV_26_PKL_PATH,
    CULRAV_26_THUMBS_PATH,
    DATABASES_DIR,
    DEFAULT_DB_PATH,
    MAX_SELFIE_FILES,
    MAX_THRESHOLD,
    MIN_THRESHOLD,
    PRIMARY_ENGINE,
    THUMBNAIL_MAX_SIZE,
    get_drive_url_for_mode,
)
from facefind.hero import (
    build_live_pipeline_html,
    render_apple_hero,
    render_culrav_collage,
    render_lightbox_bridge,
    render_mid_neural_card,
    render_neural_deep_dive,
    render_old_vs_new_section,
)
from facefind.matcher import (
    FaceIndex,
    calibrate_threshold_for_engine,
    find_matches,
    load_face_index,
    split_folder_and_name,
)
from facefind.product_views import (
    build_live_proof_pill_html,
    render_admin_moderation_page,
    render_landing_proof_strip,
    render_post_results_feedback,
    render_product_impact_page,
)
from facefind.styles import APPLE_CSS
from facefind.vision import (
    assess_selfie_quality,
    build_matches_zip,
    crop_face_preview,
    draw_face_box_overlay,
    extract_selfie_embeddings,
    load_face_models,
    load_thumbnails_from_sqlite,
)

MODE_CULRAV_25 = "Culrav '25"
MODE_CULRAV_26 = "Culrav '26"

DEFAULT_MAX_RESULTS = 40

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
    """Keep only the active AI engine in memory."""
    return load_face_models(engine_name=engine_name)


@st.cache_resource(show_spinner=False, max_entries=1)
def get_cached_index(db_path: str) -> FaceIndex:
    """Load and cache one FAISS-ready photo index in memory without pickle copies."""
    index = load_face_index(db_path)
    index.get_faiss_index()
    return index


def _render_selfie_guide() -> None:
    """Display a clean, beginner-friendly visual guide for getting the best matches."""
    with st.expander("Tips for the Best Matches", expanded=False):
        g1, g2, g3 = st.columns(3)
        with g1:
            st.markdown(
                """
                <div class="bento-card">
                  <div class="bento-kicker">Tip 01 · Clear Photo</div>
                  <div class="bento-title">Use a Crisp Selfie</div>
                  <div class="bento-copy">Avoid tiny compressed profile icons. A sharp phone photo or live camera snap works best.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with g2:
            st.markdown(
                """
                <div class="bento-card">
                  <div class="bento-kicker">Tip 02 · Stage &amp; Drama</div>
                  <div class="bento-title">Front + Left + Right Angles</div>
                  <div class="bento-copy">Add a Left or Right angle beside your Front selfie—each angle runs as an extra FAISS vector probe for candid shots.</div>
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
                  <div class="bento-copy">If dark concert shots are missed, open <b>Tune Match Sensitivity</b> below and switch Match Mode to <b>Wide Search</b>.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_what_changed_overview() -> None:
    left_col, right_col = st.columns([1.15, 1])
    with left_col:
        st.markdown(
            """
            <div class="bento-card">
              <div class="bento-kicker">What Changed Since Last Year</div>
              <div class="bento-title">From Local Script to Live Neural Engine</div>
              <div class="bento-copy">
                • <b>Better Stage Eyes:</b> Upgraded from MTCNN to <b>SCRFD-10G + CLAHE</b> (+20.6% faces recovered in dark &amp; wide stage shots).<br/>
                • <b>Half the Memory:</b> Switched from TensorFlow (~750 MB) to <b>ONNX ArcFace R50 + Flip TTA</b> (~299 MB RAM).<br/>
                • <b>Instant Vector Search:</b> Replaced Python loops + 45.5 MB `.pkl` with <b>9.4 MB `.npz` + FAISS</b> (~1 ms query).<br/>
                • <b>Phone-First:</b> Camera selfie, live quality check, face boxes &amp; 1-click `.zip` export.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right_col:
        render_mid_neural_card()


def _pil_to_jpeg_data_uri(pil_img: Image.Image) -> str:
    """Encode a PIL RGB image to a compact base64 JPEG data URI for the gallery grid."""
    buf = io.BytesIO()
    rgb = pil_img.convert("RGB") if pil_img.mode != "RGB" else pil_img
    rgb.save(buf, format="JPEG", quality=86, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _build_selfie_preview_strip_html(slots: list[tuple[str, Any]]) -> str:
    """Render a compact 3-slot visual confirmation strip for uploaded Front/Left/Right selfies."""
    cards: list[str] = []
    for label, uploaded in slots:
        safe_lbl = html.escape(label)
        if uploaded is None:
            cards.append(
                f'<div class="ff-selfie-chip empty">'
                f'<span class="ff-selfie-placeholder">+</span>'
                f'<div class="ff-selfie-meta">'
                f'<span class="ff-selfie-slot">{safe_lbl}</span>'
                f'<span class="ff-selfie-state">Optional</span>'
                f"</div></div>"
            )
            continue

        thumb_html = '<span class="ff-selfie-placeholder">&#10003;</span>'
        try:
            uploaded.seek(0)
            raw = uploaded.read()
            uploaded.seek(0)
            if raw:
                with Image.open(io.BytesIO(raw)) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    im.thumbnail((96, 96))
                    uri = _pil_to_jpeg_data_uri(im)
                    thumb_html = f'<img class="ff-selfie-thumb" src="{uri}" alt="{safe_lbl}" />'
        except Exception:
            pass

        cards.append(
            f'<div class="ff-selfie-chip">'
            f"{thumb_html}"
            f'<div class="ff-selfie-meta">'
            f'<span class="ff-selfie-slot">{safe_lbl}</span>'
            f'<span class="ff-selfie-state">Ready &#10003;</span>'
            f"</div></div>"
        )
    return f'<div class="ff-selfie-strip">{"".join(cards)}</div>'


def _render_photo_grid(
    items: list[dict[str, Any]],
    show_boxes: bool,
    memory_thumbnails: dict[str, bytes] | None,
    source_shapes: dict[str, tuple[int, int]] | None,
    zoom_face: bool = False,
) -> None:
    cards_html: list[str] = []
    failed_names: list[str] = []
    for match in items:
        path = match["path"]
        score = match["score_percent"]
        bbox = match.get("bbox")
        is_mem = bool(memory_thumbnails and path in memory_thumbnails)
        folder_name, file_name = split_folder_and_name(
            path,
            default_folder="Uploaded" if is_mem else "Gallery",
        )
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

            if zoom_face and bbox is not None:
                pil_img = crop_face_preview(pil_img, bbox, source_shape=src_shape)
            elif show_boxes and bbox is not None:
                pil_img = draw_face_box_overlay(
                    pil_img,
                    bbox,
                    score_percent=score,
                    source_shape=src_shape,
                )

            data_uri = _pil_to_jpeg_data_uri(pil_img)
            cap_text = html.escape(f"{caption_folder} / {file_name}")
            score_text = html.escape(f"{score}%")
            cards_html.append(
                f'<button type="button" class="ff-gallery-card" '
                f'data-ff-caption="{cap_text}" data-ff-score="{score_text} match">'
                f'<div class="ff-gallery-media">'
                f'<img src="{data_uri}" alt="{cap_text}" loading="lazy" />'
                f'<span class="ff-gallery-zoom-pill" aria-hidden="true">&#x2922;</span>'
                f'</div>'
                f'<div class="ff-gallery-meta">'
                f'<span class="ff-gallery-title">{cap_text}</span>'
                f'<span class="ff-gallery-score">{score_text}</span>'
                f'</div>'
                f'</button>'
            )
        except Exception:
            failed_names.append(file_name)

    if cards_html:
        st.markdown(f'<div class="ff-gallery-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)
    for bad in failed_names:
        st.warning(f"Could not preview `{bad}`.")


def _render_results(payload: dict[str, Any], top_n: int, show_boxes: bool) -> None:
    all_matches: list[dict[str, Any]] = payload["matches"]
    threshold_used: float = payload["threshold"]
    memory_thumbnails: dict[str, bytes] | None = payload.get("memory_thumbnails")
    source_shapes: dict[str, tuple[int, int]] | None = payload.get("source_shapes")
    pipeline_stats: dict[str, Any] = payload.get("pipeline_stats") or {}

    folder_map: list[str] = []
    for m in all_matches:
        is_mem = bool(memory_thumbnails and m["path"] in memory_thumbnails)
        folder, _ = split_folder_and_name(m["path"], default_folder="Uploaded" if is_mem else "Gallery")
        if folder not in folder_map:
            folder_map.append(folder)

    search_id = str(payload.get("search_id", "default"))
    selected_folders = (
        st.multiselect(
            "Filter by Event Folder",
            options=folder_map,
            default=folder_map,
            key=f"event_folder_filter_{search_id}",
        )
        if len(folder_map) > 1
        else folder_map
    )
    with st.container(key="ff_toggle_row"):
        ctrl2, ctrl3 = st.columns(2)
        with ctrl2:
            show_boxes_inline = st.toggle(
                "Show Face Boxes",
                value=show_boxes,
                key="show_boxes_inline",
            )
        with ctrl3:
            zoom_face_inline = st.toggle(
                "Zoom to Face",
                value=False,
                key="zoom_face_inline",
                help="Crop tightly to the detected face so you can verify crowd shots cleanly on mobile.",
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

    renderable = [
        m
        for m in filtered
        if (memory_thumbnails and m["path"] in memory_thumbnails) or os.path.exists(m["path"])
    ]

    high_conf_cutoff = max(0.42, threshold_used - 0.10)
    high_conf = [m for m in filtered if m["distance"] <= high_conf_cutoff]
    possible = [m for m in filtered if m["distance"] > high_conf_cutoff]

    top_score = f"{filtered[0]['score_percent']}%"
    events_summary = html.escape(", ".join(selected_folders[:3]) + ("…" if len(selected_folders) > 3 else ""))
    search_ms_val = pipeline_stats.get("search_ms")
    speed_txt = f"{search_ms_val:.1f} ms" if isinstance(search_ms_val, (int, float)) else "Instant"
    st.markdown(
        f"""
        <div class="ff-res-metrics">
          <div class="ff-res-stat"><div class="ff-res-label">Photos Found</div><div class="ff-res-val">{len(filtered)} ({len(high_conf)} top)</div></div>
          <div class="ff-res-stat"><div class="ff-res-label">Best Match</div><div class="ff-res-val">{top_score}</div></div>
          <div class="ff-res-stat"><div class="ff-res-label">Events</div><div class="ff-res-val">{events_summary}</div></div>
          <div class="ff-res-stat"><div class="ff-res-label">Search Time</div><div class="ff-res-val">{speed_txt}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    submitted_ids = st.session_state.get("submitted_feedback_ids") or {}
    review_done = search_id in submitted_ids
    locked_extra_count = 0

    if renderable:
        renderable_high = [m for m in high_conf if m in renderable]
        renderable_possible = [m for m in possible if m in renderable]

        extra_high: list[dict[str, Any]] = []
        if renderable_high:
            st.markdown("#### Best Matches")
            top_preview = renderable_high[:10]
            extra_high = renderable_high[10:]
            _render_photo_grid(
                top_preview,
                show_boxes_inline,
                memory_thumbnails,
                source_shapes,
                zoom_face=zoom_face_inline,
            )

        hidden_sections_unlocked = review_done or (len(renderable_high) == 0)
        if not hidden_sections_unlocked and (extra_high or renderable_possible):
            locked_extra_count = len(extra_high) + len(renderable_possible)
            parts: list[str] = []
            if extra_high:
                parts.append(f"{len(extra_high)} more Best Matches")
            if renderable_possible:
                parts.append(f"{len(renderable_possible)} Low-Light &amp; Side Angles")
            summary_txt = " · ".join(parts)
            st.markdown(
                f'<div class="ff-unlock-gate">'
                f'<div>'
                f'<div class="ff-unlock-title">See {locked_extra_count} More Photo(s) ({summary_txt})</div>'
                f'<div class="ff-unlock-sub">Give a quick star rating &amp; review below first to unlock all remaining photos.</div>'
                f'</div>'
                f'<span class="ff-unlock-pill">RATE BELOW TO UNLOCK</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        elif extra_high or renderable_possible:
            with st.container():
                st.markdown('<div class="ff-more-matches-marker"></div>', unsafe_allow_html=True)
                if extra_high:
                    with st.expander(
                        f"See More ({len(extra_high)} more Best Matches · {len(renderable_high)} total)",
                        expanded=bool(review_done and extra_high),
                    ):
                        _render_photo_grid(
                            extra_high,
                            show_boxes_inline,
                            memory_thumbnails,
                            source_shapes,
                            zoom_face=zoom_face_inline,
                        )

                if renderable_possible:
                    with st.expander(
                        f"More Possible Matches ({len(renderable_possible)} Low-Light & Side Angles)",
                        expanded=(len(renderable_high) == 0),
                    ):
                        _render_photo_grid(
                            renderable_possible,
                            show_boxes_inline,
                            memory_thumbnails,
                            source_shapes,
                            zoom_face=zoom_face_inline,
                        )
        render_lightbox_bridge()
    else:
        st.info(
            "**Where to grab your HD photos:** Copy any file name below to jump straight to the full-resolution photo in the drive."
        )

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

    rows = _to_rows(high_conf, "Best Match") + _to_rows(possible, "Possible Match")
    df = pd.DataFrame(rows)

    if not renderable:
        st.markdown("### Exact Folder & File Names")
        st.dataframe(df, width="stretch", hide_index=True, height=240)

    active_mode_str = str(payload.get("mode") or "")
    drive_url = get_drive_url_for_mode(active_mode_str)
    with st.container(key="ff_dl_row"):
        dl_cols = st.columns(3 if drive_url else 2)
        with dl_cols[0]:
            csv_buf = io.StringIO()
            df.to_csv(csv_buf, index=False)
            if st.download_button(
                label="Photo List (.csv)",
                data=csv_buf.getvalue(),
                file_name="facefind_matches.csv",
                mime="text/csv",
                width="stretch",
            ):
                track_event(
                    session_id=str(st.session_state.get("ff_session_id", "")),
                    search_id=search_id,
                    event_name="value_action",
                    mode=active_mode_str,
                    is_sample_demo=bool(payload.get("is_sample_demo", False)),
                    action_target="csv",
                    utm_source=st.session_state.get("ff_utm_source"),
                    device_type=str(st.session_state.get("ff_device_type", "unknown")),
                )
        with dl_cols[1]:
            if renderable:
                zip_key = tuple(m["path"] for m in renderable)
                if payload.get("_zip_cache_key") != zip_key:
                    payload["_zip_cache_bytes"] = build_matches_zip(
                        renderable,
                        memory_thumbnails=memory_thumbnails,
                    )
                    payload["_zip_cache_key"] = zip_key
                zip_bytes = payload.get("_zip_cache_bytes")
                if zip_bytes:
                    if st.download_button(
                        label="Preview Photos (.zip)",
                        data=zip_bytes,
                        file_name="facefind_matched_photos.zip",
                        mime="application/zip",
                        width="stretch",
                    ):
                        track_event(
                            session_id=str(st.session_state.get("ff_session_id", "")),
                            search_id=search_id,
                            event_name="value_action",
                            mode=active_mode_str,
                            is_sample_demo=bool(payload.get("is_sample_demo", False)),
                            action_target="zip",
                            utm_source=st.session_state.get("ff_utm_source"),
                            device_type=str(st.session_state.get("ff_device_type", "unknown")),
                        )
        if drive_url:
            with dl_cols[2]:
                st.link_button(
                    "Open Drive Originals",
                    drive_url,
                    type="secondary",
                    width="stretch",
                )

    render_post_results_feedback(
        session_id=str(st.session_state.get("ff_session_id", "")),
        search_id=search_id,
        mode=active_mode_str,
        utm_source=st.session_state.get("ff_utm_source"),
        device_type=str(st.session_state.get("ff_device_type", "unknown")),
        folder_options=folder_map,
        zero_match=False,
        locked_extra_count=locked_extra_count,
    )

    if renderable:
        st.markdown("### Exact Folder & File Names")
        st.dataframe(df, width="stretch", hide_index=True, height=240)

    db_path_ref = payload.get("db_path")
    live_db_ref = payload.get("live_db")
    prior_vecs = payload.get("selfie_vectors")
    if prior_vecs and (db_path_ref or live_db_ref is not None):
        with st.expander("Missed a stage shot? Boost search from a confirmed match", expanded=False):
            st.caption(
                "Pick any photo below that is definitely you—FaceFind will re-scan the archive using "
                "that photo's exact stage lighting, outfit, and angle vector (never done automatically)."
            )
            b1, b2 = st.columns([2.2, 1], vertical_alignment="bottom")
            with b1:
                chosen_pos = st.selectbox(
                    "Confirmed match",
                    options=list(range(len(filtered))),
                    format_func=lambda i: (
                        f"#{i + 1} · {split_folder_and_name(filtered[i]['path'])[0]} / "
                        f"{split_folder_and_name(filtered[i]['path'])[1]} ({filtered[i]['score_percent']}%)"
                    ),
                    key=f"boost_match_selector_{search_id}",
                )
            with b2:
                boost_clicked = st.button("Find More Like This", key="boost_from_match_btn", width="stretch")

            if boost_clicked:
                db_obj = live_db_ref if live_db_ref is not None else get_cached_index(db_path_ref)
                vec_idx = filtered[chosen_pos].get("vector_idx")
                if vec_idx is not None and 0 <= int(vec_idx) < len(db_obj):
                    confirmed_vec = db_obj.embeddings[int(vec_idx)]
                    boosted_vecs = list(prior_vecs) + [confirmed_vec]
                    t0_boost = time.perf_counter()
                    boost_matches = find_matches(
                        selfie_embeddings=boosted_vecs,
                        database=db_obj,
                        threshold=threshold_used,
                        top_n=top_n,
                        verify_paths=bool(payload.get("verify_paths", False)),
                        use_cohort_zscore=(len(db_obj) >= 150),
                        min_zscore=2.5,
                    )
                    boost_ms = (time.perf_counter() - t0_boost) * 1000.0
                    new_mem = memory_thumbnails
                    tdb = payload.get("thumbs_db_path")
                    if live_db_ref is None and boost_matches and tdb and os.path.exists(tdb):
                        new_mem = load_thumbnails_from_sqlite(tdb, [m["path"] for m in boost_matches]) or None
                    updated_stats = dict(pipeline_stats)
                    updated_stats["search_ms"] = boost_ms
                    extra_delta = max(0, len(boost_matches) - len(all_matches))
                    track_event(
                        session_id=str(st.session_state.get("ff_session_id", "")),
                        search_id=search_id,
                        event_name="match_boosted",
                        mode=active_mode_str,
                        is_sample_demo=bool(payload.get("is_sample_demo", False)),
                        matches_count=extra_delta,
                        search_ms=boost_ms,
                        boost_used=True,
                        utm_source=st.session_state.get("ff_utm_source"),
                        device_type=str(st.session_state.get("ff_device_type", "unknown")),
                    )
                    for old_k in [k for k in st.session_state if str(k).startswith(("event_folder_filter_", "boost_match_selector_"))]:
                        st.session_state.pop(old_k, None)
                    st.session_state["last_results"] = {
                        **payload,
                        "search_id": str(time.time_ns()),
                        "matches": boost_matches,
                        "selfie_vectors": boosted_vecs,
                        "memory_thumbnails": new_mem,
                        "pipeline_stats": updated_stats,
                    }
                    st.rerun()

    if pipeline_stats:
        st.markdown('<div class="ff-pipe-section-label">Under the Hood · Search Execution Summary</div>', unsafe_allow_html=True)
        st.markdown(build_live_pipeline_html(active_stage=5, stats=pipeline_stats), unsafe_allow_html=True)


def _resolve_culrav25_path() -> str | None:
    if os.path.exists(CULRAV_25_NPZ_PATH):
        return CULRAV_25_NPZ_PATH
    if os.path.exists(DEFAULT_DB_PATH):
        return DEFAULT_DB_PATH
    return None


def _resolve_culrav26_path() -> str | None:
    candidates = [
        CULRAV_26_NPZ_PATH,
        os.path.join(DATABASES_DIR, CULRAV_26_PKL_PATH),
        CULRAV_26_PKL_PATH,
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _init_session_telemetry() -> tuple[str, str | None, str]:
    """Initialize once-per-session anonymous UUID, UTM source, and mobile/desktop bucket."""
    if "ff_session_id" not in st.session_state:
        st.session_state["ff_session_id"] = new_session_id()
    session_id = str(st.session_state["ff_session_id"])

    if "ff_utm_source" not in st.session_state:
        raw_utm = st.query_params.get("src") or st.query_params.get("utm_source")
        st.session_state["ff_utm_source"] = sanitize_utm_source(raw_utm)
    utm_source = st.session_state.get("ff_utm_source")

    headers = getattr(getattr(st, "context", None), "headers", None)
    device_type, is_bot = detect_device_and_bot(headers)
    st.session_state["ff_device_type"] = device_type

    if not st.session_state.get("ff_session_logged") and not is_bot:
        st.session_state["ff_session_logged"] = True
        track_event(
            session_id=session_id,
            event_name="session_started",
            utm_source=utm_source,
            device_type=device_type,
        )

    return session_id, utm_source, device_type


def main() -> None:
    session_id, utm_source, device_type = _init_session_telemetry()

    culrav25_path = _resolve_culrav25_path()
    culrav26_path = _resolve_culrav26_path()

    admin_param = str(st.query_params.get("admin", "")).lower() in ("1", "true", "yes")
    active_view = st.session_state.get("active_view", "search")

    # Compact Top Bar: Product Impact (left), centered metrics box, What Changed (top-right)
    if admin_param:
        with st.container(key="ff_utility_bar"):
            u1, _ = st.columns([1, 0.01])
            with u1:
                if st.button("← Back to Search", key="admin_back_search"):
                    st.query_params.pop("admin", None)
                    st.session_state["active_view"] = "search"
                    st.rerun()
        render_admin_moderation_page()
        return

    with st.container(key="ff_utility_bar"):
        u1, _sp, u2 = st.columns([1.4, 4.8, 1.3], vertical_alignment="center")
        with u1:
            impact_lbl = "← Back to Search" if active_view == "impact" else "Product Impact"
            if st.button(impact_lbl, key="top_right_product_impact"):
                st.session_state["active_view"] = "search" if active_view == "impact" else "impact"
                st.rerun()
        with _sp:
            if active_view == "search":
                top_proof_html = build_live_proof_pill_html(mobile_only=False)
                if top_proof_html:
                    st.markdown(top_proof_html, unsafe_allow_html=True)
        with u2:
            changes_lbl = "← Back to Search" if active_view == "changelog" else "What Changed (v2)"
            if st.button(changes_lbl, key="top_right_what_changed"):
                st.session_state["active_view"] = "search" if active_view == "changelog" else "changelog"
                st.rerun()

    if active_view == "impact":
        render_product_impact_page()
        return

    if active_view == "changelog":
        _render_what_changed_overview()
        st.divider()
        render_old_vs_new_section()
        st.divider()
        render_neural_deep_dive()
        return

    render_apple_hero()
    render_landing_proof_strip()

    modes = [MODE_CULRAV_25, MODE_CULRAV_26]
    if st.session_state.get("active_mode") not in modes:
        st.session_state["active_mode"] = MODE_CULRAV_25

    with st.container(key="ff_mode_bar"):
        nav_cols = st.columns(2)
        for idx, label in enumerate(modes):
            with nav_cols[idx]:
                is_active = st.session_state["active_mode"] == label
                if st.button(
                    label,
                    key=f"mode_pill_{idx}",
                    disabled=is_active,
                    width="stretch",
                ):
                    st.session_state["active_mode"] = label
                    st.rerun()

    mode = st.session_state["active_mode"]

    uploaded_selfies: list[Any] = []
    camera_photos: list[io.BytesIO] = []
    preset = "Balanced (Recommended)"
    default_show_boxes = True
    threshold = SENSITIVITY_PRESETS[preset]
    search_clicked = False

    with st.container(border=True):
        if mode == MODE_CULRAV_25:
            if culrav25_path:
                st.markdown(
                    """
                    <div class="ff-archive-banner">
                      <span class="ff-archive-dot"></span>
                      <span class="ff-archive-text">
                        <b>Culrav &#39;25 Ready</b> · Desi Sync, Hasyamanch, Natyamanch, Nukkad &amp; Pratibimb
                      </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.warning("Culrav '25 archive is currently unavailable on this server.")
        elif mode == MODE_CULRAV_26:
            c26_drive = get_drive_url_for_mode(MODE_CULRAV_26)
            col_a, col_b = st.columns([2, 1]) if (culrav26_path and c26_drive) else (st.container(), None)
            with col_a:
                if culrav26_path:
                    st.markdown(
                        """
                        <div class="ff-archive-banner">
                          <span class="ff-archive-dot"></span>
                          <span class="ff-archive-text">
                            <b>Culrav &#39;26 Live</b> · Full fest DSLR frames indexed &amp; ready
                          </span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        """
                        <div class="bento-card" style="border-color: rgba(251, 191, 36, 0.45); background: linear-gradient(135deg, rgba(251, 191, 36, 0.08), rgba(123, 97, 255, 0.08));">
                          <div class="bento-kicker" style="color:#fbbf24;">Upcoming Edition · Indexing Next</div>
                          <div class="bento-title">Culrav '26 — Drops Right After Fest Photography Wraps</div>
                          <div class="bento-copy">
                            Full-resolution DSLR frames from Culrav '26 will be indexed with <b>SCRFD-10G + ArcFace R50</b> here so you can locate every frame of yourself in milliseconds.<br/>
                            Want to test right now? Switch to <b>Culrav '25</b> above.
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            if col_b is not None and c26_drive:
                with col_b:
                    st.link_button(
                        "Open Culrav '26 Drive",
                        c26_drive,
                        type="secondary",
                        width="stretch",
                    )

        archive_ready = (mode == MODE_CULRAV_25 and culrav25_path is not None) or (
            mode == MODE_CULRAV_26 and culrav26_path is not None
        )
        if archive_ready:
            st.markdown('<div class="ff-selfie-heading">Add Your Selfie</div>', unsafe_allow_html=True)
            _render_selfie_guide()

            tab_upload, tab_camera = st.tabs(["Upload Photo", "Camera Selfie"])

            with tab_upload:
                st.caption("Front photo required · Left & Right angles optional.")
                with st.container(key="ff_angle_row"):
                    u_front, u_left, u_right = st.columns(3)
                    with u_front:
                        f_front = st.file_uploader(
                            "1. Front *",
                            type=["jpg", "jpeg", "png"],
                            key="selfie_front",
                        )
                    with u_left:
                        f_left = st.file_uploader(
                            "2. Left",
                            type=["jpg", "jpeg", "png"],
                            key="selfie_left",
                        )
                    with u_right:
                        f_right = st.file_uploader(
                            "3. Right",
                            type=["jpg", "jpeg", "png"],
                            key="selfie_right",
                        )
                uploaded_selfies = [f for f in (f_front, f_left, f_right) if f is not None]
                if uploaded_selfies:
                    st.markdown(
                        _build_selfie_preview_strip_html(
                            [("1. Front", f_front), ("2. Left", f_left), ("3. Right", f_right)]
                        ),
                        unsafe_allow_html=True,
                    )

            with tab_camera:
                st.caption(
                    "Snap up to 3 angles (Front, Left, Right) for candid stage shots. "
                    "In WhatsApp/Instagram? Tap ⋮ → Open in Chrome / Safari if blank."
                )
                cam_angles = ("1. Front", "2. Left", "3. Right")
                cam_shots: dict[str, bytes] = st.session_state.setdefault("camera_angle_shots", {})
                cam_gen = int(st.session_state.get("camera_reset_gen", 0))

                cam_slot = st.radio(
                    "Angle to Capture",
                    options=list(cam_angles),
                    horizontal=True,
                    key="camera_angle_selector",
                )
                live_cam_snap = st.camera_input(
                    f"Snap {cam_slot}",
                    key=f"camera_input_{cam_slot}_{cam_gen}",
                )
                if live_cam_snap is not None:
                    raw_cam = live_cam_snap.getvalue()
                    if raw_cam:
                        cam_shots[cam_slot] = raw_cam

                if cam_shots:
                    slot_cols = st.columns(3)
                    for idx, angle_lbl in enumerate(cam_angles):
                        with slot_cols[idx]:
                            if angle_lbl in cam_shots:
                                st.image(cam_shots[angle_lbl], caption=f"{angle_lbl} · Ready", width=115)
                            else:
                                st.caption(f"{angle_lbl}: Empty")
                    if st.button("Clear Camera Shots", key="clear_camera_shots_btn"):
                        st.session_state["camera_angle_shots"] = {}
                        st.session_state["camera_reset_gen"] = cam_gen + 1
                        st.rerun()

                for idx, angle_lbl in enumerate(cam_angles):
                    if angle_lbl in cam_shots:
                        raw_b = cam_shots[angle_lbl]
                        buf = io.BytesIO(raw_b)
                        buf.name = f"camera_angle_{idx + 1}.jpg"  # type: ignore[attr-defined]
                        buf.size = len(raw_b)  # type: ignore[attr-defined]
                        camera_photos.append(buf)

            wide_retry_active = bool(st.session_state.pop("ff_force_wide_search", False))
            with st.expander("Match Sensitivity (Optional)", expanded=False):
                t_col1, t_col2 = st.columns([2, 1])
                with t_col1:
                    preset = st.selectbox(
                        "Match Mode",
                        options=list(SENSITIVITY_PRESETS.keys()),
                        index=2 if wide_retry_active else 1,
                    )
                with t_col2:
                    default_show_boxes = st.toggle("Show Face Boxes", value=True)

                threshold = st.slider(
                    "Search Flexibility",
                    min_value=MIN_THRESHOLD,
                    max_value=MAX_THRESHOLD,
                    value=SENSITIVITY_PRESETS[preset],
                    step=0.01,
                    help="Slide right to catch harder side-angles & dim stage lighting; slide left for stricter matches.",
                )
            if wide_retry_active:
                threshold = SENSITIVITY_PRESETS["Wide Search (Stage / Drama / Low-Light)"]

            primary_check_file = (camera_photos[0] if camera_photos else None) or (
                uploaded_selfies[0] if uploaded_selfies else None
            )
            if primary_check_file is not None:
                try:
                    file_sig = (
                        getattr(primary_check_file, "file_id", None),
                        getattr(primary_check_file, "name", ""),
                        getattr(primary_check_file, "size", 0),
                    )
                    cached_q = st.session_state.get("selfie_quality_cache")
                    if cached_q and cached_q.get("sig") == file_sig:
                        q_report = cached_q["report"]
                    else:
                        primary_check_file.seek(0)
                        q_report = assess_selfie_quality(
                            primary_check_file.read(),
                            loaded_engine=get_cached_engine(PRIMARY_ENGINE),
                        )
                        primary_check_file.seek(0)
                        st.session_state["selfie_quality_cache"] = {"sig": file_sig, "report": q_report}
                        track_event(
                            session_id=session_id,
                            event_name="selfie_checked",
                            mode=mode,
                            is_sample_demo=False,
                            action_target="passed" if q_report.get("ok") else "failed",
                            utm_source=utm_source,
                            device_type=device_type,
                        )
                    if not q_report["ok"]:
                        st.error(q_report["message"])
                    elif q_report["warnings"]:
                        st.warning(f"{q_report['message']} " + " ".join(q_report["warnings"]))
                    else:
                        st.success(q_report["message"])
                except Exception:
                    pass

            search_clicked = st.button("Find My Photos", type="primary", width="stretch") or wide_retry_active

    target_selfie_files: list[Any] = []
    if camera_photos:
        target_selfie_files.extend(camera_photos)
    if uploaded_selfies:
        target_selfie_files.extend(uploaded_selfies)

    if search_clicked:
        valid_to_run = True
        if mode == MODE_CULRAV_25 and not culrav25_path:
            st.error("Culrav '25 archive is not configured on this server.")
            valid_to_run = False
        elif mode == MODE_CULRAV_26 and not culrav26_path:
            st.info("Culrav '26 photos haven't been published yet—check back soon!")
            valid_to_run = False
        elif not target_selfie_files:
            st.warning("Please upload or snap at least a Front Face selfie above.")
            valid_to_run = False

        if valid_to_run:
            st.session_state.pop("last_results", None)
            st.session_state.pop("last_zero_search", None)
            gc.collect()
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

                if mode == MODE_CULRAV_25 and culrav25_path:
                    pipe_box.markdown(build_live_pipeline_html(1, live_stats), unsafe_allow_html=True)
                    database = get_cached_index(culrav25_path)
                    active_db_path = culrav25_path
                    thumbs_db_candidate = CULRAV_25_THUMBS_PATH
                    live_stats["vectors_total"] = len(database)
                elif mode == MODE_CULRAV_26 and culrav26_path:
                    pipe_box.markdown(build_live_pipeline_html(1, live_stats), unsafe_allow_html=True)
                    database = get_cached_index(culrav26_path)
                    active_db_path = culrav26_path
                    thumbs_db_candidate = CULRAV_26_THUMBS_PATH
                    live_stats["vectors_total"] = len(database)
                else:
                    pipe_box.empty()
                    st.warning("Selected archive is unavailable right now.")
                    database = FaceIndex(paths=[], embeddings=np.empty((0, 512), dtype=np.float32))

                if len(database) > 0:
                    active_engine_name = database.engine or PRIMARY_ENGINE
                    pipe_box.markdown(build_live_pipeline_html(3, live_stats), unsafe_allow_html=True)
                    loaded_engine = get_cached_engine(active_engine_name)

                    selfie_vectors = extract_selfie_embeddings(
                        target_selfie_files,
                        loaded_engine=loaded_engine,
                        engine_name=active_engine_name,
                    )

                    pipe_box.markdown(build_live_pipeline_html(4, live_stats), unsafe_allow_html=True)
                    effective_threshold = calibrate_threshold_for_engine(threshold, active_engine_name)
                    t_search0 = time.perf_counter()
                    matches = find_matches(
                        selfie_embeddings=selfie_vectors,
                        database=database,
                        threshold=effective_threshold,
                        top_n=DEFAULT_MAX_RESULTS,
                        verify_paths=verify_paths,
                        use_cohort_zscore=(len(database) >= 150),
                        min_zscore=2.5,
                    )
                    live_stats["search_ms"] = (time.perf_counter() - t_search0) * 1000.0
                    pipe_box.empty()

                    if memory_thumbnails is None and matches and thumbs_db_candidate and os.path.exists(thumbs_db_candidate):
                        thumbs = load_thumbnails_from_sqlite(thumbs_db_candidate, [m["path"] for m in matches])
                        memory_thumbnails = thumbs or None

                    search_id_now = str(time.time_ns())
                    is_sample_run = False
                    probe_count_now = max(1, len(target_selfie_files))
                    matched_folders_now: list[str] = []
                    for m_item in matches:
                        f_name, _ = split_folder_and_name(m_item["path"])
                        if f_name not in matched_folders_now:
                            matched_folders_now.append(f_name)

                    track_event(
                        session_id=session_id,
                        search_id=search_id_now,
                        event_name="search_completed",
                        mode=mode,
                        is_sample_demo=is_sample_run,
                        preset=preset,
                        probe_count=probe_count_now,
                        threshold=effective_threshold,
                        matches_count=len(matches),
                        top_score=matches[0]["score_percent"] if matches else 0.0,
                        matched_folders=matched_folders_now,
                        zero_match=(len(matches) == 0),
                        search_ms=live_stats.get("search_ms"),
                        utm_source=utm_source,
                        device_type=device_type,
                    )

                    if not matches:
                        st.session_state.pop("last_results", None)
                        st.session_state["last_zero_search"] = {
                            "search_id": search_id_now,
                            "mode": mode,
                            "pipeline_stats": live_stats,
                            "folder_options": sorted(
                                {split_folder_and_name(p)[0] for p in database.paths}
                            ),
                        }
                    else:
                        for old_k in [k for k in st.session_state if str(k).startswith(("event_folder_filter_", "boost_match_selector_"))]:
                            st.session_state.pop(old_k, None)
                        st.session_state.pop("last_zero_search", None)
                        st.session_state["last_results"] = {
                            "search_id": search_id_now,
                            "mode": mode,
                            "is_sample_demo": is_sample_run,
                            "matches": matches,
                            "threshold": effective_threshold,
                            "db_path": active_db_path,
                            "live_db": database if active_db_path is None else None,
                            "thumbs_db_path": thumbs_db_candidate,
                            "verify_paths": verify_paths,
                            "selfie_vectors": selfie_vectors,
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
    cached_zero = st.session_state.get("last_zero_search")
    if cached_res and cached_res.get("mode") == mode:
        st.success(f"Found {len(cached_res['matches'])} matching photo(s)!")
        _render_results(cached_res, top_n=DEFAULT_MAX_RESULTS, show_boxes=default_show_boxes)
    elif cached_zero and cached_zero.get("mode") == mode:
        st.info(
            "No matches found with the current setting. "
            "Try Wide Search below for dark stage lighting, or add a Left / Right angle photo above."
        )
        if target_selfie_files:
            if st.button(
                "Retry with Wide Search (Stage & Low-Light)",
                type="primary",
                key="zero_retry_wide_btn",
                width="stretch",
            ):
                st.session_state["ff_force_wide_search"] = True
                st.rerun()
        render_post_results_feedback(
            session_id=session_id,
            search_id=str(cached_zero["search_id"]),
            mode=mode,
            utm_source=utm_source,
            device_type=device_type,
            folder_options=list(cached_zero.get("folder_options") or []),
            zero_match=True,
        )
        if cached_zero.get("pipeline_stats"):
            st.markdown('<div class="ff-pipe-section-label">Under the Hood · Search Execution Summary</div>', unsafe_allow_html=True)
            st.markdown(build_live_pipeline_html(5, cached_zero["pipeline_stats"]), unsafe_allow_html=True)

    active_drive_url = get_drive_url_for_mode(mode)
    if active_drive_url:
        tracker_html = build_drive_click_tracker_html(
            session_id=session_id,
            mode=mode,
            search_id=(
                str(cached_res["search_id"])
                if (cached_res and cached_res.get("mode") == mode)
                else (str(cached_zero["search_id"]) if (cached_zero and cached_zero.get("mode") == mode) else None)
            ),
            utm_source=utm_source,
            device_type=device_type,
            drive_url=active_drive_url,
        )
        if tracker_html:
            st.html(tracker_html, unsafe_allow_javascript=True)

    # Place the editorial photo showcase below the search tool & results so mobile users land directly on action
    st.divider()
    render_culrav_collage()


if __name__ == "__main__":
    main()

"""Post-results review prompt with cat mascot, DPDP notice, visual Product Impact, and Admin view."""

from __future__ import annotations

import base64
import html
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import altair as alt
import pandas as pd
import streamlit as st

from facefind.analytics import (
    delete_feedback_row,
    fetch_admin_feedback,
    fetch_admin_table_csv,
    fetch_public_product_metrics,
    get_supabase_config,
    is_admin_configured,
    sanitize_event_payload,
    set_feedback_approved,
    submit_feedback,
    track_event,
    verify_admin_pin,
)
from facefind.config import (
    DEFAULT_PRIVACY_CONTACT,
    DEFAULT_PUBLIC_APP_URL,
    MAX_REVIEW_CHARS,
    PUBLIC_PROOF_MIN_SEARCHES,
    get_config_value,
)
from facefind.hero import build_live_pipeline_html, render_neural_deep_dive

MISS_REASONS = (
    "Wrong person / look-alike matched",
    "Side angle / stage drama",
    "Dark / colored lighting",
    "Crowd / far away",
    "Blurry selfie",
)
EDITION_OPTIONS = ("All Real Traffic", "Culrav '26", "Culrav '25", "Live Search")
VERDICT_LABEL_TO_CODE = {
    "Found My Photos": "nailed_it",
    "Mixed in Someone Else": "missed_few",
    "Didn't Find Me": "missed_all",
}
RATING_LABELS = ("5 ★", "4 ★", "3 ★", "2 ★", "1 ★")


def _compact_html(raw: str) -> str:
    """Strip leading indentation so Streamlit Markdown never parses nested HTML as a code block."""
    return "".join(line.strip() for line in raw.splitlines() if line.strip())


@lru_cache(maxsize=1)
def _get_review_cat_data_uri() -> str:
    """Load the tracked review cat mascot image once per process as a base64 JPEG URI."""
    cat_path = Path(__file__).resolve().parent.parent / "assets" / "review_cat.jpg"
    if not cat_path.is_file():
        return ""
    encoded = base64.b64encode(cat_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


@lru_cache(maxsize=1)
def _get_thankyou_cat_data_uri() -> str:
    """Load the post-review thank-you cat mascot image once per process as a base64 PNG URI."""
    cat_path = Path(__file__).resolve().parent.parent / "assets" / "thankyou_cat.png"
    if not cat_path.is_file():
        return _get_review_cat_data_uri()
    encoded = base64.b64encode(cat_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@st.cache_data(ttl=120, show_spinner=False, max_entries=6)
def get_cached_public_metrics(target_mode: str | None = None) -> dict[str, Any]:
    """Cache aggregated Supabase metrics briefly so student reruns never stall."""
    return fetch_public_product_metrics(target_mode=target_mode)


def render_privacy_notice() -> None:
    """Display concise DPDP & biometric privacy disclosure."""
    contact = html.escape(get_config_value("PRIVACY_CONTACT", DEFAULT_PRIVACY_CONTACT))
    st.markdown(
        f"""
        <div class="ff-privacy-note">
          <b>Privacy &amp; DPDP Notice:</b> Selfies are processed strictly in memory (RAM) for facial matching and immediately discarded—FaceFind never stores uploaded photos, raw faces, IP addresses, or facial embeddings. Only anonymous event counts (scores, latency, mode, device bucket) and optional reviews you choose to submit are logged. To request deletion of a submitted review, contact {contact}.
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_live_proof_pill_html(
    metrics: dict[str, Any] | None = None,
    *,
    mobile_only: bool = False,
) -> str:
    """Build compact real-data social proof markup for desktop top bar and phone strip."""
    if metrics is None:
        metrics = get_cached_public_metrics(None)
    if not metrics.get("configured") or not metrics.get("reachable"):
        return ""

    real_searches = int(metrics.get("total_real_searches") or 0)
    fb = metrics.get("feedback_summary") or {}
    fb_total = int(fb.get("total_count") or 0)
    if real_searches < PUBLIC_PROOF_MIN_SEARCHES and fb_total < 3:
        return ""

    match_rate = float(metrics.get("match_success_rate") or 0.0)
    latency = float(metrics.get("median_search_ms") or 0.0)
    avg_rating = fb.get("avg_rating")

    if mobile_only:
        first_val = f"{avg_rating} ★" if avg_rating else f"{real_searches:,}+"
        first_lbl = f"{fb_total} Reviews" if avg_rating else "Real Searches"
        return _compact_html(
            f"""
            <div class="ff-mobile-proof-wrap">
              <div class="ff-proof-strip">
                <div class="ff-proof-chip">
                  <div class="ff-proof-chip-val">{first_val}</div>
                  <div class="ff-proof-chip-lbl">{first_lbl}</div>
                </div>
                <div class="ff-proof-chip">
                  <div class="ff-proof-chip-val">{match_rate:.0f}%</div>
                  <div class="ff-proof-chip-lbl">Match Rate</div>
                </div>
                <div class="ff-proof-chip">
                  <div class="ff-proof-chip-val">{latency:.1f} ms</div>
                  <div class="ff-proof-chip-lbl">Median Speed</div>
                </div>
              </div>
            </div>
            """
        )

    rating_seg = (
        f"<span><b>{avg_rating} ★</b> ({fb_total} reviews)</span>"
        if avg_rating
        else f"<span><b>{real_searches:,}+</b> searches</span>"
    )
    return _compact_html(
        f"""
        <div class="ff-top-proof-pill">
          {rating_seg}
          <span class="ff-proof-sep">·</span>
          <span><b>{match_rate:.0f}%</b> match</span>
          <span class="ff-proof-sep">·</span>
          <span><b>{latency:.1f} ms</b></span>
        </div>
        """
    )


def render_landing_proof_strip() -> None:
    """Show the phone-only 3-metric social proof bar below the hero on small screens."""
    markup = build_live_proof_pill_html(mobile_only=True)
    if markup:
        st.markdown(markup, unsafe_allow_html=True)


def _render_share_copy_button(
    *,
    share_url: str,
    session_id: str,
    search_id: str,
    mode: str,
    utm_source: str | None,
    device_type: str,
) -> None:
    cfg = get_supabase_config(require_service_role=False)
    telemetry_cfg: dict[str, Any] = {}
    if cfg is not None:
        url, anon_key = cfg
        telemetry_cfg = {
            "endpoint": f"{url}/rest/v1/events",
            "apikey": anon_key,
            "isJwt": anon_key.startswith("eyJ"),
            "payload": sanitize_event_payload(
                session_id=session_id,
                search_id=search_id,
                event_name="share_clicked",
                mode=mode,
                action_target="student_share",
                utm_source=utm_source,
                device_type=device_type,
            ),
        }

    safe_url_js = json.dumps(share_url)
    cfg_json = json.dumps(telemetry_cfg).replace("</", "<\\/")
    st.html(
        f"""
        <button id="ffShareCopyBtn" type="button" style="
          width: 100%;
          min-height: 44px;
          border-radius: 999px;
          border: 1px solid rgba(125, 211, 252, 0.36);
          background: rgba(56, 189, 248, 0.14);
          color: #e0f2fe;
          font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
          font-size: 0.88rem;
          font-weight: 600;
          letter-spacing: -0.01em;
          cursor: pointer;
          transition: all 0.2s ease;
        ">Copy Share Link</button>
        <script>
        (function () {{
          const btn = document.getElementById("ffShareCopyBtn");
          if (!btn || btn.dataset.bound) return;
          btn.dataset.bound = "1";
          const shareUrl = {safe_url_js};
          const telCfg = {cfg_json};
          btn.addEventListener("click", async function () {{
            try {{
              if (navigator.clipboard && navigator.clipboard.writeText) {{
                await navigator.clipboard.writeText(shareUrl);
              }}
              btn.textContent = "Copied Link to Clipboard";
              btn.style.background = "rgba(48, 209, 88, 0.18)";
              btn.style.borderColor = "rgba(48, 209, 88, 0.55)";
              if (telCfg && telCfg.endpoint && telCfg.apikey) {{
                const h = {{
                  "Content-Type": "application/json",
                  "apikey": telCfg.apikey,
                  "Prefer": "return=minimal"
                }};
                if (telCfg.isJwt) h["Authorization"] = "Bearer " + telCfg.apikey;
                fetch(telCfg.endpoint, {{
                  method: "POST",
                  keepalive: true,
                  headers: h,
                  body: JSON.stringify(telCfg.payload)
                }}).catch(function () {{}});
              }}
              setTimeout(function () {{
                btn.textContent = "Copy Share Link";
                btn.style.background = "rgba(56, 189, 248, 0.14)";
                btn.style.borderColor = "rgba(125, 211, 252, 0.36)";
              }}, 2200);
            }} catch (_) {{}}
          }});
        }})();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def render_post_results_feedback(
    *,
    session_id: str,
    search_id: str,
    mode: str,
    utm_source: str | None,
    device_type: str,
    folder_options: list[str],
    zero_match: bool,
    locked_extra_count: int = 0,
) -> None:
    """Render enlarged gallery-scale cat review card + full-width share strip cleanly."""
    share_url = get_config_value("PUBLIC_APP_URL", DEFAULT_PUBLIC_APP_URL).rstrip("/") + "/?src=student_share"
    cat_uri = _get_review_cat_data_uri()
    thankyou_uri = _get_thankyou_cat_data_uri()

    submitted_ids: dict[str, str] = st.session_state.setdefault("submitted_feedback_ids", {})
    with st.container(border=True):
        if search_id in submitted_ids:
            cat_col, msg_col = st.columns([0.82, 1.9], vertical_alignment="center")
            with cat_col:
                if thankyou_uri:
                    st.markdown(
                        _compact_html(
                            f"""
                            <div class="ff-cat-frame">
                              <img class="ff-cat-portrait" src="{thankyou_uri}" alt="Thank you cat" />
                              <div class="ff-cat-caption">Thank you!</div>
                            </div>
                            """
                        ),
                        unsafe_allow_html=True,
                    )
            with msg_col:
                st.markdown(
                    _compact_html(
                        f"""
                        <div class="ff-cat-hero">
                          <div class="ff-cat-title">Thank you — review saved!</div>
                          <div class="ff-cat-sub">{html.escape(submitted_ids[search_id])}</div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
        else:
            cat_col, form_col = st.columns([0.82, 1.9], vertical_alignment="center")
            with cat_col:
                if cat_uri:
                    st.markdown(
                        _compact_html(
                            f"""
                            <div class="ff-cat-frame">
                              <img class="ff-cat-portrait" src="{cat_uri}" alt="Please leave a review" />
                              <div class="ff-cat-caption">5-sec review, please!</div>
                            </div>
                            """
                        ),
                        unsafe_allow_html=True,
                    )
            with form_col:
                if zero_match:
                    prompt_title = "Didn't spot yourself? Tell us what happened."
                    prompt_sub = "A 5-second note tells us which stage lights or angles to tune next."
                elif locked_extra_count > 0:
                    prompt_title = f"Unlock {locked_extra_count} more photo(s) — rate your Top 10!"
                    prompt_sub = "Give a quick star rating below to unlock See More & Low-Light / Side-Angle matches."
                else:
                    prompt_title = "Got your photos? Drop a quick review."
                    prompt_sub = "Your quick rating & 1-line note directly helps us tune FaceFind for Culrav '26."
                st.markdown(
                    _compact_html(
                        f"""
                        <div class="ff-cat-hero">
                          <div class="ff-cat-title">{html.escape(prompt_title)}</div>
                          <div class="ff-cat-sub">{html.escape(prompt_sub)}</div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )

                default_verdict_idx = 2 if zero_match else 0
                chosen_label = st.radio(
                    "How did these results do?",
                    options=list(VERDICT_LABEL_TO_CODE.keys()),
                    index=default_verdict_idx,
                    horizontal=True,
                    key=f"fb_verdict_radio_{search_id}",
                )
                verdict_code = VERDICT_LABEL_TO_CODE.get(chosen_label or "Found My Photos", "nailed_it")

                reason_tag: str | None = None
                event_folder: str | None = None
                if verdict_code in ("missed_few", "missed_all"):
                    r1, r2 = st.columns(2)
                    with r1:
                        picked_reason = st.selectbox(
                            "What happened? (Optional)",
                            options=["(Skip)"] + list(MISS_REASONS),
                            key=f"fb_reason_{search_id}",
                        )
                        reason_tag = None if picked_reason == "(Skip)" else picked_reason
                    with r2:
                        folder_choices = ["(Any / Not sure)"] + sorted(set(folder_options))
                        picked_folder = st.selectbox(
                            "Which event? (Optional)",
                            options=folder_choices,
                            key=f"fb_folder_{search_id}",
                        )
                        event_folder = None if picked_folder == "(Any / Not sure)" else picked_folder

                rating_pick = st.radio(
                    "Rate Your Results *",
                    options=list(RATING_LABELS),
                    index=None,
                    horizontal=True,
                    key=f"fb_rating_radio_{search_id}",
                )

                review_text = st.text_area(
                    f"One quick line (Optional, max {MAX_REVIEW_CHARS} chars)",
                    max_chars=MAX_REVIEW_CHARS,
                    height=84,
                    placeholder="e.g., Found my Natyamanch photos cleanly (or had a look-alike in frame 4)",
                    key=f"fb_text_{search_id}",
                )

                submit_label = (
                    f"Submit Rating & Unlock {locked_extra_count} More Photos"
                    if locked_extra_count > 0
                    else "Submit Review"
                )
                if st.button(submit_label, type="primary", key=f"fb_submit_{search_id}", width="stretch"):
                    if rating_pick is None:
                        st.warning("Please pick a star rating (1–5 ★) before submitting.")
                    else:
                        rating_val = int(rating_pick.split()[0])
                        _, msg = submit_feedback(
                            session_id=session_id,
                            search_id=search_id,
                            mode=mode,
                            verdict=verdict_code,
                            reason_tag=reason_tag,
                            event_folder=event_folder,
                            rating=rating_val,
                            review_text=review_text,
                            utm_source=utm_source,
                            device_type=device_type,
                        )
                        submitted_ids[search_id] = msg
                        st.rerun()

    with st.container(border=True):
        s_txt, s_url, s_btn = st.columns([1.15, 1.55, 0.95], vertical_alignment="center")
        with s_txt:
            st.markdown("**Share With Your Crew**")
            st.caption("Save friends from scrolling thousands of Drive photos.")
        with s_url:
            st.markdown(f'<div class="ff-share-box">{html.escape(share_url)}</div>', unsafe_allow_html=True)
        with s_btn:
            _render_share_copy_button(
                share_url=share_url,
                session_id=session_id,
                search_id=search_id,
                mode=mode,
                utm_source=utm_source,
                device_type=device_type,
            )

    render_privacy_notice()


def build_kpi_strip_html(metrics: dict[str, Any]) -> str:
    """Build a responsive 5-KPI Bento grid cleanly highlighting North Star & Guardrails."""
    real_searches = int(metrics.get("total_real_searches") or 0)
    searching_users = int(metrics.get("real_searching_sessions") or 0)
    conv = metrics.get("search_to_value_conversion_rate", 0.0)
    match_rate = metrics.get("match_success_rate", 0.0)
    latency = metrics.get("median_search_ms", 0.0)
    qual_pass = metrics.get("quality_pass_rate", 0.0)
    va = metrics.get("value_actions_breakdown") or {}
    zip_cnt = int(va.get("zip") or 0)
    csv_cnt = int(va.get("csv") or 0)
    drv_cnt = int(va.get("drive_open") or 0)
    fb = metrics.get("feedback_summary") or {}
    avg_rating = fb.get("avg_rating")
    rating_display = f"{avg_rating} ★" if avg_rating else "—"
    fb_total = int(fb.get("total_count") or 0)

    return _compact_html(
        f"""
        <div class="ff-kpi-grid">
          <div class="ff-kpi-tile hero-star">
            <div class="ff-kpi-label">North Star · Search → Value</div>
            <div class="ff-kpi-value">{conv}%</div>
            <div class="ff-kpi-sub">{zip_cnt} ZIP · {csv_cnt} CSV · {drv_cnt} Drive</div>
          </div>
          <div class="ff-kpi-tile">
            <div class="ff-kpi-label">Real Searches</div>
            <div class="ff-kpi-value">{real_searches:,}</div>
            <div class="ff-kpi-sub">{searching_users:,} unique searchers</div>
          </div>
          <div class="ff-kpi-tile">
            <div class="ff-kpi-label">Match Success (≥1)</div>
            <div class="ff-kpi-value">{match_rate}%</div>
            <div class="ff-kpi-sub">Zero-match: {metrics.get('zero_match_rate', 0.0)}%</div>
          </div>
          <div class="ff-kpi-tile">
            <div class="ff-kpi-label">Median Latency</div>
            <div class="ff-kpi-value">{latency} ms</div>
            <div class="ff-kpi-sub">Quality pass: {qual_pass}%</div>
          </div>
          <div class="ff-kpi-tile">
            <div class="ff-kpi-label">Student CSAT</div>
            <div class="ff-kpi-value">{rating_display}</div>
            <div class="ff-kpi-sub">{fb_total} feedback responses</div>
          </div>
        </div>
        """
    )


def build_conversion_funnel_html(metrics: dict[str, Any]) -> str:
    """Render a glowing 4-stage dark-glass conversion funnel with proportional bars."""
    fc = metrics.get("funnel_counts") or {}
    visited = int(fc.get("visited_sessions") or metrics.get("total_sessions") or 0)
    searching = int(fc.get("searching_sessions") or metrics.get("real_searching_sessions") or 0)
    matched = int(fc.get("matched_sessions") or 0)
    valued = int(fc.get("value_sessions") or 0)

    if matched == 0 and searching > 0 and float(metrics.get("match_success_rate") or 0) > 0:
        matched = int(round(searching * (float(metrics["match_success_rate"]) / 100.0)))

    top_base = max(1, visited, searching)
    stages = [
        ("1. Sessions Landed", visited, top_base, "ff-fill-sky"),
        ("2. Ran Real Search", searching, max(1, visited or searching), "ff-fill-indigo"),
        ("3. Found ≥1 Photo", matched, max(1, searching), "ff-fill-sky"),
        ("4. Value Action (ZIP / CSV / Drive)", valued, max(1, searching), "ff-fill-emerald"),
    ]

    rows_html = []
    for idx, (label, count, denom, fill_cls) in enumerate(stages):
        width_pct = min(100.0, max(4.0 if count > 0 else 0.0, (count / top_base) * 100.0))
        step_pct = min(100.0, round((count / max(1, denom)) * 100.0, 1)) if denom > 0 else 0.0
        pill_html = f'<span class="ff-funnel-pill">{step_pct}%</span>' if idx > 0 else '<span class="ff-funnel-pill">Base</span>'
        rows_html.append(
            f"""
            <div class="ff-funnel-row">
              <div class="ff-funnel-meta">
                <span class="ff-funnel-name">{html.escape(label)}</span>
                <span class="ff-funnel-stat">{count:,} {pill_html}</span>
              </div>
              <div class="ff-funnel-track">
                <div class="ff-funnel-fill {fill_cls}" style="width:{width_pct:.1f}%;animation-delay:{idx * 0.08:.2f}s;"></div>
              </div>
            </div>
            """
        )

    return _compact_html(
        f"""
        <div class="ff-funnel-card">
          <div class="bento-kicker">Activation Funnel</div>
          <div class="bento-title" style="margin-bottom:2px;">End-to-End Student Conversion</div>
          <div class="bento-copy" style="font-size:0.80rem;margin-bottom:6px;">Tracks real non-demo sessions from visit through export or Drive launch.</div>
          {''.join(rows_html)}
        </div>
        """
    )


def build_bar_card_html(
    *,
    kicker: str,
    title: str,
    items: Sequence[dict[str, Any]],
    label_key: str,
    value_key: str,
    empty_text: str,
    fill_class: str = "ff-fill-sky",
    unit_suffix: str = "",
) -> str:
    """Render a reusable dark-glass horizontal progress bar card for mobile & desktop."""
    if not items:
        return _compact_html(
            f"""
            <div class="ff-bar-card">
              <div class="bento-kicker">{html.escape(kicker)}</div>
              <div class="bento-title" style="font-size:1rem;">{html.escape(title)}</div>
              <div class="bento-copy" style="font-size:0.82rem;margin-top:8px;">{html.escape(empty_text)}</div>
            </div>
            """
        )

    numeric_vals = [float(item.get(value_key) or 0) for item in items]
    max_val = max(numeric_vals) if numeric_vals else 1.0
    total_val = sum(numeric_vals) if sum(numeric_vals) > 0 else 1.0

    rows = []
    for idx, item in enumerate(items[:8]):
        raw_lbl = str(item.get(label_key) or "Other")
        val = float(item.get(value_key) or 0)
        val_fmt = f"{int(val):,}" if val.is_integer() else f"{val:.1f}"
        share_pct = round((val / total_val) * 100.0, 1)
        bar_pct = min(100.0, max(6.0 if val > 0 else 0.0, (val / max(1e-6, max_val)) * 100.0))
        extra = ""
        if "avg_matches" in item and item["avg_matches"] is not None:
            extra = f" · {item['avg_matches']} avg"
        rows.append(
            f"""
            <div class="ff-bar-item">
              <div class="ff-bar-head">
                <span class="ff-bar-name">{html.escape(raw_lbl)}</span>
                <span class="ff-bar-val">{val_fmt}{html.escape(unit_suffix)} ({share_pct}%){html.escape(extra)}</span>
              </div>
              <div class="ff-bar-track">
                <div class="ff-bar-fill {fill_class}" style="width:{bar_pct:.1f}%;animation-delay:{idx * 0.06:.2f}s;"></div>
              </div>
            </div>
            """
        )

    return _compact_html(
        f"""
        <div class="ff-bar-card">
          <div class="bento-kicker">{html.escape(kicker)}</div>
          <div class="bento-title" style="font-size:1rem;">{html.escape(title)}</div>
          {''.join(rows)}
        </div>
        """
    )


def build_similarity_buckets_html(metrics: dict[str, Any]) -> str:
    """Render confidence score buckets and all-time peak top_score in a dark-glass card."""
    buckets = metrics.get("similarity_buckets") or []
    summary = metrics.get("peak_similarity_summary") or {}
    max_score = float(summary.get("max_score") or 0.0)
    avg_score = float(summary.get("avg_score") or 0.0)

    if not buckets:
        return _compact_html(
            """
            <div class="ff-bar-card">
              <div class="bento-kicker">Confidence Buckets</div>
              <div class="bento-title" style="font-size:1rem;">Peak Similarity Distribution</div>
              <div class="bento-copy" style="font-size:0.82rem;margin-top:8px;">Similarity score buckets populate once real matched searches complete.</div>
            </div>
            """
        )

    vals = [float(b.get("searches") or 0) for b in buckets]
    max_val = max(vals) if vals else 1.0
    total_val = sum(vals) if sum(vals) > 0 else 1.0

    fill_by_prefix = (
        ("80", "ff-fill-emerald"),
        ("65", "ff-fill-sky"),
        ("50", "ff-fill-indigo"),
    )

    rows = []
    for idx, item in enumerate(buckets[:6]):
        raw_lbl = str(item.get("bucket_label") or "Other")
        val = float(item.get("searches") or 0)
        val_fmt = f"{int(val):,}" if val.is_integer() else f"{val:.1f}"
        share_pct = round((val / total_val) * 100.0, 1)
        bar_pct = min(100.0, max(6.0 if val > 0 else 0.0, (val / max(1e-6, max_val)) * 100.0))
        fill_cls = "ff-fill-amber"
        for prefix, cls_name in fill_by_prefix:
            if raw_lbl.startswith(prefix):
                fill_cls = cls_name
                break
        rows.append(
            f"""
            <div class="ff-bar-item">
              <div class="ff-bar-head">
                <span class="ff-bar-name">{html.escape(raw_lbl)}</span>
                <span class="ff-bar-val">{val_fmt} ({share_pct}%)</span>
              </div>
              <div class="ff-bar-track">
                <div class="ff-bar-fill {fill_cls}" style="width:{bar_pct:.1f}%;animation-delay:{idx * 0.06:.2f}s;"></div>
              </div>
            </div>
            """
        )

    return _compact_html(
        f"""
        <div class="ff-bar-card">
          <div class="bento-kicker">Confidence Buckets · #1 Output Score</div>
          <div class="bento-title" style="font-size:1rem;">Peak Similarity Distribution</div>
          <div style="display:flex;flex-wrap:wrap;gap:8px;margin:4px 0 10px 0;">
            <span class="ff-funnel-pill">Best Peak: {max_score:.1f}%</span>
            <span class="ff-funnel-pill">Avg Top Match: {avg_score:.1f}%</span>
          </div>
          {''.join(rows)}
        </div>
        """
    )


def build_top_match_highlights_df(metrics: dict[str, Any]) -> pd.DataFrame:
    """Convert anonymous top_match_highlights telemetry into a clean display DataFrame."""
    rows = metrics.get("top_match_highlights") or []
    cols = ["Edition", "Top Event", "Angles", "Matches", "Peak Similarity", "Latency (ms)"]
    if not rows:
        return pd.DataFrame(columns=cols)

    parsed: list[dict[str, Any]] = []
    for item in rows[:8]:
        parsed.append(
            {
                "Edition": str(item.get("mode") or "FaceFind"),
                "Top Event": str(item.get("top_folder") or "Gallery"),
                "Angles": int(item.get("probe_count") or 1),
                "Matches": int(item.get("matches_count") or 0),
                "Peak Similarity": round(float(item.get("top_score") or 0.0), 1),
                "Latency (ms)": round(float(item.get("search_ms") or 0.0), 1),
            }
        )
    return pd.DataFrame(parsed, columns=cols)


def build_daily_trend_chart(daily_trend: Sequence[dict[str, Any]]) -> alt.Chart | None:
    """Create a dark-glass Altair glowing area + point chart for fest-week search volume."""
    if not daily_trend or len(daily_trend) < 2:
        return None

    df = pd.DataFrame(daily_trend)
    if "day" not in df.columns or "searches" not in df.columns:
        return None

    df["searches"] = pd.to_numeric(df["searches"], errors="coerce").fillna(0)
    if "matched_searches" in df.columns:
        df["matched_searches"] = pd.to_numeric(df["matched_searches"], errors="coerce").fillna(0)
    else:
        df["matched_searches"] = df["searches"]

    base = alt.Chart(df).encode(
        x=alt.X("day:T", title=None, axis=alt.Axis(format="%b %d", labelColor="#94a3b8", grid=False, domainColor="#334155")),
        y=alt.Y("searches:Q", title="Searches", axis=alt.Axis(labelColor="#94a3b8", titleColor="#94a3b8", gridColor="rgba(148,163,184,0.12)", tickMinStep=1)),
        tooltip=[
            alt.Tooltip("day:T", title="Date", format="%b %d, %Y"),
            alt.Tooltip("searches:Q", title="Real Searches"),
            alt.Tooltip("matched_searches:Q", title="Matched Searches"),
        ],
    )

    area = base.mark_area(
        line={"color": "#38bdf8", "strokeWidth": 2.5},
        point={"color": "#bae6fd", "size": 55},
        color=alt.Gradient(
            gradient="linear",
            stops=[
                alt.GradientStop(color="rgba(56, 189, 248, 0.42)", offset=0),
                alt.GradientStop(color="rgba(56, 189, 248, 0.02)", offset=1),
            ],
            x1=1,
            x2=1,
            y1=0,
            y2=1,
        ),
    )

    return (
        area.properties(height=235)
        .configure(background="transparent")
        .configure_view(stroke=None)
    )


def _render_case_study_tab() -> None:
    st.markdown("### PM Case Study — FaceFind (Culrav '25 → '26)")
    st.caption(
        "Product problem, trade-offs, engineering constraints, and roadmap built for mobile-first festival retrieval."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="bento-card">
              <div class="bento-kicker">01 · Problem &amp; Target User</div>
              <div class="bento-title">2,000–10,000+ Unindexed DSLR Photos</div>
              <div class="bento-copy">
                After major fest days, photography clubs share gigabytes of raw folders across stage events
                (<i>Desi Sync, Natyamanch, Nukkad, Hasyamanch, Pratibimb</i>). Students on phones spent
                45–90 minutes manually scrolling Drive links just to locate 4–10 personal moments.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="bento-card">
              <div class="bento-kicker">02 · North Star &amp; Guardrails</div>
              <div class="bento-title">Value Activation, Not Vanity Clicks</div>
              <div class="bento-copy">
                • <b>North-Star KPI:</b> <code>%</code> of real searched sessions converting to a <b>.zip</b>, <b>.csv</b>, or <b>Open Drive Originals</b> click.<br/>
                • <b>Guardrails:</b> Median FAISS latency (ms), zero-match rate (%), and upfront blurry/no-face selfie gate rate (%).
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c3, c4 = st.columns(2)
    with c3:
        st.markdown(
            """
            <div class="bento-card">
              <div class="bento-kicker">03 · v1 → v2 Product Decisions</div>
              <div class="bento-title">High-Recall Under Free 1 GB Cloud RAM</div>
              <div class="bento-copy">
                • Replaced TF DeepFace (~750 MB) with <b>ONNX SCRFD-10G + ArcFace R50</b> (~290–335 MB RSS) + CLAHE dark-stage rescue.<br/>
                • Compressed 45.5 MB `.pkl` down to `11.50 MB` `float16 .npz` (`12,658` Culrav '25 vectors) + on-demand SQLite previews.<br/>
                • Added <b>Multi-Angle probes</b>, <b>Zoom-to-Face</b> mobile crops, and <b>manual Find More Like This</b> instead of risky auto-expansion.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            """
            <div class="bento-card">
              <div class="bento-kicker">04 · Privacy &amp; Next Iteration</div>
              <div class="bento-title">DPDP-Safe Telemetry + Culrav '26 Scale</div>
              <div class="bento-copy">
                • Zero uploaded photos or biometric vectors are ever logged—telemetry records anonymous UUID funnel counts only.<br/>
                • <b>Next:</b> 2×2 overlapping tile detection for 1-photo crowd attendees + Azure for Students Docker VM for high fest-week concurrency.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_product_impact_page() -> None:
    """Render the public read-only Product Impact funnel + visual charts + PM Case Study view."""
    st.markdown("### FaceFind Product Impact & Telemetry")
    st.caption(
        "Read-only aggregate funnel metrics (1-click Demo Sample Portrait runs excluded automatically)."
    )

    tab_funnel, tab_case = st.tabs(["Live Funnel & Proof", "PM Case Study"])

    with tab_case:
        _render_case_study_tab()

    with tab_funnel:
        f_col, _ = st.columns([1.4, 2.6])
        with f_col:
            selected_edition = st.selectbox(
                "Filter Edition",
                options=list(EDITION_OPTIONS),
                index=0,
                key="public_impact_edition",
            )
        target_mode = None if selected_edition == "All Real Traffic" else selected_edition
        metrics = get_cached_public_metrics(target_mode)

        if not metrics.get("configured"):
            st.info(
                "Analytics backend is running in local/offline mode (`SUPABASE_URL` / `SUPABASE_ANON_KEY` not configured yet). "
                "Apply [sql/supabase_schema.sql](sql/supabase_schema.sql) and add secrets to activate live Culrav metrics."
            )
        elif not metrics.get("reachable"):
            st.warning("Analytics backend is temporarily unreachable; search and photo matching continue normally.")

        real_searches = int(metrics.get("total_real_searches") or 0)
        if real_searches < PUBLIC_PROOF_MIN_SEARCHES:
            st.info(
                f"**Pre-Launch Telemetry Active ({real_searches}/{PUBLIC_PROOF_MIN_SEARCHES} real searches logged):** "
                f"Public homepage proof unlocks automatically at {PUBLIC_PROOF_MIN_SEARCHES}+ real searches—zero seeded numbers."
            )

        st.markdown(build_kpi_strip_html(metrics), unsafe_allow_html=True)

        viz_left, viz_right = st.columns([1.15, 1])
        with viz_left:
            st.markdown(build_conversion_funnel_html(metrics), unsafe_allow_html=True)
        with viz_right:
            trend_chart = build_daily_trend_chart(metrics.get("daily_trend") or [])
            with st.container(border=True):
                st.markdown(
                    '<div class="bento-kicker">Traffic Pulse</div>'
                    '<div class="bento-title" style="font-size:1rem;margin-bottom:4px;">Daily Search Volume (Last 14 Days)</div>',
                    unsafe_allow_html=True,
                )
                if trend_chart is not None:
                    st.altair_chart(trend_chart, width="stretch")
                else:
                    day_pts = metrics.get("daily_trend") or []
                    if len(day_pts) == 1:
                        pt = day_pts[0]
                        st.caption(
                            f"Day 1 logged ({pt.get('day')}): **{pt.get('searches', 0)}** real search(es). "
                            "Multi-day glowing trend chart renders automatically once day 2 traffic arrives."
                        )
                    else:
                        st.caption("Daily search spike chart renders automatically once multi-day telemetry arrives.")

        st.markdown("#### Feature Impact *(Observational — Self-Selected Cohorts)*")
        ma = metrics.get("multi_angle_lift") or {}
        sa = ma.get("single_angle") or {}
        mu = ma.get("multi_angle") or {}
        bi = metrics.get("boost_impact") or {}

        o1, o2, o3 = st.columns(3)
        with o1:
            st.markdown(
                f"""
                <div class="bento-card">
                  <div class="bento-kicker">Single Selfie (1 Probe)</div>
                  <div class="bento-title">{sa.get('avg_matches', 0)} avg matches</div>
                  <div class="bento-copy">
                    Observational <code>n={sa.get('searches', 0)}</code> searches · Zero-match rate: <b>{sa.get('zero_match_rate', 0)}%</b>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with o2:
            st.markdown(
                f"""
                <div class="bento-card" style="border-color: rgba(56, 189, 248, 0.35);">
                  <div class="bento-kicker">Multi-Angle (2–3 Probes)</div>
                  <div class="bento-title">{mu.get('avg_matches', 0)} avg matches</div>
                  <div class="bento-copy">
                    Observational <code>n={mu.get('searches', 0)}</code> searches · Zero-match rate: <b>{mu.get('zero_match_rate', 0)}%</b>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with o3:
            st.markdown(
                f"""
                <div class="bento-card">
                  <div class="bento-kicker">Find More Like This</div>
                  <div class="bento-title">{bi.get('boost_clicks', 0)} boosts triggered</div>
                  <div class="bento-copy">
                    Average extra stage shots recovered per boost: <b>+{bi.get('avg_extra_matches', 0)}</b>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("#### Peak Match Quality & Similarity Highlights")
        sim_left, sim_right = st.columns([1.0, 1.25])
        with sim_left:
            st.markdown(build_similarity_buckets_html(metrics), unsafe_allow_html=True)
        with sim_right:
            highlights_df = build_top_match_highlights_df(metrics)
            with st.container(border=True):
                st.markdown(
                    '<div class="bento-kicker">Top-1 Output Per Search · Privacy-Safe</div>'
                    '<div class="bento-title" style="font-size:1rem;margin-bottom:4px;">Highest Similarity Snapshot</div>'
                    '<div class="bento-copy" style="font-size:0.80rem;margin-bottom:8px;">Anonymous peak cosine match achieved by the #1 output photo across recent searches (zero photos or selfies stored).</div>',
                    unsafe_allow_html=True,
                )
                if not highlights_df.empty:
                    st.dataframe(
                        highlights_df,
                        width="stretch",
                        hide_index=True,
                        height=228,
                        column_config={
                            "Edition": st.column_config.TextColumn("Edition", width="small"),
                            "Top Event": st.column_config.TextColumn("Top Event", width="small"),
                            "Angles": st.column_config.NumberColumn("Angles", format="%d"),
                            "Matches": st.column_config.NumberColumn("Matches", format="%d"),
                            "Peak Similarity": st.column_config.ProgressColumn(
                                "Peak Similarity",
                                min_value=0.0,
                                max_value=100.0,
                                format="%.1f%%",
                            ),
                            "Latency (ms)": st.column_config.NumberColumn("Latency", format="%.1f ms"),
                        },
                    )
                else:
                    st.caption(
                        "Peak similarity rows populate once real matched searches are logged "
                        "(ensure the latest sql/supabase_schema.sql has been executed in Supabase)."
                    )

        if (
            metrics.get("reachable")
            and real_searches > 0
            and not (metrics.get("preset_breakdown") or [])
            and not (metrics.get("similarity_buckets") or [])
        ):
            st.caption(
                "Schema sync note: Re-run the latest `sql/supabase_schema.sql` in your Supabase SQL Editor once "
                "to enable Sensitivity Presets, Similarity Buckets, and Peak Highlights for existing searches."
            )

        b_col1, b_col2 = st.columns(2)
        with b_col1:
            st.markdown(
                build_bar_card_html(
                    kicker="Archive Demand",
                    title="Dynamic Event Folder Activity",
                    items=metrics.get("event_folder_popularity") or [],
                    label_key="folder_name",
                    value_key="hits",
                    empty_text="No event folder search activity logged for this filter yet.",
                    fill_class="ff-fill-sky",
                ),
                unsafe_allow_html=True,
            )
            st.markdown(
                build_bar_card_html(
                    kicker="Client Mix",
                    title="Mobile vs Desktop Sessions",
                    items=metrics.get("device_breakdown") or [],
                    label_key="device_type",
                    value_key="sessions",
                    empty_text="No session device data yet.",
                    fill_class="ff-fill-indigo",
                ),
                unsafe_allow_html=True,
            )

        with b_col2:
            st.markdown(
                build_bar_card_html(
                    kicker="Growth Channels",
                    title="Acquisition Sources (?src=)",
                    items=metrics.get("utm_breakdown") or [],
                    label_key="utm_source",
                    value_key="sessions",
                    empty_text="No UTM session data yet.",
                    fill_class="ff-fill-emerald",
                ),
                unsafe_allow_html=True,
            )
            st.markdown(
                build_bar_card_html(
                    kicker="Match Tuning",
                    title="Sensitivity Preset Choices",
                    items=metrics.get("preset_breakdown") or [],
                    label_key="preset",
                    value_key="searches",
                    empty_text="Preset breakdown populates once searches run.",
                    fill_class="ff-fill-sky",
                ),
                unsafe_allow_html=True,
            )

        reasons = metrics.get("zero_match_reasons") or []
        if reasons:
            st.markdown(
                build_bar_card_html(
                    kicker="Voice of Customer",
                    title="Zero-Match & Missed-Shot Reasons",
                    items=reasons,
                    label_key="reason_tag",
                    value_key="count",
                    empty_text="No miss-reason feedback submitted yet.",
                    fill_class="ff-fill-amber",
                ),
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown("#### Verified Student Reviews")
        approved_reviews = metrics.get("approved_reviews") or []
        if approved_reviews:
            rev_cols = st.columns(2)
            for idx, item in enumerate(approved_reviews):
                stars = f"{'★' * int(item['rating'])} " if item.get("rating") else ""
                folder_tag = f" · {item['event_folder']}" if item.get("event_folder") else ""
                mode_tag = html.escape(str(item.get("mode") or "FaceFind"))
                body = html.escape(str(item.get("review_text") or ""))
                with rev_cols[idx % 2]:
                    st.markdown(
                        f"""
                        <div class="ff-review-card">
                          <div class="ff-review-meta">{stars}{mode_tag}{html.escape(folder_tag)}</div>
                          <div class="ff-review-body">"{body}"</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        else:
            st.caption("Approved student feedback quotes will appear here automatically once Culrav reviews are moderated.")

        st.divider()
        st.markdown("#### Live Neural Pipeline & Vector Architecture")
        st.caption(
            "Real-time inference stages and interactive 5-layer deep-learning topology powering every search."
        )
        median_ms_val = metrics.get("median_search_ms")
        live_demo_stats: dict[str, Any] = {
            "vectors_total": 12658,
            "faces_detected": 12658,
            "search_ms": float(median_ms_val) if median_ms_val else 14.2,
        }
        st.markdown(build_live_pipeline_html(active_stage=5, stats=live_demo_stats), unsafe_allow_html=True)
        render_neural_deep_dive()


def render_admin_moderation_page() -> None:
    """PIN-gated admin portal (`?admin=1`) for review moderation and resume CSV export."""
    st.markdown("### FaceFind Admin & Analytics Moderation")

    if not is_admin_configured():
        st.warning(
            "Admin moderation requires both `ANALYTICS_PIN` and `SUPABASE_SERVICE_ROLE_KEY` set via "
            "`os.environ` or `.streamlit/secrets.toml`."
        )
        return

    if not st.session_state.get("admin_unlocked"):
        with st.form("admin_pin_form"):
            pin = st.text_input("Enter Analytics Admin PIN", type="password")
            submitted = st.form_submit_button("Unlock Admin View", type="primary")
        if submitted:
            if verify_admin_pin(pin):
                st.session_state["admin_unlocked"] = True
                st.rerun()
            else:
                st.error("Invalid PIN.")
        return

    a1, a2 = st.columns([3, 1])
    with a1:
        st.success("Admin moderation unlocked (using service-role privileges).")
    with a2:
        if st.button("Lock Admin Session", width="stretch"):
            st.session_state["admin_unlocked"] = False
            st.rerun()

    metrics = fetch_public_product_metrics(None)
    st.markdown(
        f"**Snapshot:** {metrics.get('total_sessions', 0)} sessions · "
        f"{metrics.get('total_real_searches', 0)} real searches · "
        f"{metrics.get('search_to_value_conversion_rate', 0.0)}% value conversion"
    )

    exp1, exp2 = st.columns(2)
    with exp1:
        if st.button("Fetch Events CSV", width="stretch"):
            st.session_state["admin_events_csv"] = fetch_admin_table_csv("events")
        if st.session_state.get("admin_events_csv"):
            st.download_button(
                "Download events.csv",
                data=st.session_state["admin_events_csv"],
                file_name="facefind_events.csv",
                mime="text/csv",
                width="stretch",
            )
    with exp2:
        if st.button("Fetch Feedback CSV", width="stretch"):
            st.session_state["admin_feedback_csv"] = fetch_admin_table_csv("feedback")
        if st.session_state.get("admin_feedback_csv"):
            st.download_button(
                "Download feedback.csv",
                data=st.session_state["admin_feedback_csv"],
                file_name="facefind_feedback.csv",
                mime="text/csv",
                width="stretch",
            )

    st.divider()
    st.markdown("#### Moderate Submitted Student Reviews")
    mod_mode = st.selectbox("Edition Filter", options=["All", "Culrav '26", "Culrav '25", "Live Search"])
    rows = fetch_admin_feedback(limit=120, mode_filter=mod_mode)
    if not rows:
        st.info("No feedback submissions found for this filter yet.")
        return

    for row in rows:
        fid = int(row["id"])
        is_app = bool(row.get("approved"))
        badge = "APPROVED" if is_app else "PENDING"
        with st.container(border=True):
            c_txt, c_act1, c_act2 = st.columns([3.2, 0.9, 0.9])
            with c_txt:
                st.markdown(
                    f"**#{fid} · {badge}** · `{row.get('mode')}` · Verdict: `{row.get('verdict')}` · "
                    f"Rating: `{row.get('rating') or '-'}` · Reason: `{row.get('reason_tag') or '-'}`"
                )
                if row.get("review_text"):
                    st.write(row["review_text"])
            with c_act1:
                new_state = not is_app
                btn_lbl = "Hide" if is_app else "Approve"
                if st.button(btn_lbl, key=f"adm_tog_{fid}", width="stretch"):
                    if set_feedback_approved(fid, new_state):
                        get_cached_public_metrics.clear()
                        st.rerun()
            with c_act2:
                if st.button("Delete", key=f"adm_del_{fid}", width="stretch"):
                    if delete_feedback_row(fid):
                        get_cached_public_metrics.clear()
                        st.rerun()

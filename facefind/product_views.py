"""Post-results feedback bar, DPDP privacy notice, Public Product Impact & Case Study, and PIN-gated Admin view."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from facefind.analytics import (
    delete_feedback_row,
    fetch_admin_feedback,
    fetch_admin_table_csv,
    fetch_public_product_metrics,
    is_admin_configured,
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

MISS_REASONS = (
    "Side angle / stage drama",
    "Dark / colored lighting",
    "Crowd / far away",
    "Blurry selfie",
)
EDITION_OPTIONS = ("All Real Traffic", "Culrav '26", "Culrav '25", "Live Search")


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
          <b>🔒 Privacy &amp; DPDP Notice:</b> Selfies are processed strictly in memory (RAM) for facial matching and are immediately discarded—FaceFind never stores uploaded photos, raw faces, IP addresses, or facial embeddings. Only anonymous event counts (scores, latency, mode, device bucket) and optional comments you choose to submit are logged. To request deletion of a submitted review, contact {contact}.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_landing_proof_strip() -> None:
    """Show live aggregate proof ONLY once real non-demo searches pass PUBLIC_PROOF_MIN_SEARCHES."""
    metrics = get_cached_public_metrics(None)
    if not metrics.get("configured") or not metrics.get("reachable"):
        return

    real_searches = int(metrics.get("total_real_searches") or 0)
    if real_searches < PUBLIC_PROOF_MIN_SEARCHES:
        return

    match_rate = metrics.get("match_success_rate", 0.0)
    fb = metrics.get("feedback_summary") or {}
    avg_rating = fb.get("avg_rating")
    rating_txt = f" · ⭐ <b>{avg_rating}/5</b>" if avg_rating else ""

    st.markdown(
        f"""
        <div class="ff-proof-strip">
          <span>
            <span class="ff-proof-highlight">⚡ {real_searches:,}+ real student searches</span>
            · <b>{match_rate}%</b> found matches{rating_txt}
          </span>
          <span style="color:#94a3b8;font-size:0.78rem;">Open <b>📊 Product Impact</b> above for live funnel &amp; verified reviews</span>
        </div>
        """,
        unsafe_allow_html=True,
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
) -> None:
    """Render frictionless 1-tap feedback + share box strictly BELOW photo results."""
    st.divider()
    share_url = get_config_value("PUBLIC_APP_URL", DEFAULT_PUBLIC_APP_URL).rstrip("/") + "/?src=student_share"

    fb_col, share_col = st.columns([2.2, 1])

    with share_col:
        with st.container(border=True):
            st.markdown("##### 📲 Found your photos?")
            st.caption("Send this link to your fest crew—copy & tap once.")
            st.code(share_url, language=None)
            if st.button(
                "✨ Mark Link Shared",
                key=f"share_btn_{search_id}",
                width="stretch",
            ):
                track_event(
                    session_id=session_id,
                    search_id=search_id,
                    event_name="share_clicked",
                    mode=mode,
                    action_target="student_share",
                    utm_source=utm_source,
                    device_type=device_type,
                )
                st.success("Thanks for spreading the word!")

    with fb_col:
        submitted_ids: dict[str, str] = st.session_state.setdefault("submitted_feedback_ids", {})
        if search_id in submitted_ids:
            st.success(f"✅ {submitted_ids[search_id]}")
            render_privacy_notice()
            return

        with st.container(border=True):
            st.markdown("##### 🎯 Did FaceFind catch your shots?")
            verdict_key = f"fb_verdict_{search_id}"
            v1, v2, v3 = st.columns(3)
            with v1:
                if st.button("🎯 Nailed it", key=f"v_nailed_{search_id}", width="stretch"):
                    st.session_state[verdict_key] = "nailed_it"
            with v2:
                if st.button("🤏 Missed a few", key=f"v_few_{search_id}", width="stretch"):
                    st.session_state[verdict_key] = "missed_few"
            with v3:
                if st.button("❌ Didn't find me", key=f"v_miss_{search_id}", width="stretch"):
                    st.session_state[verdict_key] = "missed_all"

            chosen_verdict = st.session_state.get(verdict_key) or ("missed_all" if zero_match else None)
            if chosen_verdict:
                verdict_labels = {
                    "nailed_it": "🎯 Nailed it",
                    "missed_few": "🤏 Missed a few",
                    "missed_all": "❌ Didn't find me",
                }
                st.caption(f"Selected: **{verdict_labels[chosen_verdict]}**")

                reason_tag: str | None = None
                event_folder: str | None = None
                if chosen_verdict in ("missed_few", "missed_all"):
                    r1, r2 = st.columns(2)
                    with r1:
                        picked_reason = st.selectbox(
                            "What was tricky? (Optional)",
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

                rating_choice = st.radio(
                    "Quick rating (Optional)",
                    options=["Skip", "⭐ 5", "⭐ 4", "⭐ 3", "⭐ 2", "⭐ 1"],
                    horizontal=True,
                    index=0,
                    key=f"fb_rating_{search_id}",
                )
                rating_val = None if rating_choice == "Skip" else int(rating_choice.split()[-1])

                review_text = st.text_input(
                    f"1-line feedback (Optional, max {MAX_REVIEW_CHARS} chars)",
                    max_chars=MAX_REVIEW_CHARS,
                    placeholder="e.g., Caught my Natyamanch stage shot immediately!",
                    key=f"fb_text_{search_id}",
                )

                if st.button("Send Anonymous Feedback", type="primary", key=f"fb_submit_{search_id}"):
                    _, msg = submit_feedback(
                        session_id=session_id,
                        search_id=search_id,
                        mode=mode,
                        verdict=chosen_verdict,
                        reason_tag=reason_tag,
                        event_folder=event_folder,
                        rating=rating_val,
                        review_text=review_text,
                        utm_source=utm_source,
                        device_type=device_type,
                    )
                    submitted_ids[search_id] = msg
                    st.rerun()

    render_privacy_notice()


def _render_case_study_tab() -> None:
    st.markdown("### 📄 PM Case Study — FaceFind (Culrav '25 → '26)")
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
    """Render the public read-only Product Impact funnel + PM Case Study view."""
    st.markdown("### 📊 FaceFind Product Impact & Telemetry")
    st.caption(
        "Read-only aggregate funnel metrics (1-click Demo Sample Portrait runs excluded automatically)."
    )

    tab_funnel, tab_case = st.tabs(["📈 Live Funnel & Proof", "📄 PM Case Study"])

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
                "Public homepage social proof stays hidden until real traffic reaches 25+ searches—zero seeded or inflated numbers."
            )

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Searching Users", f"{int(metrics.get('real_searching_sessions') or 0):,}")
        k2.metric("Real Searches", f"{real_searches:,}")
        k3.metric("Search → Value %", f"{metrics.get('search_to_value_conversion_rate', 0.0)}%")
        k4.metric("Match Rate (≥1)", f"{metrics.get('match_success_rate', 0.0)}%")
        k5.metric("Median Latency", f"{metrics.get('median_search_ms', 0.0)} ms")

        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Zero-Match Rate", f"{metrics.get('zero_match_rate', 0.0)}%")
        g2.metric("Quality-Gate Pass", f"{metrics.get('quality_pass_rate', 0.0)}%")
        va = metrics.get("value_actions_breakdown") or {}
        g3.metric("ZIP / CSV / Drive", f"{va.get('zip', 0)} / {va.get('csv', 0)} / {va.get('drive_open', 0)}")
        fb = metrics.get("feedback_summary") or {}
        g4.metric("Avg Rating", f"{fb['avg_rating']} / 5" if fb.get("avg_rating") else "—")

        st.divider()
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
                  <div class="bento-kicker">✨ Find More Like This</div>
                  <div class="bento-title">{bi.get('boost_clicks', 0)} boosts triggered</div>
                  <div class="bento-copy">
                    Average extra stage shots recovered per boost: <b>+{bi.get('avg_extra_matches', 0)}</b>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()
        d1, d2 = st.columns(2)
        with d1:
            st.markdown("##### Dynamic Event Folder Activity")
            folders = metrics.get("event_folder_popularity") or []
            if folders:
                st.dataframe(pd.DataFrame(folders), width="stretch", hide_index=True)
            else:
                st.caption("No event folder search activity logged for this filter yet.")

            st.markdown("##### Device Split")
            devices = metrics.get("device_breakdown") or []
            if devices:
                st.dataframe(pd.DataFrame(devices), width="stretch", hide_index=True)
            else:
                st.caption("No session device data yet.")

        with d2:
            st.markdown("##### Zero-Match & Missed-Shot Reasons")
            reasons = metrics.get("zero_match_reasons") or []
            if reasons:
                st.dataframe(pd.DataFrame(reasons), width="stretch", hide_index=True)
            else:
                st.caption("No miss-reason feedback submitted yet.")

            st.markdown("##### Acquisition Sources (`?src=`)")
            utms = metrics.get("utm_breakdown") or []
            if utms:
                st.dataframe(pd.DataFrame(utms), width="stretch", hide_index=True)
            else:
                st.caption("No UTM session data yet.")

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


def render_admin_moderation_page() -> None:
    """PIN-gated admin portal (`?admin=1`) for review moderation and resume CSV export."""
    st.markdown("### 🔐 FaceFind Admin & Analytics Moderation")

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
                "⬇️ Download events.csv",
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
                "⬇️ Download feedback.csv",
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
        badge = "✅ APPROVED" if is_app else "⏳ PENDING"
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

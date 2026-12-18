"""Lean, privacy-safe Supabase REST telemetry & moderation helpers using only `requests`."""

from __future__ import annotations

import hmac
import json
import re
import threading
import uuid
from typing import Any, Mapping, Sequence

import requests

from facefind.config import MAX_REVIEW_CHARS, get_config_value

ALLOWED_EVENT_NAMES = frozenset(
    {
        "session_started",
        "selfie_checked",
        "search_completed",
        "match_boosted",
        "value_action",
        "share_clicked",
        "feedback_submitted",
    }
)
ALLOWED_VERDICTS = frozenset({"nailed_it", "missed_few", "missed_all"})
BOT_UA_TOKENS = (
    "bot",
    "crawl",
    "spider",
    "slurp",
    "headlesschrome",
    "curl/",
    "wget/",
    "python-requests",
    "python-urllib",
    "httpx",
    "uptimerobot",
    "pingdom",
    "lighthouse",
    "facebookexternalhit",
    "whatsapp",
    "telegrambot",
    "discordbot",
    "preview",
)
MOBILE_UA_TOKENS = ("mobi", "android", "iphone", "ipad", "ipod", "windows phone")

_SHARED_HTTP_SESSION: requests.Session | None = None
_SESSION_LOCK = threading.Lock()


def _get_http_session() -> requests.Session:
    global _SHARED_HTTP_SESSION
    if _SHARED_HTTP_SESSION is None:
        with _SESSION_LOCK:
            if _SHARED_HTTP_SESSION is None:
                _SHARED_HTTP_SESSION = requests.Session()
    return _SHARED_HTTP_SESSION


def get_supabase_config(require_service_role: bool = False) -> tuple[str, str] | None:
    """Return `(supabase_url, api_key)` from env or Streamlit secrets, else `None`."""
    url = get_config_value("SUPABASE_URL").rstrip("/")
    key_name = "SUPABASE_SERVICE_ROLE_KEY" if require_service_role else "SUPABASE_ANON_KEY"
    api_key = get_config_value(key_name)
    if not url or not api_key:
        return None
    return url, api_key


def is_telemetry_enabled() -> bool:
    """True when public Supabase insert URL + anon key are configured."""
    return get_supabase_config(require_service_role=False) is not None


def is_admin_configured() -> bool:
    """True when both ANALYTICS_PIN and SUPABASE_SERVICE_ROLE_KEY are set."""
    return bool(get_config_value("ANALYTICS_PIN")) and (
        get_supabase_config(require_service_role=True) is not None
    )


def verify_admin_pin(entered_pin: str) -> bool:
    """Constant-time PIN comparison against ANALYTICS_PIN."""
    expected = get_config_value("ANALYTICS_PIN")
    if not expected or not entered_pin:
        return False
    return hmac.compare_digest(str(entered_pin).strip(), expected)


def sanitize_utm_source(raw: Any) -> str | None:
    """Normalize acquisition UTM tags (`?src=` / `?utm_source=`) cleanly."""
    if not raw:
        return None
    cleaned = re.sub(r"[^a-z0-9_-]+", "_", str(raw).strip().lower()).strip("_")
    return cleaned[:48] if cleaned else None


def sanitize_review_text(raw: Any, max_chars: int = MAX_REVIEW_CHARS) -> str | None:
    """Strip control characters & cap feedback comments without keeping raw HTML."""
    if not raw:
        return None
    cleaned = re.sub(r"[\x00-\x1f\x7f<>]+", " ", str(raw))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return None
    return cleaned[:max_chars]


def detect_device_and_bot(headers: Mapping[str, Any] | None) -> tuple[str, bool]:
    """Derive ('mobile'|'desktop'|'unknown', is_bot) in RAM without storing headers/IPs."""
    if not headers:
        return "unknown", False

    lowered = {str(k).lower(): str(v) for k, v in headers.items()}
    ua = lowered.get("user-agent", "").lower()
    sec_mobile = lowered.get("sec-ch-ua-mobile", "").strip()

    is_bot = any(tok in ua for tok in BOT_UA_TOKENS)
    if sec_mobile == "?1" or any(tok in ua for tok in MOBILE_UA_TOKENS):
        return "mobile", is_bot
    if ua:
        return "desktop", is_bot
    return "unknown", is_bot


def new_session_id() -> str:
    """Generate a random per-session anonymous UUID with no device fingerprint."""
    return uuid.uuid4().hex


def _clean_short_str(val: Any, max_len: int = 80) -> str | None:
    if val is None:
        return None
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", str(val)).strip()
    return text[:max_len] if text else None


def sanitize_event_payload(
    *,
    session_id: str,
    event_name: str,
    search_id: str | None = None,
    mode: str | None = None,
    is_sample_demo: bool = False,
    preset: str | None = None,
    probe_count: int | None = None,
    threshold: float | None = None,
    matches_count: int | None = None,
    top_score: float | None = None,
    matched_folders: Sequence[str] | None = None,
    zero_match: bool | None = None,
    search_ms: float | None = None,
    boost_used: bool = False,
    action_target: str | None = None,
    utm_source: str | None = None,
    device_type: str = "unknown",
) -> dict[str, Any]:
    """Strictly construct a zero-PII event payload matching `public.events`."""
    if event_name not in ALLOWED_EVENT_NAMES:
        raise ValueError(f"Unsupported event_name: {event_name}")

    safe_device = device_type if device_type in ("mobile", "desktop", "unknown") else "unknown"
    clean_folders = [
        f
        for f in (_clean_short_str(item, max_len=64) for item in (matched_folders or []))
        if f is not None
    ][:25]

    payload: dict[str, Any] = {
        "session_id": _clean_short_str(session_id, 64) or new_session_id(),
        "search_id": _clean_short_str(search_id, 64),
        "event_name": event_name,
        "mode": _clean_short_str(mode, 48),
        "is_sample_demo": bool(is_sample_demo),
        "preset": _clean_short_str(preset, 64),
        "probe_count": int(probe_count) if probe_count is not None else None,
        "threshold": round(float(threshold), 3) if threshold is not None else None,
        "matches_count": int(matches_count) if matches_count is not None else None,
        "top_score": round(float(top_score), 1) if top_score is not None else None,
        "matched_folders": clean_folders,
        "zero_match": bool(zero_match) if zero_match is not None else None,
        "search_ms": round(float(search_ms), 2) if search_ms is not None else None,
        "boost_used": bool(boost_used),
        "action_target": _clean_short_str(action_target, 64),
        "utm_source": sanitize_utm_source(utm_source),
        "device_type": safe_device,
    }
    return payload


def sanitize_feedback_payload(
    *,
    session_id: str,
    search_id: str,
    mode: str | None,
    verdict: str,
    reason_tag: str | None = None,
    event_folder: str | None = None,
    rating: int | None = None,
    review_text: str | None = None,
) -> dict[str, Any]:
    """Strictly construct a zero-PII review payload defaulting `approved=False`."""
    if verdict not in ALLOWED_VERDICTS:
        raise ValueError(f"Unsupported verdict: {verdict}")

    safe_rating: int | None = None
    if rating is not None:
        r_int = int(rating)
        if 1 <= r_int <= 5:
            safe_rating = r_int

    return {
        "session_id": _clean_short_str(session_id, 64) or new_session_id(),
        "search_id": _clean_short_str(search_id, 64) or "default",
        "mode": _clean_short_str(mode, 48),
        "verdict": verdict,
        "reason_tag": _clean_short_str(reason_tag, 80),
        "event_folder": _clean_short_str(event_folder, 64),
        "rating": safe_rating,
        "review_text": sanitize_review_text(review_text),
        "approved": False,
    }


def _supabase_headers(api_key: str, *, prefer: str | None = None, accept: str | None = None) -> dict[str, str]:
    headers = {
        "apikey": api_key,
        "Content-Type": "application/json",
    }
    # Only legacy JWT keys (eyJ...) should be passed as Bearer tokens;
    # modern Supabase sb_publishable_/sb_secret_ keys fail with 401 if sent in Authorization.
    if api_key.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {api_key}"
    if prefer:
        headers["Prefer"] = prefer
    if accept:
        headers["Accept"] = accept
    return headers


def _post_event_worker(url: str, api_key: str, payload: dict[str, Any]) -> None:
    try:
        _get_http_session().post(
            f"{url}/rest/v1/events",
            headers=_supabase_headers(api_key, prefer="return=minimal"),
            json=payload,
            timeout=1.5,
        )
    except Exception:
        pass


def track_event(*, sync: bool = False, **kwargs: Any) -> bool:
    """Validate and dispatch a telemetry event in a non-blocking daemon thread."""
    cfg = get_supabase_config(require_service_role=False)
    if cfg is None:
        return False

    payload = sanitize_event_payload(**kwargs)
    url, anon_key = cfg
    if sync:
        _post_event_worker(url, anon_key, payload)
        return True

    t = threading.Thread(
        target=_post_event_worker,
        args=(url, anon_key, payload),
        daemon=True,
    )
    t.start()
    return True


def submit_feedback(
    *,
    session_id: str,
    search_id: str,
    mode: str | None,
    verdict: str,
    reason_tag: str | None = None,
    event_folder: str | None = None,
    rating: int | None = None,
    review_text: str | None = None,
    utm_source: str | None = None,
    device_type: str = "unknown",
) -> tuple[bool, str]:
    """Persist student feedback (with approved=False) and emit feedback_submitted event."""
    payload = sanitize_feedback_payload(
        session_id=session_id,
        search_id=search_id,
        mode=mode,
        verdict=verdict,
        reason_tag=reason_tag,
        event_folder=event_folder,
        rating=rating,
        review_text=review_text,
    )

    cfg = get_supabase_config(require_service_role=False)
    if cfg is None:
        return False, "Feedback noted for this session (configure Supabase secrets to persist across restarts)."

    url, anon_key = cfg
    try:
        resp = _get_http_session().post(
            f"{url}/rest/v1/feedback",
            headers=_supabase_headers(anon_key, prefer="return=minimal"),
            json=payload,
            timeout=3.0,
        )
        if resp.status_code in (200, 201, 204):
            track_event(
                session_id=session_id,
                search_id=search_id,
                event_name="feedback_submitted",
                mode=mode,
                action_target=verdict,
                utm_source=utm_source,
                device_type=device_type,
            )
            return True, "Thank you! Your feedback has been saved."
        if resp.status_code == 409:
            return True, "Feedback already recorded for this search."
        return False, f"Could not save feedback right now (HTTP {resp.status_code})."
    except Exception:
        return False, "Could not reach analytics backend right now — photos & search stay unaffected."


def empty_public_metrics(
    target_mode: str | None = None,
    *,
    configured: bool = False,
    reachable: bool = False,
) -> dict[str, Any]:
    """Baseline zeroed metrics payload returned cleanly when backend is offline or unset."""
    return {
        "configured": configured,
        "reachable": reachable,
        "target_mode": target_mode or "All Real Traffic",
        "total_sessions": 0,
        "real_searching_sessions": 0,
        "total_real_searches": 0,
        "match_success_rate": 0.0,
        "zero_match_rate": 0.0,
        "median_search_ms": 0.0,
        "search_to_value_conversion_rate": 0.0,
        "quality_pass_rate": 0.0,
        "quality_checks_total": 0,
        "value_actions_breakdown": {"zip": 0, "csv": 0, "drive_open": 0, "share": 0},
        "boost_impact": {"boost_clicks": 0, "avg_extra_matches": 0.0},
        "multi_angle_lift": {
            "single_angle": {"searches": 0, "avg_matches": 0.0, "zero_match_rate": 0.0},
            "multi_angle": {"searches": 0, "avg_matches": 0.0, "zero_match_rate": 0.0},
        },
        "event_folder_popularity": [],
        "zero_match_reasons": [],
        "device_breakdown": [],
        "utm_breakdown": [],
        "mode_breakdown": [],
        "preset_breakdown": [],
        "daily_trend": [],
        "similarity_buckets": [],
        "peak_similarity_summary": {"max_score": 0.0, "avg_score": 0.0, "matched_searches": 0},
        "top_match_highlights": [],
        "funnel_counts": {
            "visited_sessions": 0,
            "searching_sessions": 0,
            "matched_sessions": 0,
            "value_sessions": 0,
        },
        "feedback_summary": {
            "total_count": 0,
            "avg_rating": None,
            "nailed_it_pct": 0.0,
            "missed_few_pct": 0.0,
            "missed_all_pct": 0.0,
        },
        "approved_reviews": [],
    }


def fetch_public_product_metrics(target_mode: str | None = None) -> dict[str, Any]:
    """Read aggregated non-PII KPIs from Postgres `get_public_product_metrics` RPC."""
    cfg = get_supabase_config(require_service_role=False)
    if cfg is None:
        return empty_public_metrics(target_mode, configured=False, reachable=False)

    url, anon_key = cfg
    try:
        resp = _get_http_session().post(
            f"{url}/rest/v1/rpc/get_public_product_metrics",
            headers=_supabase_headers(anon_key),
            json={"target_mode": target_mode},
            timeout=3.5,
        )
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, dict):
                merged = empty_public_metrics(target_mode, configured=True, reachable=True)
                merged.update(data)
                return merged
    except Exception:
        pass
    return empty_public_metrics(target_mode, configured=True, reachable=False)


def fetch_admin_feedback(limit: int = 120, mode_filter: str | None = None) -> list[dict[str, Any]]:
    """Admin-only fetch of raw feedback rows using SUPABASE_SERVICE_ROLE_KEY."""
    cfg = get_supabase_config(require_service_role=True)
    if cfg is None:
        return []
    url, service_key = cfg
    params: dict[str, str] = {
        "select": "id,created_at,session_id,search_id,mode,verdict,reason_tag,event_folder,rating,review_text,approved",
        "order": "created_at.desc",
        "limit": str(max(1, min(500, int(limit)))),
    }
    if mode_filter and mode_filter != "All":
        params["mode"] = f"eq.{mode_filter}"
    try:
        resp = _get_http_session().get(
            f"{url}/rest/v1/feedback",
            headers=_supabase_headers(service_key),
            params=params,
            timeout=4.0,
        )
        if resp.status_code == 200 and isinstance(resp.json(), list):
            return resp.json()
    except Exception:
        pass
    return []


def set_feedback_approved(feedback_id: int, approved: bool) -> bool:
    """Admin-only approve/hide toggle for student reviews."""
    cfg = get_supabase_config(require_service_role=True)
    if cfg is None:
        return False
    url, service_key = cfg
    try:
        resp = _get_http_session().patch(
            f"{url}/rest/v1/feedback",
            headers=_supabase_headers(service_key, prefer="return=minimal"),
            params={"id": f"eq.{int(feedback_id)}"},
            json={"approved": bool(approved)},
            timeout=3.5,
        )
        return resp.status_code in (200, 204)
    except Exception:
        return False


def delete_feedback_row(feedback_id: int) -> bool:
    """Admin-only hard delete for privacy/removal requests."""
    cfg = get_supabase_config(require_service_role=True)
    if cfg is None:
        return False
    url, service_key = cfg
    try:
        resp = _get_http_session().delete(
            f"{url}/rest/v1/feedback",
            headers=_supabase_headers(service_key, prefer="return=minimal"),
            params={"id": f"eq.{int(feedback_id)}"},
            timeout=3.5,
        )
        return resp.status_code in (200, 204)
    except Exception:
        return False


def fetch_admin_table_csv(table_name: str, limit: int = 5000) -> bytes | None:
    """Download raw `events` or `feedback` CSV via service role for PM case-study export."""
    if table_name not in ("events", "feedback"):
        raise ValueError("Only 'events' or 'feedback' tables are exportable.")
    cfg = get_supabase_config(require_service_role=True)
    if cfg is None:
        return None
    url, service_key = cfg
    try:
        resp = _get_http_session().get(
            f"{url}/rest/v1/{table_name}",
            headers=_supabase_headers(service_key, accept="text/csv"),
            params={"select": "*", "order": "created_at.desc", "limit": str(int(limit))},
            timeout=6.0,
        )
        if resp.status_code == 200:
            return resp.content
    except Exception:
        pass
    return None


def build_drive_click_tracker_html(
    *,
    session_id: str,
    mode: str,
    search_id: str | None = None,
    utm_source: str | None = None,
    device_type: str = "unknown",
    drive_url: str = "",
) -> str:
    """Return `<script>` markup attaching a `keepalive: true` click tracker onto Drive links."""
    cfg = get_supabase_config(require_service_role=False)
    if cfg is None or not drive_url:
        return ""

    url, anon_key = cfg
    ctx = {
        "endpoint": f"{url}/rest/v1/events",
        "apikey": anon_key,
        "isJwt": anon_key.startswith("eyJ"),
        "driveUrl": drive_url,
        "basePayload": sanitize_event_payload(
            session_id=session_id,
            search_id=search_id,
            event_name="value_action",
            mode=mode,
            is_sample_demo=False,
            action_target="drive_open",
            utm_source=utm_source,
            device_type=device_type,
        ),
    }
    ctx_json = json.dumps(ctx).replace("</", "<\\/")
    return f"""
<div class="ff-drive-hook" style="display:none;height:0;overflow:hidden;"></div>
<script>
(function () {{
  try {{
    window.__ffDriveCtx = {ctx_json};
    if (window.__ffDriveListenerAttached) return;
    window.__ffDriveListenerAttached = true;

    document.addEventListener("click", function (ev) {{
      const target = ev.target && ev.target.closest ? ev.target.closest('a[data-testid="stLinkButton"], [data-testid="stLinkButton"] a') : null;
      if (!target) return;
      const ctx = window.__ffDriveCtx;
      if (!ctx || !ctx.endpoint || !ctx.apikey) return;
      const href = target.getAttribute("href") || "";
      const txt = (target.textContent || "").toLowerCase();
      if ((ctx.driveUrl && href === ctx.driveUrl) || txt.includes("drive")) {{
        try {{
          const reqHeaders = {{
            "Content-Type": "application/json",
            "apikey": ctx.apikey,
            "Prefer": "return=minimal"
          }};
          if (ctx.isJwt) {{
            reqHeaders["Authorization"] = "Bearer " + ctx.apikey;
          }}
          fetch(ctx.endpoint, {{
            method: "POST",
            keepalive: true,
            headers: reqHeaders,
            body: JSON.stringify(ctx.basePayload)
          }}).catch(function () {{}});
        }} catch (_) {{}}
      }}
    }}, true);
  }} catch (_) {{}}
}})();
</script>
"""

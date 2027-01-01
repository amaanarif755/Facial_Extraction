import type {
  AdminFeedbackRow,
  AppConfig,
  HealthResponse,
  PublicMetrics,
  SearchResponse,
  SelfieQualityReport,
} from "./types";

export function getApiBaseUrl(): string {
  const raw = process.env.NEXT_PUBLIC_API_URL || "";
  return raw.replace(/\/+$/, "");
}

export function getDefaultAppConfig(): AppConfig {
  return {
    modes: [
      { id: "Culrav '25", label: "Culrav '25", ready: true, has_thumbnails: true, drive_url: "" },
      { id: "Culrav '26", label: "Culrav '26", ready: false, has_thumbnails: false, drive_url: "" },
    ],
    presets: {
      "Strict (Closest Matches Only)": 0.55,
      "Balanced (Recommended)": 0.66,
      "Wide Search (Stage / Drama / Low-Light)": 0.72,
    },
    min_threshold: 0.4,
    max_threshold: 0.78,
    default_max_results: 40,
    public_proof_min_searches: 5,
    public_app_url: process.env.NEXT_PUBLIC_PUBLIC_APP_URL || "https://facefind-amaan.vercel.app",
    privacy_contact: "the project maintainer via GitHub Issues (amaanarif755/Facial_Extraction)",
    admin_configured: false,
  };
}

export function getEmptyMetrics(targetMode = "All Real Traffic"): PublicMetrics {
  return {
    configured: false,
    reachable: false,
    target_mode: targetMode,
    total_sessions: 0,
    real_searching_sessions: 0,
    total_real_searches: 0,
    match_success_rate: 0,
    zero_match_rate: 0,
    median_search_ms: 0,
    search_to_value_conversion_rate: 0,
    quality_pass_rate: 0,
    quality_checks_total: 0,
    value_actions_breakdown: { zip: 0, csv: 0, drive_open: 0, share: 0 },
    boost_impact: { boost_clicks: 0, avg_extra_matches: 0 },
    multi_angle_lift: {
      single_angle: { searches: 0, avg_matches: 0, zero_match_rate: 0 },
      multi_angle: { searches: 0, avg_matches: 0, zero_match_rate: 0 },
    },
    event_folder_popularity: [],
    zero_match_reasons: [],
    device_breakdown: [],
    utm_breakdown: [],
    preset_breakdown: [],
    daily_trend: [],
    similarity_buckets: [],
    peak_similarity_summary: { max_score: 0, avg_score: 0, matched_searches: 0 },
    top_match_highlights: [],
    funnel_counts: { visited_sessions: 0, searching_sessions: 0, matched_sessions: 0, value_sessions: 0 },
    feedback_summary: { total_count: 0, avg_rating: null, nailed_it_pct: 0, missed_few_pct: 0, missed_all_pct: 0 },
    approved_reviews: [],
  };
}

async function parseError(resp: Response): Promise<string> {
  try {
    const data = await resp.json();
    if (data && typeof data.detail === "string") return data.detail;
  } catch {
    // ignore
  }
  return `Request failed (HTTP ${resp.status})`;
}

export async function fetchHealth(): Promise<HealthResponse | null> {
  const base = getApiBaseUrl();
  if (!base) return null;
  try {
    const resp = await fetch(`${base}/health`, { cache: "no-store" });
    if (!resp.ok) return null;
    return (await resp.json()) as HealthResponse;
  } catch {
    return null;
  }
}

export async function fetchConfig(): Promise<AppConfig | null> {
  const base = getApiBaseUrl();
  if (!base) return null;
  try {
    const resp = await fetch(`${base}/api/config`, { cache: "no-store" });
    if (!resp.ok) return null;
    return (await resp.json()) as AppConfig;
  } catch {
    return null;
  }
}

export function logEvent(payload: {
  session_id: string;
  event_name: string;
  search_id?: string | null;
  mode?: string | null;
  action_target?: string | null;
  utm_source?: string | null;
}): void {
  const base = getApiBaseUrl();
  if (!base) return;
  fetch(`${base}/api/event`, {
    method: "POST",
    keepalive: true,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }).catch(() => {});
}

export async function checkSelfieQuality(
  blob: Blob,
  filename: string,
  mode: string,
  sessionId: string,
  utmSource: string | null
): Promise<SelfieQualityReport | null> {
  const base = getApiBaseUrl();
  if (!base) return null;
  const fd = new FormData();
  fd.append("file", blob, filename);
  fd.append("mode", mode);
  fd.append("session_id", sessionId);
  fd.append("utm_source", utmSource || "");
  try {
    const resp = await fetch(`${base}/api/check-selfie`, { method: "POST", body: fd });
    if (!resp.ok) return null;
    return (await resp.json()) as SelfieQualityReport;
  } catch {
    return null;
  }
}

export async function searchPhotosApi(params: {
  files: Array<{ blob: Blob; name: string }>;
  mode: string;
  threshold: number;
  preset: string;
  sessionId: string;
  utmSource: string | null;
}): Promise<SearchResponse> {
  const base = getApiBaseUrl();
  if (!base) {
    throw new Error("Python ML API URL is not configured yet (set NEXT_PUBLIC_API_URL in Vercel).");
  }
  const fd = new FormData();
  params.files.forEach((f) => fd.append("files", f.blob, f.name));
  fd.append("mode", params.mode);
  fd.append("threshold", String(params.threshold));
  fd.append("preset", params.preset);
  fd.append("session_id", params.sessionId);
  fd.append("utm_source", params.utmSource || "");

  const resp = await fetch(`${base}/api/search`, { method: "POST", body: fd });
  if (!resp.ok) {
    throw new Error(await parseError(resp));
  }
  return (await resp.json()) as SearchResponse;
}

export async function boostSearchApi(params: {
  mode: string;
  threshold: number;
  selfieVectors: number[][];
  confirmedVectorIdx: number;
  sessionId: string;
  searchId: string;
  utmSource: string | null;
}): Promise<SearchResponse> {
  const base = getApiBaseUrl();
  if (!base) throw new Error("Python ML API URL is not configured.");
  const resp = await fetch(`${base}/api/boost`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      mode: params.mode,
      threshold: params.threshold,
      selfie_vectors: params.selfieVectors,
      confirmed_vector_idx: params.confirmedVectorIdx,
      session_id: params.sessionId,
      search_id: params.searchId,
      utm_source: params.utmSource,
    }),
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return (await resp.json()) as SearchResponse;
}

export async function downloadZipApi(mode: string, paths: string[]): Promise<Blob> {
  const base = getApiBaseUrl();
  if (!base) throw new Error("Python ML API URL is not configured.");
  const resp = await fetch(`${base}/api/zip`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode, paths }),
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return await resp.blob();
}

export async function fetchMetrics(targetMode: string | null): Promise<PublicMetrics> {
  const base = getApiBaseUrl();
  if (!base) return getEmptyMetrics(targetMode || "All Real Traffic");
  try {
    const qs = targetMode ? `?target_mode=${encodeURIComponent(targetMode)}` : "";
    const resp = await fetch(`${base}/api/metrics${qs}`, { cache: "no-store" });
    if (!resp.ok) return getEmptyMetrics(targetMode || "All Real Traffic");
    return (await resp.json()) as PublicMetrics;
  } catch {
    return getEmptyMetrics(targetMode || "All Real Traffic");
  }
}

export async function submitFeedbackApi(payload: {
  session_id: string;
  search_id: string;
  mode: string;
  verdict: string;
  reason_tag: string | null;
  event_folder: string | null;
  rating: number;
  review_text: string | null;
  utm_source: string | null;
}): Promise<{ ok: boolean; message: string }> {
  const base = getApiBaseUrl();
  if (!base) {
    return { ok: false, message: "Saved locally for this session (API URL not configured)." };
  }
  try {
    const resp = await fetch(`${base}/api/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) return { ok: false, message: await parseError(resp) };
    return (await resp.json()) as { ok: boolean; message: string };
  } catch {
    return { ok: false, message: "Saved locally — analytics backend temporarily unreachable." };
  }
}

export async function adminVerifyApi(pin: string): Promise<boolean> {
  const base = getApiBaseUrl();
  if (!base) throw new Error("Python ML API URL is not configured.");
  const resp = await fetch(`${base}/api/admin/verify`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ pin }),
  });
  return resp.ok;
}

export async function adminFetchFeedbackApi(pin: string, mode?: string): Promise<AdminFeedbackRow[]> {
  const base = getApiBaseUrl();
  const qs = mode && mode !== "All" ? `?mode=${encodeURIComponent(mode)}` : "";
  const resp = await fetch(`${base}/api/admin/feedback${qs}`, {
    headers: { "X-Admin-Pin": pin },
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  const data = await resp.json();
  return (data.rows || []) as AdminFeedbackRow[];
}

export async function adminSetApprovedApi(pin: string, rowId: number, approved: boolean): Promise<boolean> {
  const base = getApiBaseUrl();
  const resp = await fetch(`${base}/api/admin/feedback/${rowId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json", "X-Admin-Pin": pin },
    body: JSON.stringify({ approved }),
  });
  return resp.ok;
}

export async function adminDeleteFeedbackApi(pin: string, rowId: number): Promise<boolean> {
  const base = getApiBaseUrl();
  const resp = await fetch(`${base}/api/admin/feedback/${rowId}`, {
    method: "DELETE",
    headers: { "X-Admin-Pin": pin },
  });
  return resp.ok;
}

export async function adminExportCsvApi(pin: string, table: "events" | "feedback"): Promise<string> {
  const base = getApiBaseUrl();
  const resp = await fetch(`${base}/api/admin/export/${table}`, {
    headers: { "X-Admin-Pin": pin },
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return await resp.text();
}

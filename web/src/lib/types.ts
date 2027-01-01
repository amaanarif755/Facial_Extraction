export type ViewMode = "search" | "impact" | "changelog" | "admin";
export type FestEdition = "Culrav '25" | "Culrav '26";

export interface ModeConfig {
  id: FestEdition;
  label: string;
  ready: boolean;
  has_thumbnails: boolean;
  drive_url: string;
}

export interface AppConfig {
  modes: ModeConfig[];
  presets: Record<string, number>;
  min_threshold: number;
  max_threshold: number;
  default_max_results: number;
  public_proof_min_searches: number;
  public_app_url: string;
  privacy_contact: string;
  admin_configured: boolean;
}

export interface HealthResponse {
  ok: boolean;
  engine: string;
  modes: Record<string, { ready: boolean }>;
  telemetry_enabled: boolean;
  admin_configured: boolean;
}

export interface SelfieQualityReport {
  ok: boolean;
  warnings: string[];
  message: string;
}

export interface BBoxPct {
  left: number;
  top: number;
  width: number;
  height: number;
}

export interface MatchItem {
  path: string;
  folder: string;
  file_name: string;
  distance: number;
  score_percent: number;
  tier: "best" | "possible";
  bbox: number[] | null;
  bbox_pct: BBoxPct | null;
  vector_idx: number | null;
  preview_b64: string | null;
  zoom_b64: string | null;
}

export interface SearchResponse {
  search_id: string;
  session_id: string;
  mode: string;
  threshold: number;
  vectors_total: number;
  search_ms: number;
  folder_options: string[];
  matches: MatchItem[];
  selfie_vectors: number[][];
}

export interface PublicMetrics {
  configured: boolean;
  reachable: boolean;
  target_mode: string;
  total_sessions: number;
  real_searching_sessions: number;
  total_real_searches: number;
  match_success_rate: number;
  zero_match_rate: number;
  median_search_ms: number;
  search_to_value_conversion_rate: number;
  quality_pass_rate: number;
  quality_checks_total: number;
  value_actions_breakdown: { zip: number; csv: number; drive_open: number; share: number };
  boost_impact: { boost_clicks: number; avg_extra_matches: number };
  multi_angle_lift: {
    single_angle: { searches: number; avg_matches: number; zero_match_rate: number };
    multi_angle: { searches: number; avg_matches: number; zero_match_rate: number };
  };
  event_folder_popularity: Array<{ folder_name: string; hits: number }>;
  zero_match_reasons: Array<{ reason_tag: string; count: number }>;
  device_breakdown: Array<{ device_type: string; sessions: number }>;
  utm_breakdown: Array<{ utm_source: string; sessions: number }>;
  preset_breakdown: Array<{ preset: string; searches: number }>;
  daily_trend: Array<{ day: string; searches: number }>;
  similarity_buckets: Array<{ bucket_label: string; searches: number }>;
  peak_similarity_summary: { max_score: number; avg_score: number; matched_searches: number };
  top_match_highlights: Array<{
    created_at?: string;
    mode?: string;
    top_event?: string;
    probe_count?: number;
    matches_count?: number;
    top_score?: number;
    search_ms?: number;
  }>;
  funnel_counts: {
    visited_sessions: number;
    searching_sessions: number;
    matched_sessions: number;
    value_sessions: number;
  };
  feedback_summary: {
    total_count: number;
    avg_rating: number | null;
    nailed_it_pct: number;
    missed_few_pct: number;
    missed_all_pct: number;
  };
  approved_reviews: Array<{
    mode?: string;
    event_folder?: string | null;
    rating?: number | null;
    review_text?: string;
  }>;
}

export interface AdminFeedbackRow {
  id: number;
  created_at: string;
  session_id: string;
  search_id: string;
  mode: string | null;
  verdict: string;
  reason_tag: string | null;
  event_folder: string | null;
  rating: number | null;
  review_text: string | null;
  approved: boolean;
}

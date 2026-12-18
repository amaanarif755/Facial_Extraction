-- FaceFind Product Telemetry & Review Schema for Supabase (PostgreSQL)
-- Safe to run repeatedly in Supabase SQL Editor.

CREATE TABLE IF NOT EXISTS public.events (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    session_id TEXT NOT NULL,
    search_id TEXT,
    event_name TEXT NOT NULL CHECK (
        event_name IN (
            'session_started',
            'selfie_checked',
            'search_completed',
            'match_boosted',
            'value_action',
            'share_clicked',
            'feedback_submitted'
        )
    ),
    mode TEXT,
    is_sample_demo BOOLEAN NOT NULL DEFAULT FALSE,
    preset TEXT,
    probe_count INTEGER,
    threshold REAL,
    matches_count INTEGER,
    top_score REAL,
    matched_folders TEXT[] NOT NULL DEFAULT '{}'::TEXT[],
    zero_match BOOLEAN,
    search_ms REAL,
    boost_used BOOLEAN NOT NULL DEFAULT FALSE,
    action_target TEXT,
    utm_source TEXT,
    device_type TEXT NOT NULL DEFAULT 'unknown' CHECK (
        device_type IN ('mobile', 'desktop', 'unknown')
    )
);

CREATE INDEX IF NOT EXISTS idx_events_created_at
    ON public.events (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_events_funnel_mode
    ON public.events (event_name, mode, is_sample_demo);

CREATE INDEX IF NOT EXISTS idx_events_session_id
    ON public.events (session_id);

CREATE TABLE IF NOT EXISTS public.feedback (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    session_id TEXT NOT NULL,
    search_id TEXT NOT NULL,
    mode TEXT,
    verdict TEXT NOT NULL CHECK (
        verdict IN ('nailed_it', 'missed_few', 'missed_all')
    ),
    reason_tag TEXT,
    event_folder TEXT,
    rating SMALLINT CHECK (rating IS NULL OR (rating BETWEEN 1 AND 5)),
    review_text TEXT CHECK (review_text IS NULL OR char_length(review_text) <= 200),
    approved BOOLEAN NOT NULL DEFAULT FALSE,
    CONSTRAINT uq_feedback_session_search UNIQUE (session_id, search_id)
);

CREATE INDEX IF NOT EXISTS idx_feedback_created_at
    ON public.feedback (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_feedback_approved_mode
    ON public.feedback (approved, mode, created_at DESC);

-- Strict Row-Level Security: anonymous clients may ONLY insert telemetry/feedback.
-- Direct SELECT / UPDATE / DELETE are denied for anon & authenticated roles.
ALTER TABLE public.events ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.feedback ENABLE ROW LEVEL SECURITY;

REVOKE ALL ON TABLE public.events FROM anon, authenticated;
REVOKE ALL ON TABLE public.feedback FROM anon, authenticated;
GRANT INSERT ON TABLE public.events TO anon, authenticated;
GRANT INSERT ON TABLE public.feedback TO anon, authenticated;
GRANT USAGE, SELECT ON SEQUENCE public.events_id_seq TO anon, authenticated;
GRANT USAGE, SELECT ON SEQUENCE public.feedback_id_seq TO anon, authenticated;

DROP POLICY IF EXISTS "Allow anon insert events" ON public.events;
CREATE POLICY "Allow anon insert events"
    ON public.events
    FOR INSERT
    TO anon, authenticated
    WITH CHECK (true);

DROP POLICY IF EXISTS "Allow anon insert feedback" ON public.feedback;
CREATE POLICY "Allow anon insert feedback"
    ON public.feedback
    FOR INSERT
    TO anon, authenticated
    WITH CHECK (approved = FALSE);

-- Aggregated read-only RPC exposed to the Public Product Impact dashboard.
-- Never exposes raw table rows, unapproved comments, or user identifiers.
CREATE OR REPLACE FUNCTION public.get_public_product_metrics(target_mode TEXT DEFAULT NULL)
RETURNS JSONB
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
    v_mode TEXT := NULLIF(BTRIM(target_mode), '');
    v_total_sessions BIGINT := 0;
    v_real_searching_sessions BIGINT := 0;
    v_matched_sessions BIGINT := 0;
    v_real_searches BIGINT := 0;
    v_zero_matches BIGINT := 0;
    v_median_ms NUMERIC := 0;
    v_value_sessions BIGINT := 0;
    v_quality_total BIGINT := 0;
    v_quality_passed BIGINT := 0;
    v_boost_clicks BIGINT := 0;
    v_avg_boost_extra NUMERIC := 0;
    v_single_n BIGINT := 0;
    v_single_avg NUMERIC := 0;
    v_single_zero_pct NUMERIC := 0;
    v_multi_n BIGINT := 0;
    v_multi_avg NUMERIC := 0;
    v_multi_zero_pct NUMERIC := 0;
    v_fb_total BIGINT := 0;
    v_fb_avg_rating NUMERIC := NULL;
    v_fb_nailed_pct NUMERIC := 0;
    v_fb_missed_few_pct NUMERIC := 0;
    v_fb_missed_all_pct NUMERIC := 0;
    v_value_breakdown JSONB := '{}'::JSONB;
    v_folders JSONB := '[]'::JSONB;
    v_reasons JSONB := '[]'::JSONB;
    v_devices JSONB := '[]'::JSONB;
    v_utms JSONB := '[]'::JSONB;
    v_modes JSONB := '[]'::JSONB;
    v_presets JSONB := '[]'::JSONB;
    v_daily_trend JSONB := '[]'::JSONB;
    v_sim_buckets JSONB := '[]'::JSONB;
    v_sim_summary JSONB := '{}'::JSONB;
    v_top_highlights JSONB := '[]'::JSONB;
    v_reviews JSONB := '[]'::JSONB;
BEGIN
    SELECT COUNT(DISTINCT session_id)
    INTO v_total_sessions
    FROM public.events
    WHERE event_name = 'session_started';

    SELECT
        COUNT(DISTINCT session_id),
        COUNT(DISTINCT session_id) FILTER (WHERE COALESCE(zero_match, FALSE) = FALSE),
        COUNT(*),
        COUNT(*) FILTER (WHERE COALESCE(zero_match, FALSE)),
        COALESCE(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY search_ms) FILTER (WHERE search_ms IS NOT NULL), 0)
    INTO
        v_real_searching_sessions,
        v_matched_sessions,
        v_real_searches,
        v_zero_matches,
        v_median_ms
    FROM public.events
    WHERE event_name = 'search_completed'
      AND is_sample_demo = FALSE
      AND (v_mode IS NULL OR mode = v_mode);

    WITH real_search_sessions AS (
        SELECT DISTINCT session_id
        FROM public.events
        WHERE event_name = 'search_completed'
          AND is_sample_demo = FALSE
          AND (v_mode IS NULL OR mode = v_mode)
    )
    SELECT COUNT(DISTINCT e.session_id)
    INTO v_value_sessions
    FROM public.events e
    INNER JOIN real_search_sessions rs ON rs.session_id = e.session_id
    WHERE e.event_name = 'value_action'
      AND e.is_sample_demo = FALSE
      AND (v_mode IS NULL OR e.mode = v_mode);

    SELECT jsonb_build_object(
        'zip', COUNT(*) FILTER (WHERE action_target = 'zip'),
        'csv', COUNT(*) FILTER (WHERE action_target = 'csv'),
        'drive_open', COUNT(*) FILTER (WHERE action_target = 'drive_open'),
        'share', (
            SELECT COUNT(*)
            FROM public.events s
            WHERE s.event_name = 'share_clicked'
              AND (v_mode IS NULL OR s.mode = v_mode)
        )
    )
    INTO v_value_breakdown
    FROM public.events
    WHERE event_name = 'value_action'
      AND is_sample_demo = FALSE
      AND (v_mode IS NULL OR mode = v_mode);

    SELECT
        COUNT(*),
        COUNT(*) FILTER (WHERE action_target = 'passed')
    INTO v_quality_total, v_quality_passed
    FROM public.events
    WHERE event_name = 'selfie_checked'
      AND is_sample_demo = FALSE
      AND (v_mode IS NULL OR mode = v_mode);

    SELECT
        COUNT(*),
        COALESCE(ROUND(AVG(COALESCE(matches_count, 0))::NUMERIC, 1), 0)
    INTO v_boost_clicks, v_avg_boost_extra
    FROM public.events
    WHERE event_name = 'match_boosted'
      AND is_sample_demo = FALSE
      AND (v_mode IS NULL OR mode = v_mode);

    SELECT
        COUNT(*),
        COALESCE(ROUND(AVG(COALESCE(matches_count, 0))::NUMERIC, 1), 0),
        CASE WHEN COUNT(*) > 0 THEN ROUND(100.0 * COUNT(*) FILTER (WHERE COALESCE(zero_match, FALSE)) / COUNT(*), 1) ELSE 0 END
    INTO v_single_n, v_single_avg, v_single_zero_pct
    FROM public.events
    WHERE event_name = 'search_completed'
      AND is_sample_demo = FALSE
      AND COALESCE(probe_count, 1) = 1
      AND (v_mode IS NULL OR mode = v_mode);

    SELECT
        COUNT(*),
        COALESCE(ROUND(AVG(COALESCE(matches_count, 0))::NUMERIC, 1), 0),
        CASE WHEN COUNT(*) > 0 THEN ROUND(100.0 * COUNT(*) FILTER (WHERE COALESCE(zero_match, FALSE)) / COUNT(*), 1) ELSE 0 END
    INTO v_multi_n, v_multi_avg, v_multi_zero_pct
    FROM public.events
    WHERE event_name = 'search_completed'
      AND is_sample_demo = FALSE
      AND COALESCE(probe_count, 1) >= 2
      AND (v_mode IS NULL OR mode = v_mode);

    -- Dynamic event folder popularity (never hardcodes folder names)
    SELECT COALESCE(jsonb_agg(row_to_json(t)), '[]'::JSONB)
    INTO v_folders
    FROM (
        SELECT folder_name, COUNT(*) AS hits
        FROM (
            SELECT UNNEST(matched_folders) AS folder_name
            FROM public.events
            WHERE event_name = 'search_completed'
              AND is_sample_demo = FALSE
              AND (v_mode IS NULL OR mode = v_mode)
        ) u
        WHERE folder_name IS NOT NULL AND folder_name <> ''
        GROUP BY folder_name
        ORDER BY hits DESC, folder_name ASC
        LIMIT 12
    ) t;

    SELECT COALESCE(jsonb_agg(row_to_json(t)), '[]'::JSONB)
    INTO v_reasons
    FROM (
        SELECT reason_tag, COUNT(*) AS count
        FROM public.feedback
        WHERE reason_tag IS NOT NULL
          AND reason_tag <> ''
          AND (v_mode IS NULL OR mode = v_mode)
        GROUP BY reason_tag
        ORDER BY count DESC
        LIMIT 10
    ) t;

    SELECT COALESCE(jsonb_agg(row_to_json(t)), '[]'::JSONB)
    INTO v_devices
    FROM (
        SELECT device_type, COUNT(DISTINCT session_id) AS sessions
        FROM public.events
        WHERE event_name = 'session_started'
        GROUP BY device_type
        ORDER BY sessions DESC
    ) t;

    SELECT COALESCE(jsonb_agg(row_to_json(t)), '[]'::JSONB)
    INTO v_utms
    FROM (
        SELECT COALESCE(NULLIF(utm_source, ''), 'direct') AS utm_source, COUNT(DISTINCT session_id) AS sessions
        FROM public.events
        WHERE event_name = 'session_started'
        GROUP BY COALESCE(NULLIF(utm_source, ''), 'direct')
        ORDER BY sessions DESC
        LIMIT 10
    ) t;

    SELECT COALESCE(jsonb_agg(row_to_json(t)), '[]'::JSONB)
    INTO v_modes
    FROM (
        SELECT COALESCE(mode, 'Unknown') AS mode, COUNT(*) AS searches
        FROM public.events
        WHERE event_name = 'search_completed'
          AND is_sample_demo = FALSE
        GROUP BY COALESCE(mode, 'Unknown')
        ORDER BY searches DESC
    ) t;

    SELECT COALESCE(jsonb_agg(row_to_json(t)), '[]'::JSONB)
    INTO v_presets
    FROM (
        SELECT
            COALESCE(NULLIF(preset, ''), 'Balanced') AS preset,
            COUNT(*) AS searches,
            COALESCE(ROUND(AVG(COALESCE(matches_count, 0))::NUMERIC, 1), 0) AS avg_matches
        FROM public.events
        WHERE event_name = 'search_completed'
          AND is_sample_demo = FALSE
          AND (v_mode IS NULL OR mode = v_mode)
        GROUP BY COALESCE(NULLIF(preset, ''), 'Balanced')
        ORDER BY searches DESC
        LIMIT 8
    ) t;

    SELECT COALESCE(jsonb_agg(row_to_json(t)), '[]'::JSONB)
    INTO v_daily_trend
    FROM (
        SELECT
            TO_CHAR((created_at AT TIME ZONE 'Asia/Kolkata')::DATE, 'YYYY-MM-DD') AS day,
            COUNT(*) AS searches,
            COUNT(*) FILTER (WHERE COALESCE(zero_match, FALSE) = FALSE) AS matched_searches
        FROM public.events
        WHERE event_name = 'search_completed'
          AND is_sample_demo = FALSE
          AND (v_mode IS NULL OR mode = v_mode)
          AND created_at >= NOW() - INTERVAL '14 days'
        GROUP BY (created_at AT TIME ZONE 'Asia/Kolkata')::DATE
        ORDER BY (created_at AT TIME ZONE 'Asia/Kolkata')::DATE ASC
    ) t;

    SELECT
        COUNT(*),
        ROUND(AVG(rating)::NUMERIC, 2),
        CASE WHEN COUNT(*) > 0 THEN ROUND(100.0 * COUNT(*) FILTER (WHERE verdict = 'nailed_it') / COUNT(*), 1) ELSE 0 END,
        CASE WHEN COUNT(*) > 0 THEN ROUND(100.0 * COUNT(*) FILTER (WHERE verdict = 'missed_few') / COUNT(*), 1) ELSE 0 END,
        CASE WHEN COUNT(*) > 0 THEN ROUND(100.0 * COUNT(*) FILTER (WHERE verdict = 'missed_all') / COUNT(*), 1) ELSE 0 END
    INTO v_fb_total, v_fb_avg_rating, v_fb_nailed_pct, v_fb_missed_few_pct, v_fb_missed_all_pct
    FROM public.feedback
    WHERE (v_mode IS NULL OR mode = v_mode);

    SELECT jsonb_build_object(
        'max_score', COALESCE(ROUND(MAX(top_score)::NUMERIC, 1), 0),
        'avg_score', COALESCE(ROUND(AVG(top_score)::NUMERIC, 1), 0),
        'matched_searches', COUNT(*)
    )
    INTO v_sim_summary
    FROM public.events
    WHERE event_name = 'search_completed'
      AND is_sample_demo = FALSE
      AND COALESCE(zero_match, FALSE) = FALSE
      AND top_score IS NOT NULL
      AND top_score > 0
      AND (v_mode IS NULL OR mode = v_mode);

    SELECT COALESCE(jsonb_agg(row_to_json(t)), '[]'::JSONB)
    INTO v_sim_buckets
    FROM (
        SELECT bucket_label, COUNT(*) AS searches
        FROM (
            SELECT
                CASE
                    WHEN top_score >= 80 THEN '80–100% · Exact Lock'
                    WHEN top_score >= 65 THEN '65–79% · Strong Match'
                    WHEN top_score >= 50 THEN '50–64% · Stage / Angle Rescue'
                    ELSE '<50% · Borderline Recall'
                END AS bucket_label,
                CASE
                    WHEN top_score >= 80 THEN 1
                    WHEN top_score >= 65 THEN 2
                    WHEN top_score >= 50 THEN 3
                    ELSE 4
                END AS sort_order
            FROM public.events
            WHERE event_name = 'search_completed'
              AND is_sample_demo = FALSE
              AND COALESCE(zero_match, FALSE) = FALSE
              AND top_score IS NOT NULL
              AND top_score > 0
              AND (v_mode IS NULL OR mode = v_mode)
        ) b
        GROUP BY bucket_label, sort_order
        ORDER BY sort_order ASC
    ) t;

    SELECT COALESCE(jsonb_agg(row_to_json(t)), '[]'::JSONB)
    INTO v_top_highlights
    FROM (
        SELECT
            COALESCE(mode, 'FaceFind') AS mode,
            COALESCE(NULLIF(matched_folders[1], ''), 'Gallery') AS top_folder,
            COALESCE(probe_count, 1) AS probe_count,
            COALESCE(matches_count, 0) AS matches_count,
            ROUND(top_score::NUMERIC, 1) AS top_score,
            COALESCE(NULLIF(preset, ''), 'Balanced') AS preset,
            ROUND(COALESCE(search_ms, 0)::NUMERIC, 1) AS search_ms
        FROM public.events
        WHERE event_name = 'search_completed'
          AND is_sample_demo = FALSE
          AND COALESCE(zero_match, FALSE) = FALSE
          AND top_score IS NOT NULL
          AND top_score > 0
          AND (v_mode IS NULL OR mode = v_mode)
        ORDER BY top_score DESC, created_at DESC
        LIMIT 6
    ) t;

    SELECT COALESCE(jsonb_agg(row_to_json(t)), '[]'::JSONB)
    INTO v_reviews
    FROM (
        SELECT verdict, rating, review_text, mode, event_folder, created_at
        FROM public.feedback
        WHERE approved = TRUE
          AND review_text IS NOT NULL
          AND BTRIM(review_text) <> ''
          AND (v_mode IS NULL OR mode = v_mode)
        ORDER BY created_at DESC
        LIMIT 12
    ) t;

    RETURN jsonb_build_object(
        'target_mode', COALESCE(v_mode, 'All Real Traffic'),
        'total_sessions', v_total_sessions,
        'real_searching_sessions', v_real_searching_sessions,
        'total_real_searches', v_real_searches,
        'match_success_rate', CASE WHEN v_real_searches > 0 THEN ROUND(100.0 * (v_real_searches - v_zero_matches) / v_real_searches, 1) ELSE 0 END,
        'zero_match_rate', CASE WHEN v_real_searches > 0 THEN ROUND(100.0 * v_zero_matches / v_real_searches, 1) ELSE 0 END,
        'median_search_ms', ROUND(v_median_ms::NUMERIC, 1),
        'search_to_value_conversion_rate', CASE WHEN v_real_searching_sessions > 0 THEN ROUND(100.0 * v_value_sessions / v_real_searching_sessions, 1) ELSE 0 END,
        'quality_pass_rate', CASE WHEN v_quality_total > 0 THEN ROUND(100.0 * v_quality_passed / v_quality_total, 1) ELSE 0 END,
        'quality_checks_total', v_quality_total,
        'value_actions_breakdown', v_value_breakdown,
        'boost_impact', jsonb_build_object(
            'boost_clicks', v_boost_clicks,
            'avg_extra_matches', v_avg_boost_extra
        ),
        'multi_angle_lift', jsonb_build_object(
            'single_angle', jsonb_build_object(
                'searches', v_single_n,
                'avg_matches', v_single_avg,
                'zero_match_rate', v_single_zero_pct
            ),
            'multi_angle', jsonb_build_object(
                'searches', v_multi_n,
                'avg_matches', v_multi_avg,
                'zero_match_rate', v_multi_zero_pct
            )
        ),
        'event_folder_popularity', v_folders,
        'zero_match_reasons', v_reasons,
        'device_breakdown', v_devices,
        'utm_breakdown', v_utms,
        'mode_breakdown', v_modes,
        'preset_breakdown', v_presets,
        'daily_trend', v_daily_trend,
        'similarity_buckets', v_sim_buckets,
        'peak_similarity_summary', v_sim_summary,
        'top_match_highlights', v_top_highlights,
        'funnel_counts', jsonb_build_object(
            'visited_sessions', CASE WHEN v_mode IS NULL THEN GREATEST(v_total_sessions, v_real_searching_sessions) ELSE v_real_searching_sessions END,
            'searching_sessions', v_real_searching_sessions,
            'matched_sessions', v_matched_sessions,
            'value_sessions', v_value_sessions
        ),
        'feedback_summary', jsonb_build_object(
            'total_count', v_fb_total,
            'avg_rating', v_fb_avg_rating,
            'nailed_it_pct', v_fb_nailed_pct,
            'missed_few_pct', v_fb_missed_few_pct,
            'missed_all_pct', v_fb_missed_all_pct
        ),
        'approved_reviews', v_reviews
    );
END;
$$;

REVOKE ALL ON FUNCTION public.get_public_product_metrics(TEXT) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.get_public_product_metrics(TEXT) TO anon, authenticated;

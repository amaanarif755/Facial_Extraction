"use client";

import React, { useEffect, useState } from "react";
import { fetchMetrics, getEmptyMetrics } from "@/lib/api";
import type { PublicMetrics } from "@/lib/types";
import { NeuralDeepDive } from "./NeuralDeepDive";

const EDITIONS = ["All Real Traffic", "Culrav '26", "Culrav '25", "Live Search"];

function BarCard({
  kicker,
  title,
  items,
  emptyText,
  fillClass,
}: {
  kicker: string;
  title: string;
  items: Array<{ label: string; count: number }>;
  emptyText: string;
  fillClass: string;
}) {
  const total = items.reduce((acc, x) => acc + x.count, 0) || 1;
  const maxV = Math.max(1, ...items.map((x) => x.count));

  return (
    <div className="ff-bar-card">
      <div className="bento-kicker">{kicker}</div>
      <div className="bento-title" style={{ fontSize: "1rem", marginBottom: 4 }}>
        {title}
      </div>
      {items.length === 0 ? (
        <div className="bento-copy" style={{ fontSize: "0.84rem" }}>
          {emptyText}
        </div>
      ) : (
        items.slice(0, 8).map((item, idx) => {
          const share = ((item.count / total) * 100).toFixed(1);
          const width = ((item.count / maxV) * 100).toFixed(1);
          return (
            <div className="ff-bar-item" key={item.label}>
              <div className="ff-bar-head">
                <span>{item.label}</span>
                <span className="ff-bar-val">
                  {item.count} ({share}%)
                </span>
              </div>
              <div className="ff-bar-track">
                <div
                  className={`ff-bar-fill ${fillClass}`}
                  style={{ width: `${width}%`, animationDelay: `${idx * 0.05}s` }}
                />
              </div>
            </div>
          );
        })
      )}
    </div>
  );
}

export function ProductImpactView({ proofMinSearches }: { proofMinSearches: number }) {
  const [tab, setTab] = useState<"funnel" | "case">("funnel");
  const [edition, setEdition] = useState<string>("All Real Traffic");
  const [metrics, setMetrics] = useState<PublicMetrics>(() => getEmptyMetrics("All Real Traffic"));
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    setLoading(true);
    fetchMetrics(edition === "All Real Traffic" ? null : edition).then((data) => {
      if (active) {
        setMetrics(data);
        setLoading(false);
      }
    });
    return () => {
      active = false;
    };
  }, [edition]);

  const funnel = metrics.funnel_counts || { visited_sessions: 0, searching_sessions: 0, matched_sessions: 0, value_sessions: 0 };
  const visited = Math.max(funnel.visited_sessions, funnel.searching_sessions, 1);
  const funnelRows = [
    { label: "1. Sessions Landed", val: funnel.visited_sessions, pct: funnel.visited_sessions ? "Base" : "0%", barW: funnel.visited_sessions ? 100 : 0, cls: "ff-fill-sky" },
    { label: "2. Ran Real Search", val: funnel.searching_sessions, pct: `${((funnel.searching_sessions / visited) * 100).toFixed(1)}%`, barW: (funnel.searching_sessions / visited) * 100, cls: "ff-fill-indigo" },
    { label: "3. Found >= 1 Photo", val: funnel.matched_sessions, pct: `${((funnel.matched_sessions / Math.max(funnel.searching_sessions, 1)) * 100).toFixed(1)}%`, barW: (funnel.matched_sessions / visited) * 100, cls: "ff-fill-sky" },
    { label: "4. Value Action (ZIP / CSV / Drive)", val: funnel.value_sessions, pct: `${((funnel.value_sessions / Math.max(funnel.searching_sessions, 1)) * 100).toFixed(1)}%`, barW: (funnel.value_sessions / visited) * 100, cls: "ff-fill-emerald" },
  ];

  const vab = metrics.value_actions_breakdown || { zip: 0, csv: 0, drive_open: 0, share: 0 };
  const fb = metrics.feedback_summary || { total_count: 0, avg_rating: null };
  const ma = metrics.multi_angle_lift || {
    single_angle: { searches: 0, avg_matches: 0, zero_match_rate: 0 },
    multi_angle: { searches: 0, avg_matches: 0, zero_match_rate: 0 },
  };
  const bi = metrics.boost_impact || { boost_clicks: 0, avg_extra_matches: 0 };
  const pss = metrics.peak_similarity_summary || { max_score: 0, avg_score: 0, matched_searches: 0 };

  return (
    <div>
      <h2 style={{ margin: "0 0 4px" }}>FaceFind Product Impact &amp; Telemetry</h2>
      <p className="bento-copy" style={{ margin: "0 0 12px" }}>
        Read-only aggregate funnel metrics (zero selfies or biometric vectors stored).
      </p>

      <div className="ff-tabs">
        <button type="button" className={`ff-tab-btn ${tab === "funnel" ? "active" : ""}`} onClick={() => setTab("funnel")}>
          Live Funnel &amp; Proof
        </button>
        <button type="button" className={`ff-tab-btn ${tab === "case" ? "active" : ""}`} onClick={() => setTab("case")}>
          PM Case Study
        </button>
      </div>

      {tab === "case" ? (
        <div className="bento-grid-2">
          <div className="bento-card">
            <div className="bento-kicker">01 · Problem &amp; Target User</div>
            <div className="bento-title">2,000–10,000+ Unindexed DSLR Photos</div>
            <div className="bento-copy">
              After major fest days, photography clubs share gigabytes of raw folders across stage events. Students on phones spent 45–90 minutes manually scrolling Drive links just to find 4–10 personal moments.
            </div>
          </div>
          <div className="bento-card">
            <div className="bento-kicker">02 · North Star &amp; Guardrails</div>
            <div className="bento-title">Value Activation, Not Vanity Clicks</div>
            <div className="bento-copy">
              North-Star KPI: % of real searched sessions converting to a <b>.zip</b>, <b>.csv</b>, or <b>Drive</b> click. Guardrails: median FAISS latency, zero-match rate, and upfront selfie quality gate pass rate.
            </div>
          </div>
          <div className="bento-card">
            <div className="bento-kicker">03 · v1 -&gt; v2 Product Decisions</div>
            <div className="bento-title">High-Recall Under Free 1 GB Cloud RAM</div>
            <div className="bento-copy">
              Replaced TF DeepFace (~750 MB) with ONNX SCRFD-10G + ArcFace R50 (~300 MB) + CLAHE dark-stage rescue; compressed 45.5 MB `.pkl` into 11.50 MB float16 `.npz` + SQLite previews, plus Multi-Angle probes &amp; Find More Like This.
            </div>
          </div>
          <div className="bento-card">
            <div className="bento-kicker">04 · Dual Vercel + ML API Scale</div>
            <div className="bento-title">DPDP-Safe Edge UI + Stateless Search API</div>
            <div className="bento-copy">
              Decoupled Next.js UI on Vercel Edge CDN (client-side JPEG compression, native React lightbox, static mosaic assets) from the stateless Python FastAPI ML core so campus spikes never crash the interface.
            </div>
          </div>
        </div>
      ) : (
        <>
          <div style={{ maxWidth: 280, marginBottom: 12 }}>
            <div className="bento-kicker">Filter Edition</div>
            <select className="ff-select" value={edition} onChange={(e) => setEdition(e.target.value)}>
              {EDITIONS.map((ed) => (
                <option key={ed} value={ed}>
                  {ed}
                </option>
              ))}
            </select>
          </div>

          {!loading && !metrics.configured && (
            <div className="ff-alert info">
              Connect <code>NEXT_PUBLIC_API_URL</code> to your Python FastAPI backend (with Supabase credentials) to stream live Culrav metrics here.
            </div>
          )}

          {metrics.configured && metrics.total_real_searches < proofMinSearches && (
            <div className="ff-alert info">
              <b>
                Pre-Launch Telemetry Active ({metrics.total_real_searches}/{proofMinSearches} real searches logged):
              </b>{" "}
              Public homepage proof unlocks automatically at {proofMinSearches}+ real searches—zero seeded numbers.
            </div>
          )}

          <div className="ff-kpi-grid">
            <div className="ff-kpi-tile hero-star">
              <div className="ff-kpi-label">North Star · Search -&gt; Value</div>
              <div className="ff-kpi-value">{metrics.search_to_value_conversion_rate}%</div>
              <div className="ff-kpi-sub">
                {vab.zip} ZIP · {vab.csv} CSV · {vab.drive_open} Drive
              </div>
            </div>
            <div className="ff-kpi-tile">
              <div className="ff-kpi-label">Real Searches</div>
              <div className="ff-kpi-value">{metrics.total_real_searches}</div>
              <div className="ff-kpi-sub">{metrics.real_searching_sessions} unique searchers</div>
            </div>
            <div className="ff-kpi-tile">
              <div className="ff-kpi-label">Match Success (&gt;=1)</div>
              <div className="ff-kpi-value">{metrics.match_success_rate}%</div>
              <div className="ff-kpi-sub">Zero-match: {metrics.zero_match_rate}%</div>
            </div>
            <div className="ff-kpi-tile">
              <div className="ff-kpi-label">Median Latency</div>
              <div className="ff-kpi-value">{metrics.median_search_ms} ms</div>
              <div className="ff-kpi-sub">Quality pass: {metrics.quality_pass_rate}%</div>
            </div>
            <div className="ff-kpi-tile">
              <div className="ff-kpi-label">Student CSAT</div>
              <div className="ff-kpi-value">{fb.avg_rating !== null ? `${fb.avg_rating} ★` : "—"}</div>
              <div className="ff-kpi-sub">{fb.total_count} feedback responses</div>
            </div>
          </div>

          <div className="ff-funnel-card">
            <div className="bento-kicker">Activation Funnel</div>
            <div className="bento-title" style={{ fontSize: "1rem", marginBottom: 4 }}>
              End-to-End Student Conversion
            </div>
            <div className="bento-copy" style={{ fontSize: "0.82rem", marginBottom: 8 }}>
              Tracks real sessions from visit through export or Drive launch.
            </div>
            {funnelRows.map((row, idx) => (
              <div className="ff-funnel-row" key={row.label}>
                <div className="ff-funnel-meta">
                  <span>{row.label}</span>
                  <span className="ff-funnel-stat">
                    {row.val} <span className="ff-funnel-pill">{row.pct}</span>
                  </span>
                </div>
                <div className="ff-funnel-track">
                  <div
                    className={`ff-funnel-fill ${row.cls}`}
                    style={{ width: `${Math.max(0, Math.min(100, row.barW)).toFixed(1)}%`, animationDelay: `${idx * 0.08}s` }}
                  />
                </div>
              </div>
            ))}
          </div>

          <div className="bento-grid-3" style={{ marginBottom: 14 }}>
            <div className="bento-card">
              <div className="bento-kicker">Single Selfie (1 Probe)</div>
              <div className="bento-title">{ma.single_angle.avg_matches} avg matches</div>
              <div className="bento-copy">
                Observational n={ma.single_angle.searches} · Zero-match: <b>{ma.single_angle.zero_match_rate}%</b>
              </div>
            </div>
            <div className="bento-card" style={{ borderColor: "rgba(56, 189, 248, 0.35)" }}>
              <div className="bento-kicker">Multi-Angle (2–3 Probes)</div>
              <div className="bento-title">{ma.multi_angle.avg_matches} avg matches</div>
              <div className="bento-copy">
                Observational n={ma.multi_angle.searches} · Zero-match: <b>{ma.multi_angle.zero_match_rate}%</b>
              </div>
            </div>
            <div className="bento-card">
              <div className="bento-kicker">Find More Like This</div>
              <div className="bento-title">{bi.boost_clicks} boosts triggered</div>
              <div className="bento-copy">
                Avg extra stage shots recovered: <b>+{bi.avg_extra_matches}</b>
              </div>
            </div>
          </div>

          <div className="bento-grid-2" style={{ marginBottom: 14 }}>
            <BarCard
              kicker="Similarity Distribution"
              title={`Peak Match Buckets (Max ${pss.max_score}% · Avg ${pss.avg_score}%)`}
              items={(metrics.similarity_buckets || []).map((b) => ({ label: b.bucket_label, count: b.searches }))}
              emptyText="Bucket distribution populates once matched searches are logged."
              fillClass="ff-fill-emerald"
            />
            <BarCard
              kicker="Archive Demand"
              title="Dynamic Event Folder Activity"
              items={(metrics.event_folder_popularity || []).map((x) => ({ label: x.folder_name, count: x.hits }))}
              emptyText="No event folder activity logged yet."
              fillClass="ff-fill-sky"
            />
            <BarCard
              kicker="Client Mix"
              title="Mobile vs Desktop Sessions"
              items={(metrics.device_breakdown || []).map((x) => ({ label: x.device_type, count: x.sessions }))}
              emptyText="No session device data yet."
              fillClass="ff-fill-indigo"
            />
            <BarCard
              kicker="Growth Channels"
              title="Acquisition Sources (?src=)"
              items={(metrics.utm_breakdown || []).map((x) => ({ label: x.utm_source, count: x.sessions }))}
              emptyText="No UTM session data yet."
              fillClass="ff-fill-emerald"
            />
          </div>

          {(metrics.top_match_highlights || []).length > 0 && (
            <div className="ff-glass-card">
              <div className="bento-kicker">Top-1 Output Per Search · Privacy-Safe</div>
              <div className="bento-title" style={{ marginBottom: 10 }}>
                Highest Similarity Snapshot
              </div>
              <div className="ff-table-wrap">
                <table className="ff-table">
                  <thead>
                    <tr>
                      <th>Edition</th>
                      <th>Top Event</th>
                      <th>Angles</th>
                      <th>Matches</th>
                      <th>Peak Similarity</th>
                      <th>Latency</th>
                    </tr>
                  </thead>
                  <tbody>
                    {metrics.top_match_highlights.map((row, idx) => (
                      <tr key={idx}>
                        <td>{row.mode || "FaceFind"}</td>
                        <td>{row.top_event || "Gallery"}</td>
                        <td>{row.probe_count || 1}</td>
                        <td>{row.matches_count || 0}</td>
                        <td>{Number(row.top_score || 0).toFixed(1)}%</td>
                        <td>{Number(row.search_ms || 0).toFixed(1)} ms</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {(metrics.zero_match_reasons || []).length > 0 && (
            <BarCard
              kicker="Voice of Customer"
              title="Zero-Match & Missed-Shot Reasons"
              items={metrics.zero_match_reasons.map((x) => ({ label: x.reason_tag, count: x.count }))}
              emptyText="No miss reasons yet."
              fillClass="ff-fill-amber"
            />
          )}

          <div className="ff-glass-card">
            <div className="bento-kicker">Student Voices</div>
            <div className="bento-title" style={{ marginBottom: 10 }}>
              Verified Student Reviews
            </div>
            {(metrics.approved_reviews || []).length === 0 ? (
              <div className="bento-copy">Approved student feedback quotes appear here once moderated.</div>
            ) : (
              <div className="bento-grid-2">
                {metrics.approved_reviews.map((rev, idx) => (
                  <div className="bento-card" key={idx}>
                    <div className="bento-kicker">
                      {rev.rating ? `${"★".repeat(rev.rating)} ` : ""}
                      {rev.mode || "FaceFind"}
                      {rev.event_folder ? ` · ${rev.event_folder}` : ""}
                    </div>
                    <div className="bento-copy" style={{ color: "#f1f5f9" }}>
                      &ldquo;{rev.review_text}&rdquo;
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <NeuralDeepDive />
        </>
      )}
    </div>
  );
}

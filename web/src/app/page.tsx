"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { AdminModerationView } from "@/components/AdminModerationView";
import { CulravCollage } from "@/components/CulravCollage";
import { Hero } from "@/components/Hero";
import { LightboxModal, type LightboxPhoto } from "@/components/LightboxModal";
import { ProductImpactView } from "@/components/ProductImpactView";
import { ReviewGateCard } from "@/components/ReviewGateCard";
import { WhatChangedView } from "@/components/WhatChangedView";
import {
  boostSearchApi,
  checkSelfieQuality,
  downloadZipApi,
  fetchConfig,
  fetchMetrics,
  getApiBaseUrl,
  getDefaultAppConfig,
  logEvent,
  searchPhotosApi,
} from "@/lib/api";
import { buildMatchesCsv, compressSelfieForUpload } from "@/lib/imageResize";
import type {
  AppConfig,
  FestEdition,
  MatchItem,
  PublicMetrics,
  SearchResponse,
  SelfieQualityReport,
  ViewMode,
} from "@/lib/types";

interface AngleSlotData {
  blob: Blob;
  previewUrl: string;
  name: string;
}

const ANGLE_SLOTS = [
  { key: "front", label: "1. Front *", short: "Front" },
  { key: "left", label: "2. Left", short: "Left" },
  { key: "right", label: "3. Right", short: "Right" },
] as const;

type SlotKey = (typeof ANGLE_SLOTS)[number]["key"];

export default function HomePage() {
  const [config, setConfig] = useState<AppConfig>(getDefaultAppConfig);
  const [view, setView] = useState<ViewMode>("search");
  const [activeMode, setActiveMode] = useState<FestEdition>("Culrav '25");
  const [inputTab, setInputTab] = useState<"upload" | "camera">("upload");

  const [slots, setSlots] = useState<Record<SlotKey, AngleSlotData | null>>({
    front: null,
    left: null,
    right: null,
  });

  const [preset, setPreset] = useState<string>("Balanced (Recommended)");
  const [threshold, setThreshold] = useState<number>(0.66);
  const [showBoxes, setShowBoxes] = useState<boolean>(true);
  const [zoomToFace, setZoomToFace] = useState<boolean>(false);

  const [qualityReport, setQualityReport] = useState<SelfieQualityReport | null>(null);
  const [searching, setSearching] = useState<boolean>(false);
  const [boosting, setBoosting] = useState<boolean>(false);
  const [downloadingZip, setDownloadingZip] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string>("");

  const [results, setResults] = useState<SearchResponse | null>(null);
  const [selectedFolders, setSelectedFolders] = useState<string[]>([]);
  const [boostIdx, setBoostIdx] = useState<number>(0);
  const [submittedReviews, setSubmittedReviews] = useState<Record<string, string>>({});
  const [lightboxIdx, setLightboxIdx] = useState<number | null>(null);

  const [topMetrics, setTopMetrics] = useState<PublicMetrics | null>(null);
  const [sessionId, setSessionId] = useState<string>("");
  const [utmSource, setUtmSource] = useState<string | null>(null);

  // Camera capture refs
  const [camActiveSlot, setCamActiveSlot] = useState<SlotKey>("front");
  const [camOpen, setCamOpen] = useState<boolean>(false);
  const [camError, setCamError] = useState<string>("");
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const apiConfigured = Boolean(getApiBaseUrl());

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    if (params.get("admin") === "1" || params.get("admin") === "true") {
      setView("admin");
    }
    const rawUtm = params.get("src") || params.get("utm_source");
    const cleanUtm = rawUtm
      ? rawUtm
          .trim()
          .toLowerCase()
          .replace(/[^a-z0-9_-]+/g, "_")
          .replace(/^_+|_+$/g, "")
          .slice(0, 48) || null
      : null;
    setUtmSource(cleanUtm);

    const existingSid = window.sessionStorage.getItem("ff_session_id");
    const sid =
      existingSid ||
      (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? crypto.randomUUID()
        : `${Date.now()}-${Math.random().toString(16).slice(2)}`);
    window.sessionStorage.setItem("ff_session_id", sid);
    setSessionId(sid);

    if (!window.sessionStorage.getItem("ff_session_logged")) {
      window.sessionStorage.setItem("ff_session_logged", "1");
      logEvent({ session_id: sid, event_name: "session_started", utm_source: cleanUtm });
    }

    fetchConfig().then((cfg) => {
      if (cfg) setConfig(cfg);
    });
    fetchMetrics(null).then((m) => {
      setTopMetrics(m);
    });

    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, []);

  async function handleSelectFile(slotKey: SlotKey, file: File | null) {
    if (!file) return;
    setErrorMsg("");
    const compressed = await compressSelfieForUpload(file);
    setSlots((prev) => {
      const old = prev[slotKey];
      if (old?.previewUrl) URL.revokeObjectURL(old.previewUrl);
      return { ...prev, [slotKey]: compressed };
    });

    if (slotKey === "front" || !slots.front) {
      const rep = await checkSelfieQuality(compressed.blob, compressed.name, activeMode, sessionId, utmSource);
      if (rep) setQualityReport(rep);
    }
  }

  function handleClearSlot(slotKey: SlotKey) {
    setSlots((prev) => {
      const old = prev[slotKey];
      if (old?.previewUrl) URL.revokeObjectURL(old.previewUrl);
      const next = { ...prev, [slotKey]: null };
      if (!next.front && !next.left && !next.right) setQualityReport(null);
      return next;
    });
  }

  async function startCamera() {
    setCamError("");
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        setCamError("Camera API unavailable here. If opened inside WhatsApp/Instagram, tap ⋮ -> Open in Chrome/Safari.");
        return;
      }
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
      streamRef.current = stream;
      setCamOpen(true);
      setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.play().catch(() => {});
        }
      }, 60);
    } catch {
      setCamError("Camera permission denied or blocked. Upload a photo or open in Chrome/Safari.");
    }
  }

  function stopCamera() {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setCamOpen(false);
  }

  async function snapCameraFrame() {
    const vid = videoRef.current;
    if (!vid || !vid.videoWidth) return;
    const canvas = document.createElement("canvas");
    canvas.width = vid.videoWidth;
    canvas.height = vid.videoHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(vid, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise<Blob | null>((res) => canvas.toBlob((b) => res(b), "image/jpeg", 0.9));
    if (!blob) return;
    const file = new File([blob], `camera_${camActiveSlot}.jpg`, { type: "image/jpeg" });
    await handleSelectFile(camActiveSlot, file);
  }

  const orderedFiles = useMemo(() => {
    const out: AngleSlotData[] = [];
    if (slots.front) out.push(slots.front);
    if (slots.left) out.push(slots.left);
    if (slots.right) out.push(slots.right);
    return out;
  }, [slots]);

  async function runSearch(overrideThreshold?: number, overridePreset?: string) {
    if (!orderedFiles.length) {
      setErrorMsg("Please upload or snap at least a Front photo first.");
      return;
    }
    setErrorMsg("");
    setSearching(true);
    try {
      const res = await searchPhotosApi({
        files: orderedFiles.map((s) => ({ blob: s.blob, name: s.name })),
        mode: activeMode,
        threshold: overrideThreshold ?? threshold,
        preset: overridePreset ?? preset,
        sessionId,
        utmSource,
      });
      setResults(res);
      setBoostIdx(0);
      const folders = Array.from(new Set(res.matches.map((m) => m.folder)));
      setSelectedFolders(folders);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not complete search.");
    } finally {
      setSearching(false);
    }
  }

  async function handleBoostFromMatch() {
    if (!results || !filteredMatches[boostIdx] || filteredMatches[boostIdx].vector_idx === null) return;
    setBoosting(true);
    setErrorMsg("");
    try {
      const boosted = await boostSearchApi({
        mode: results.mode,
        threshold: results.threshold,
        selfieVectors: results.selfie_vectors,
        confirmedVectorIdx: filteredMatches[boostIdx].vector_idx as number,
        sessionId,
        searchId: results.search_id,
        utmSource,
      });
      setResults(boosted);
      const folders = Array.from(new Set(boosted.matches.map((m) => m.folder)));
      setSelectedFolders(folders);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Boost search failed.");
    } finally {
      setBoosting(false);
    }
  }

  const modeMeta = config.modes.find((m) => m.id === activeMode);
  const archiveReady = Boolean(modeMeta?.ready);

  const allMatches = results?.mode === activeMode ? results.matches : [];
  const allFolders = useMemo(() => Array.from(new Set(allMatches.map((m) => m.folder))), [allMatches]);
  const filteredMatches = useMemo(() => {
    if (!allMatches.length) return [];
    if (!selectedFolders.length) return allMatches;
    return allMatches.filter((m) => selectedFolders.includes(m.folder));
  }, [allMatches, selectedFolders]);

  const highConf = useMemo(() => filteredMatches.filter((m) => m.tier === "best"), [filteredMatches]);
  const possible = useMemo(() => filteredMatches.filter((m) => m.tier === "possible"), [filteredMatches]);
  const top10 = useMemo(() => highConf.slice(0, 10), [highConf]);
  const extraHigh = useMemo(() => highConf.slice(10), [highConf]);

  const reviewMsg = results ? submittedReviews[results.search_id] || null : null;
  const reviewDone = Boolean(reviewMsg);
  const hiddenUnlocked = reviewDone || highConf.length === 0;
  const lockedExtraCount = !hiddenUnlocked ? extraHigh.length + possible.length : 0;

  // Ordered flat list for lightbox Prev/Next browsing across currently visible photos
  const visiblePhotos = useMemo<LightboxPhoto[]>(() => {
    const visibleItems: MatchItem[] = hiddenUnlocked ? [...top10, ...extraHigh, ...possible] : top10;
    return visibleItems
      .filter((m) => Boolean(m.preview_b64 || m.zoom_b64))
      .map((m) => {
        const src = (zoomToFace && m.zoom_b64 ? m.zoom_b64 : m.preview_b64 || m.zoom_b64) as string;
        return {
          src,
          caption: `${m.folder} / ${m.file_name}`,
          scoreLabel: `${m.score_percent}% match`,
          downloadName: m.file_name,
        };
      });
  }, [hiddenUnlocked, top10, extraHigh, possible, zoomToFace]);

  const indexByPath = useMemo(() => {
    const map = new Map<string, number>();
    visiblePhotos.forEach((p, idx) => map.set(p.caption, idx));
    return map;
  }, [visiblePhotos]);

  function renderMatchGrid(items: MatchItem[]) {
    return (
      <div className="ff-gallery-grid">
        {items.map((m) => {
          const src = zoomToFace && m.zoom_b64 ? m.zoom_b64 : m.preview_b64 || m.zoom_b64;
          if (!src) return null;
          const cap = `${m.folder} / ${m.file_name}`;
          const lbIndex = indexByPath.get(cap) ?? 0;
          return (
            <button
              key={m.path}
              type="button"
              className="ff-gallery-card"
              onClick={() => setLightboxIdx(lbIndex)}
            >
              <div className="ff-gallery-media">
                <img src={src} alt={cap} loading="lazy" />
                {showBoxes && !zoomToFace && m.bbox_pct && (
                  <div
                    className="ff-bbox-box"
                    style={{
                      left: `${m.bbox_pct.left}%`,
                      top: `${m.bbox_pct.top}%`,
                      width: `${m.bbox_pct.width}%`,
                      height: `${m.bbox_pct.height}%`,
                    }}
                  >
                    <span className="ff-bbox-pill">{Math.round(m.score_percent)}%</span>
                  </div>
                )}
                <span className="ff-gallery-zoom-pill" aria-hidden="true">
                  &#x2922;
                </span>
              </div>
              <div className="ff-gallery-meta">
                <span className="ff-gallery-title">{cap}</span>
                <span className="ff-gallery-score">{m.score_percent}%</span>
              </div>
            </button>
          );
        })}
      </div>
    );
  }

  function handleDownloadCsv() {
    if (!filteredMatches.length || !results) return;
    const csv = buildMatchesCsv(filteredMatches);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "facefind_matches.csv";
    a.click();
    URL.revokeObjectURL(url);
    logEvent({
      session_id: sessionId,
      search_id: results.search_id,
      event_name: "value_action",
      mode: results.mode,
      action_target: "csv",
      utm_source: utmSource,
    });
  }

  async function handleDownloadZip() {
    if (!filteredMatches.length || !results) return;
    setDownloadingZip(true);
    try {
      const zipBlob = await downloadZipApi(
        results.mode,
        filteredMatches.map((m) => m.path)
      );
      const url = URL.createObjectURL(zipBlob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "facefind_matched_photos.zip";
      a.click();
      URL.revokeObjectURL(url);
      logEvent({
        session_id: sessionId,
        search_id: results.search_id,
        event_name: "value_action",
        mode: results.mode,
        action_target: "zip",
        utm_source: utmSource,
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not generate ZIP.");
    } finally {
      setDownloadingZip(false);
    }
  }

  const showLiveProof = Boolean(
    topMetrics &&
      topMetrics.configured &&
      topMetrics.reachable &&
      (topMetrics.total_real_searches >= config.public_proof_min_searches ||
        (topMetrics.feedback_summary?.total_count || 0) >= 3)
  );
  const avgRating = topMetrics?.feedback_summary?.avg_rating;
  const fbCount = topMetrics?.feedback_summary?.total_count || 0;
  const shareUrl = `${config.public_app_url.replace(/\/+$/, "")}/?src=student_share`;

  return (
    <>
      <header className="ff-utility-bar">
        <button
          type="button"
          className="ff-util-btn"
          onClick={() => setView(view === "impact" || view === "admin" ? "search" : "impact")}
        >
          {view === "impact" || view === "admin" ? "← Back to Search" : "Product Impact"}
        </button>

        {view === "search" && showLiveProof && topMetrics && (
          <div className="ff-top-proof-pill">
            {avgRating ? (
              <span>
                <b>{avgRating} ★</b> ({fbCount} reviews)
              </span>
            ) : (
              <span>
                <b>{topMetrics.total_real_searches}+</b> searches
              </span>
            )}
            <span className="ff-proof-sep">·</span>
            <span>
              <b>{topMetrics.match_success_rate.toFixed(0)}%</b> match
            </span>
            <span className="ff-proof-sep">·</span>
            <span>
              <b>{topMetrics.median_search_ms.toFixed(1)} ms</b>
            </span>
          </div>
        )}

        <button
          type="button"
          className="ff-util-btn"
          onClick={() => setView(view === "changelog" ? "search" : "changelog")}
        >
          {view === "changelog" ? "← Back to Search" : "What Changed (v2)"}
        </button>
      </header>

      {view === "admin" && <AdminModerationView />}
      {view === "impact" && <ProductImpactView proofMinSearches={config.public_proof_min_searches} />}
      {view === "changelog" && <WhatChangedView />}

      {view === "search" && (
        <>
          <Hero />

          {showLiveProof && topMetrics && (
            <div className="ff-mobile-proof-wrap">
              <div className="ff-proof-strip">
                <div className="ff-proof-chip">
                  <div className="ff-proof-chip-val">{avgRating ? `${avgRating} ★` : `${topMetrics.total_real_searches}+`}</div>
                  <div className="ff-proof-chip-lbl">{avgRating ? `${fbCount} Reviews` : "Real Searches"}</div>
                </div>
                <div className="ff-proof-chip">
                  <div className="ff-proof-chip-val">{topMetrics.match_success_rate.toFixed(0)}%</div>
                  <div className="ff-proof-chip-lbl">Match Rate</div>
                </div>
                <div className="ff-proof-chip">
                  <div className="ff-proof-chip-val">{topMetrics.median_search_ms.toFixed(1)} ms</div>
                  <div className="ff-proof-chip-lbl">Median Speed</div>
                </div>
              </div>
            </div>
          )}

          <div className="ff-mode-bar">
            <button
              type="button"
              className={`ff-mode-btn ${activeMode === "Culrav '25" ? "active" : ""}`}
              onClick={() => setActiveMode("Culrav '25")}
            >
              Culrav &#39;25
            </button>
            <button
              type="button"
              className={`ff-mode-btn upcoming ${activeMode === "Culrav '26" ? "active" : ""}`}
              onClick={() => setActiveMode("Culrav '26")}
            >
              Culrav &#39;26 <span className="ff-soon-badge">SOON</span>
            </button>
          </div>

          <section className="ff-glass-card">
            {activeMode === "Culrav '25" ? (
              archiveReady ? (
                <div className="ff-archive-banner">
                  <span className="ff-archive-dot" />
                  <span>
                    <b>Culrav &#39;25 Ready</b> · Desi Sync, Hasyamanch, Natyamanch, Nukkad &amp; Pratibimb
                  </span>
                </div>
              ) : (
                <div className="ff-alert warn">Culrav &#39;25 archive is currently unavailable on the ML backend.</div>
              )
            ) : archiveReady ? (
              <div className="ff-archive-banner">
                <span className="ff-archive-dot" />
                <span>
                  <b>Culrav &#39;26 Live</b> · Full fest DSLR frames indexed &amp; ready
                </span>
              </div>
            ) : (
              <div
                className="bento-card"
                style={{
                  borderColor: "rgba(251, 191, 36, 0.45)",
                  background: "linear-gradient(135deg, rgba(251, 191, 36, 0.08), rgba(123, 97, 255, 0.08))",
                }}
              >
                <div className="bento-kicker" style={{ color: "#fbbf24" }}>
                  Upcoming Edition · Indexing Next
                </div>
                <div className="bento-title">Culrav &#39;26 — Drops Right After Fest Photography Wraps</div>
                <div className="bento-copy">
                  Full-resolution DSLR frames from Culrav &#39;26 will be indexed with <b>SCRFD-10G + ArcFace R50</b>{" "}
                  here so you can locate every frame of yourself in milliseconds.
                  <br />
                  Want to test right now? Switch to <b>Culrav &#39;25</b> above.
                </div>
              </div>
            )}

            {!apiConfigured && archiveReady && (
              <div className="ff-alert info">
                Frontend preview active — set <code>NEXT_PUBLIC_API_URL</code> in Vercel to connect your Python ML server (`api/main.py`).
              </div>
            )}

            {archiveReady && (
              <>
                <div className="ff-selfie-heading">Add Your Selfie</div>

                <details className="ff-details" style={{ marginBottom: 10 }}>
                  <summary>Tips for the Best Matches</summary>
                  <div className="ff-details-body">
                    <div className="bento-grid-3">
                      <div className="bento-card">
                        <div className="bento-kicker">Tip 01 · Clear Photo</div>
                        <div className="bento-title">Use a Crisp Selfie</div>
                        <div className="bento-copy">Avoid tiny compressed profile icons. Sharp phone photos work best.</div>
                      </div>
                      <div className="bento-card">
                        <div className="bento-kicker">Tip 02 · Stage &amp; Drama</div>
                        <div className="bento-title">Front + Left + Right Angles</div>
                        <div className="bento-copy">Each angle runs as an extra FAISS vector probe for candid side shots.</div>
                      </div>
                      <div className="bento-card">
                        <div className="bento-kicker">Tip 03 · Low Light</div>
                        <div className="bento-title">Try Wide Search</div>
                        <div className="bento-copy">Open Match Sensitivity below if dark concert shots are missed.</div>
                      </div>
                    </div>
                  </div>
                </details>

                <div className="ff-tabs">
                  <button
                    type="button"
                    className={`ff-tab-btn ${inputTab === "upload" ? "active" : ""}`}
                    onClick={() => setInputTab("upload")}
                  >
                    Upload Photo
                  </button>
                  <button
                    type="button"
                    className={`ff-tab-btn ${inputTab === "camera" ? "active" : ""}`}
                    onClick={() => setInputTab("camera")}
                  >
                    Camera Selfie
                  </button>
                </div>

                {inputTab === "upload" ? (
                  <div>
                    <div className="bento-copy" style={{ fontSize: "0.80rem" }}>
                      Front photo required · Left &amp; Right angles optional.
                    </div>
                    <div className="ff-angle-row">
                      {ANGLE_SLOTS.map((slot) => {
                        const existing = slots[slot.key];
                        return (
                          <div className="ff-angle-slot" key={slot.key}>
                            <span className="ff-angle-label">{slot.label}</span>
                            <label className={`ff-upload-box ${existing ? "filled" : ""}`}>
                              <input
                                type="file"
                                accept="image/jpeg,image/png,image/webp"
                                style={{ display: "none" }}
                                onChange={(e) => {
                                  const f = e.target.files?.[0] || null;
                                  handleSelectFile(slot.key, f);
                                  e.target.value = "";
                                }}
                              />
                              {existing ? `Change ${slot.short}` : "↑ Upload"}
                            </label>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ) : (
                  <div>
                    <div className="bento-copy" style={{ fontSize: "0.80rem", marginBottom: 8 }}>
                      Snap up to 3 angles (Front, Left, Right) cleanly from your browser camera.
                    </div>
                    <div className="ff-radio-row">
                      {ANGLE_SLOTS.map((slot) => (
                        <button
                          key={slot.key}
                          type="button"
                          className={`ff-radio-chip ${camActiveSlot === slot.key ? "selected" : ""}`}
                          onClick={() => setCamActiveSlot(slot.key)}
                        >
                          {slot.label}
                        </button>
                      ))}
                    </div>
                    {!camOpen ? (
                      <button type="button" className="ff-secondary-btn" onClick={startCamera}>
                        Open Camera ({camActiveSlot})
                      </button>
                    ) : (
                      <div style={{ marginTop: 8 }}>
                        <video
                          ref={videoRef}
                          playsInline
                          muted
                          style={{ width: "100%", maxWidth: 360, borderRadius: 14, border: "1px solid rgba(125,211,252,0.35)" }}
                        />
                        <div style={{ display: "flex", gap: 8, marginTop: 8, flexWrap: "wrap" }}>
                          <button type="button" className="ff-secondary-btn" onClick={snapCameraFrame}>
                            Capture {camActiveSlot}
                          </button>
                          <button type="button" className="ff-secondary-btn" onClick={stopCamera}>
                            Close Camera
                          </button>
                        </div>
                      </div>
                    )}
                    {camError && <div className="ff-alert warn">{camError}</div>}
                  </div>
                )}

                {orderedFiles.length > 0 && (
                  <div className="ff-selfie-strip">
                    {ANGLE_SLOTS.map((slot) => {
                      const item = slots[slot.key];
                      if (!item) {
                        return (
                          <div className="ff-selfie-chip empty" key={slot.key}>
                            <span className="ff-selfie-placeholder">+</span>
                            <div className="ff-selfie-meta">
                              <span className="ff-selfie-slot">{slot.label}</span>
                              <span className="ff-selfie-state">Optional</span>
                            </div>
                          </div>
                        );
                      }
                      return (
                        <div className="ff-selfie-chip" key={slot.key}>
                          <img className="ff-selfie-thumb" src={item.previewUrl} alt={slot.label} />
                          <div className="ff-selfie-meta">
                            <span className="ff-selfie-slot">{slot.label}</span>
                            <span className="ff-selfie-state">Ready &#10003;</span>
                          </div>
                          <button
                            type="button"
                            className="ff-selfie-remove"
                            aria-label={`Remove ${slot.label}`}
                            onClick={() => handleClearSlot(slot.key)}
                          >
                            &#10005;
                          </button>
                        </div>
                      );
                    })}
                  </div>
                )}

                <details className="ff-details">
                  <summary>Match Sensitivity (Optional)</summary>
                  <div className="ff-details-body">
                    <div className="bento-grid-2">
                      <div>
                        <div className="bento-kicker">Match Mode</div>
                        <select
                          className="ff-select"
                          value={preset}
                          onChange={(e) => {
                            const nextPreset = e.target.value;
                            setPreset(nextPreset);
                            if (config.presets[nextPreset] !== undefined) {
                              setThreshold(config.presets[nextPreset]);
                            }
                          }}
                        >
                          {Object.keys(config.presets).map((k) => (
                            <option key={k} value={k}>
                              {k}
                            </option>
                          ))}
                        </select>
                      </div>
                      <div>
                        <div className="bento-kicker">Search Flexibility ({threshold.toFixed(2)})</div>
                        <input
                          type="range"
                          min={config.min_threshold}
                          max={config.max_threshold}
                          step={0.01}
                          value={threshold}
                          onChange={(e) => setThreshold(parseFloat(e.target.value))}
                          style={{ width: "100%", marginTop: 10 }}
                        />
                      </div>
                    </div>
                  </div>
                </details>

                {qualityReport && (
                  <div
                    className={`ff-alert ${
                      !qualityReport.ok ? "error" : qualityReport.warnings.length ? "warn" : "success"
                    }`}
                  >
                    {qualityReport.message}{" "}
                    {qualityReport.warnings.length > 0 ? qualityReport.warnings.join(" ") : ""}
                  </div>
                )}

                {errorMsg && <div className="ff-alert error">{errorMsg}</div>}

                <button
                  type="button"
                  className="ff-primary-btn"
                  disabled={searching}
                  onClick={() => runSearch()}
                >
                  {searching ? "Scanning Neural Archive..." : "Find My Photos"}
                </button>
              </>
            )}
          </section>

          {results && results.mode === activeMode && (
            <section style={{ marginTop: 12 }}>
              {filteredMatches.length === 0 ? (
                <div className="ff-glass-card">
                  <div className="ff-alert info">
                    No matches found with the current setting. Try Wide Search below for dark stage lighting, or add a Left / Right angle photo above.
                  </div>
                  {orderedFiles.length > 0 && (
                    <button
                      type="button"
                      className="ff-primary-btn"
                      disabled={searching}
                      onClick={() => {
                        const wideName = "Wide Search (Stage / Drama / Low-Light)";
                        const wideVal = config.presets[wideName] ?? 0.72;
                        setPreset(wideName);
                        setThreshold(wideVal);
                        runSearch(wideVal, wideName);
                      }}
                    >
                      {searching ? "Re-scanning at Wide Search..." : "Retry with Wide Search (Stage & Low-Light)"}
                    </button>
                  )}
                  <div style={{ marginTop: 12 }}>
                    <ReviewGateCard
                      sessionId={sessionId}
                      searchId={results.search_id}
                      mode={results.mode}
                      utmSource={utmSource}
                      folderOptions={results.folder_options}
                      zeroMatch
                      lockedExtraCount={0}
                      shareUrl={shareUrl}
                      submittedMessage={reviewMsg}
                      onSubmitted={(msg) =>
                        setSubmittedReviews((prev) => ({ ...prev, [results.search_id]: msg }))
                      }
                    />
                  </div>
                </div>
              ) : (
                <>
                  <div className="ff-alert success">
                    Found {filteredMatches.length} matching photo(s)!
                  </div>

                  {allFolders.length > 1 && (
                    <div style={{ margin: "8px 0" }}>
                      <div className="bento-kicker">Filter by Event Folder</div>
                      <div className="ff-radio-row">
                        {allFolders.map((f) => {
                          const on = selectedFolders.includes(f);
                          return (
                            <button
                              key={f}
                              type="button"
                              className={`ff-radio-chip ${on ? "selected" : ""}`}
                              onClick={() =>
                                setSelectedFolders((prev) =>
                                  prev.includes(f) ? prev.filter((x) => x !== f) : [...prev, f]
                                )
                              }
                            >
                              {f}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  <div className="ff-toggle-row">
                    <label className="ff-toggle-pill">
                      <span>Show Face Boxes</span>
                      <input type="checkbox" checked={showBoxes} onChange={(e) => setShowBoxes(e.target.checked)} />
                    </label>
                    <label className="ff-toggle-pill">
                      <span>Zoom to Face</span>
                      <input type="checkbox" checked={zoomToFace} onChange={(e) => setZoomToFace(e.target.checked)} />
                    </label>
                  </div>

                  <div className="ff-res-metrics">
                    <div className="ff-res-stat">
                      <div className="ff-res-label">Photos Found</div>
                      <div className="ff-res-val">
                        {filteredMatches.length} ({highConf.length} top)
                      </div>
                    </div>
                    <div className="ff-res-stat">
                      <div className="ff-res-label">Best Match</div>
                      <div className="ff-res-val">{filteredMatches[0].score_percent}%</div>
                    </div>
                    <div className="ff-res-stat">
                      <div className="ff-res-label">Events</div>
                      <div className="ff-res-val">{selectedFolders.slice(0, 3).join(", ")}</div>
                    </div>
                    <div className="ff-res-stat">
                      <div className="ff-res-label">Search Time</div>
                      <div className="ff-res-val">{results.search_ms.toFixed(1)} ms</div>
                    </div>
                  </div>

                  {top10.length > 0 && (
                    <>
                      <h3 style={{ margin: "6px 0" }}>Best Matches</h3>
                      {renderMatchGrid(top10)}
                    </>
                  )}

                  {!hiddenUnlocked && (extraHigh.length > 0 || possible.length > 0) && (
                    <div className="ff-unlock-gate">
                      <div>
                        <div className="ff-unlock-title">
                          See {lockedExtraCount} More Photo(s) (
                          {[
                            extraHigh.length ? `${extraHigh.length} more Best Matches` : "",
                            possible.length ? `${possible.length} Low-Light & Side Angles` : "",
                          ]
                            .filter(Boolean)
                            .join(" · ")}
                          )
                        </div>
                        <div className="ff-unlock-sub">
                          Give a quick star rating &amp; review below first to unlock all remaining photos.
                        </div>
                      </div>
                      <span className="ff-unlock-pill">RATE BELOW TO UNLOCK</span>
                    </div>
                  )}

                  {hiddenUnlocked && extraHigh.length > 0 && (
                    <details className="ff-more-expander" open={reviewDone}>
                      <summary>
                        <span>
                          See More ({extraHigh.length} more Best Matches · {highConf.length} total)
                        </span>
                      </summary>
                      <div style={{ padding: "0 12px 12px" }}>{renderMatchGrid(extraHigh)}</div>
                    </details>
                  )}

                  {hiddenUnlocked && possible.length > 0 && (
                    <details className="ff-more-expander" open={highConf.length === 0}>
                      <summary>
                        <span>More Possible Matches ({possible.length} Low-Light &amp; Side Angles)</span>
                      </summary>
                      <div style={{ padding: "0 12px 12px" }}>{renderMatchGrid(possible)}</div>
                    </details>
                  )}

                  <div className="ff-dl-row">
                    <button type="button" className="ff-secondary-btn" onClick={handleDownloadCsv}>
                      Photo List (.csv)
                    </button>
                    <button
                      type="button"
                      className="ff-secondary-btn"
                      disabled={downloadingZip}
                      onClick={handleDownloadZip}
                    >
                      {downloadingZip ? "Packing ZIP..." : "Preview Photos (.zip)"}
                    </button>
                    {modeMeta?.drive_url && (
                      <a
                        className="ff-secondary-btn"
                        href={modeMeta.drive_url}
                        target="_blank"
                        rel="noopener noreferrer"
                        onClick={() =>
                          logEvent({
                            session_id: sessionId,
                            search_id: results.search_id,
                            event_name: "value_action",
                            mode: results.mode,
                            action_target: "drive_open",
                            utm_source: utmSource,
                          })
                        }
                      >
                        Open Drive Originals
                      </a>
                    )}
                  </div>

                  <ReviewGateCard
                    sessionId={sessionId}
                    searchId={results.search_id}
                    mode={results.mode}
                    utmSource={utmSource}
                    folderOptions={allFolders}
                    zeroMatch={false}
                    lockedExtraCount={lockedExtraCount}
                    shareUrl={shareUrl}
                    submittedMessage={reviewMsg}
                    onSubmitted={(msg) =>
                      setSubmittedReviews((prev) => ({ ...prev, [results.search_id]: msg }))
                    }
                  />

                  <details className="ff-details" style={{ marginBottom: 10 }}>
                    <summary>Missed a stage shot? Boost search from a confirmed match</summary>
                    <div className="ff-details-body">
                      <p className="bento-copy" style={{ fontSize: "0.82rem", marginTop: 0 }}>
                        Pick any photo below that is definitely you—FaceFind will re-scan using that photo&#39;s stage
                        lighting, outfit, and angle vector.
                      </p>
                      <div className="bento-grid-2" style={{ alignItems: "center" }}>
                        <select
                          className="ff-select"
                          value={boostIdx}
                          onChange={(e) => setBoostIdx(Number(e.target.value))}
                        >
                          {filteredMatches.map((m, i) => (
                            <option key={m.path} value={i}>
                              #{i + 1} · {m.folder} / {m.file_name} ({m.score_percent}%)
                            </option>
                          ))}
                        </select>
                        <button
                          type="button"
                          className="ff-secondary-btn"
                          disabled={boosting}
                          onClick={handleBoostFromMatch}
                        >
                          {boosting ? "Re-scanning..." : "Find More Like This"}
                        </button>
                      </div>
                    </div>
                  </details>

                  <div className="ff-glass-card">
                    <h3 style={{ margin: "0 0 10px" }}>Exact Folder &amp; File Names</h3>
                    <div className="ff-table-wrap">
                      <table className="ff-table">
                        <thead>
                          <tr>
                            <th>Rank</th>
                            <th>Tier</th>
                            <th>Event Folder</th>
                            <th>File Name</th>
                            <th>Confidence</th>
                          </tr>
                        </thead>
                        <tbody>
                          {filteredMatches.map((m, idx) => (
                            <tr key={m.path}>
                              <td>{idx + 1}</td>
                              <td>{m.tier === "best" ? "Best Match" : "Possible Match"}</td>
                              <td>{m.folder}</td>
                              <td>{m.file_name}</td>
                              <td>{m.score_percent}%</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </>
              )}

              <div className="ff-privacy-note">
                <b>Privacy &amp; DPDP Notice:</b> Selfies are processed strictly in memory (RAM) for facial matching and
                immediately discarded—FaceFind never stores uploaded photos, raw faces, IP addresses, or facial embeddings.
                Only anonymous event counts and reviews you submit are logged. To request deletion of a review, contact{" "}
                {config.privacy_contact}.
              </div>
            </section>
          )}

          <CulravCollage />
        </>
      )}

      <LightboxModal
        photos={visiblePhotos}
        index={lightboxIdx}
        onChangeIndex={(next) => setLightboxIdx(next)}
        onClose={() => setLightboxIdx(null)}
      />
    </>
  );
}

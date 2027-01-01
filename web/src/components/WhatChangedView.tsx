"use client";

import React, { useState } from "react";
import { NeuralDeepDive } from "./NeuralDeepDive";

const COMPARISON_ROWS = [
  {
    layer: "Face Detection",
    v1: "MTCNN (1024px single pass)",
    v2: "SCRFD-10G (1600px + 1024^2 dense + CLAHE rescue)",
  },
  {
    layer: "Alignment & Embedding",
    v1: "DeepFace TF Keras ArcFace (~750 MB RAM)",
    v2: "ONNX ArcFace R50 WebFace600K + Flip TTA (~300 MB RAM)",
  },
  {
    layer: "Query Robustness",
    v1: "Single raw photo embedding",
    v2: "1–3 angle prototype fusion + EXIF fix + quality gate",
  },
  {
    layer: "Storage & Search",
    v1: "45.5 MB .pkl + linear Python loop",
    v2: "11.50 MB float16 .npz + FAISS IndexFlatIP / IndexIVFFlat",
  },
  {
    layer: "Delivery & Scale",
    v1: "Local script + desktop popups",
    v2: "Streamlit Cloud + Vercel Edge UI / FastAPI ML split",
  },
];

export function WhatChangedView() {
  const [tab, setTab] = useState<"simple" | "specs">("simple");

  return (
    <div>
      <h2 style={{ margin: "0 0 4px" }}>What Changed Since Culrav &#39;25</h2>
      <p className="bento-copy" style={{ margin: "0 0 14px" }}>
        Engineering upgrades between last year&#39;s local script and today&#39;s mobile-first cloud &amp; Vercel architecture.
      </p>

      <div className="ff-res-metrics">
        <div className="ff-res-stat">
          <div className="ff-res-label">Indexed Faces</div>
          <div className="ff-res-val">12,658</div>
        </div>
        <div className="ff-res-stat">
          <div className="ff-res-label">Cloud RAM</div>
          <div className="ff-res-val">~300 MB (-60%)</div>
        </div>
        <div className="ff-res-stat">
          <div className="ff-res-label">Index Footprint</div>
          <div className="ff-res-val">11.5 MB (-75%)</div>
        </div>
        <div className="ff-res-stat">
          <div className="ff-res-label">Search Latency</div>
          <div className="ff-res-val">~1–15 ms</div>
        </div>
      </div>

      <div className="ff-tabs">
        <button type="button" className={`ff-tab-btn ${tab === "simple" ? "active" : ""}`} onClick={() => setTab("simple")}>
          Simple Breakdown
        </button>
        <button type="button" className={`ff-tab-btn ${tab === "specs" ? "active" : ""}`} onClick={() => setTab("specs")}>
          Engineering Comparison
        </button>
      </div>

      {tab === "simple" ? (
        <div className="bento-grid-2" style={{ marginBottom: 14 }}>
          <div className="bento-card">
            <div className="bento-kicker">Last Year · v1 (Culrav &#39;25)</div>
            <div className="bento-title">Local Laptop Prototype</div>
            <div className="bento-copy">
              • Used MTCNN + TensorFlow ArcFace (~750 MB RAM).
              <br />
              • Missed dark stage &amp; side-angle drama shots.
              <br />
              • Compared vectors sequentially over a 45.5 MB pickle file.
            </div>
          </div>
          <div className="bento-card" style={{ borderColor: "rgba(56, 189, 248, 0.35)" }}>
            <div className="bento-kicker">Today · v2 (FaceFind Engine)</div>
            <div className="bento-title">Mobile-First Cloud Architecture</div>
            <div className="bento-copy">
              • SCRFD-10G + CLAHE dark-stage rescue + Flip TTA + 3-angle probes.
              <br />
              • Compresses vectors ~75% into float16 .npz + FAISS retrieval.
              <br />
              • Client-side JPEG compression on Vercel + instant lightbox + 1-click ZIP.
            </div>
          </div>
        </div>
      ) : (
        <div className="ff-table-wrap" style={{ marginBottom: 14 }}>
          <table className="ff-table">
            <thead>
              <tr>
                <th>Layer</th>
                <th>v1 (Culrav &#39;25)</th>
                <th>v2 (FaceFind)</th>
              </tr>
            </thead>
            <tbody>
              {COMPARISON_ROWS.map((row) => (
                <tr key={row.layer}>
                  <td>
                    <b>{row.layer}</b>
                  </td>
                  <td>{row.v1}</td>
                  <td>{row.v2}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <NeuralDeepDive />
    </div>
  );
}

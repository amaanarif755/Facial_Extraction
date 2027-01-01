"use client";

import React, { useEffect, useRef, useState } from "react";

const STAGES = [
  {
    kicker: "LAYER 01",
    shortTitle: "EXIF + Tensor Scale",
    title: "Stage 1 · EXIF Auto-Rotation & Adaptive Tensor Scaling",
    text: "Raw 24–48 MP camera JPEGs are decoded with EXIF orientation correction and resized client-side before upload, normalizing to <= 1600px on the longest side while keeping distant crowd faces sharp.",
    math: "Input: X_raw in R^(H x W x 3)\nEXIF:  X' = Transpose(DraftJPEG(X_raw))\nScale: s = min(1, 1600 / max(H, W))",
  },
  {
    kicker: "LAYER 02",
    shortTitle: "SCRFD-10G Pyramid",
    title: "Stage 2 · SCRFD-10G Feature Pyramid + Dense Fallback",
    text: "SCRFD scans multi-scale feature pyramids to spot faces under dramatic stage lighting. Zero-hit wide shots automatically escalate to a dense 1024x1024 pass + CLAHE luminance rescue.",
    math: "Pass 1: det_size=(640, 640), tau=0.40\nPass 2: det_size=(1024, 1024), tau=0.32\nPass 3: CLAHE(L) luminance rescue",
  },
  {
    kicker: "LAYER 03",
    shortTitle: "5-Point Affine Grid",
    title: "Stage 3 · 5-Point Similarity Transform Alignment",
    text: "Using 5 detected facial landmarks (eyes, nose tip, mouth corners), an affine similarity transform warps tilted stage heads into a canonical 112x112 reference crop.",
    math: "M* = argmin || M * L_det - L_ref ||_2\nCrop: I_face = WarpAffine(X_in, M*)\nTensor: I_face in R^(112x112x3)",
  },
  {
    kicker: "LAYER 04",
    shortTitle: "ArcFace R50 + TTA",
    title: "Stage 4 · ArcFace ResNet-50 + Flip TTA",
    text: "A 50-layer ResNet trained with Additive Angular Margin Loss projects every face onto a 512-D unit hypersphere. Target selfies run through Flip Test-Time Augmentation and multi-angle fusion.",
    math: "e_tta = normalize(e_orig + ResNet50(flip(I_face)))\ne_multi = normalize(mean(e_front, e_left, e_right))",
  },
  {
    kicker: "LAYER 05",
    shortTitle: "FAISS Manifold",
    title: "Stage 5 · FAISS Inner-Product Vector Manifold",
    text: "Gallery vectors are L2-normalized and stored in float16 compressed .npz archives (~75% smaller than .pkl). Queries compute cosine similarity + cohort z-score calibration in milliseconds.",
    math: "cos(theta) = <e_query, e_gallery>  (||e||_2 = 1)\nd_cos = 1 - cos(theta)\nz = (sim - mu_bg) / sigma_bg >= 2.5",
  },
];

const LAYERS = [
  { name: "RGB Tensor", count: 5, x: 0.1 },
  { name: "SCRFD FPN", count: 7, x: 0.3 },
  { name: "Affine 112^2", count: 5, x: 0.5 },
  { name: "ArcFace R50", count: 8, x: 0.7 },
  { name: "FAISS 512-D", count: 4, x: 0.9 },
];

export function NeuralDeepDive() {
  const [activeLayer, setActiveLayer] = useState(0);
  const activeRef = useRef(0);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    activeRef.current = activeLayer;
  }, [activeLayer]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !canvas.parentElement) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const pulses = Array.from({ length: 18 }, (_, i) => ({
      seg: i % 4,
      t: Math.random(),
      speed: 0.005 + Math.random() * 0.006,
      fromIdx: Math.floor(Math.random() * 8),
      toIdx: Math.floor(Math.random() * 8),
    }));

    let w = 0;
    let h = 0;
    let tick = 0;
    let rafId = 0;

    function resize() {
      if (!canvas || !canvas.parentElement || !ctx) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = canvas.parentElement.clientWidth;
      h = canvas.parentElement.clientHeight;
      if (!w || !h) return;
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    const ro = new ResizeObserver(resize);
    ro.observe(canvas.parentElement);
    window.addEventListener("resize", resize);
    resize();

    function nodePos(layerIdx: number, nodeIdx: number) {
      const L = LAYERS[layerIdx];
      const padY = 26;
      const usableH = Math.max(40, h - padY * 2 - 14);
      const step = L.count > 1 ? usableH / (L.count - 1) : 0;
      const y = L.count > 1 ? padY + nodeIdx * step : h / 2;
      return { x: L.x * w, y };
    }

    function animate() {
      if (!ctx) return;
      tick += 0.02;
      if (w > 0 && h > 0) {
        const cur = activeRef.current;
        ctx.clearRect(0, 0, w, h);

        for (let li = 0; li < LAYERS.length - 1; li++) {
          const aL = LAYERS[li];
          const bL = LAYERS[li + 1];
          const highlightEdge = li === cur || li + 1 === cur;
          for (let i = 0; i < aL.count; i++) {
            const p1 = nodePos(li, i);
            for (let j = 0; j < bL.count; j++) {
              const p2 = nodePos(li + 1, j);
              ctx.strokeStyle = highlightEdge ? "rgba(41, 151, 255, 0.24)" : "rgba(255, 255, 255, 0.06)";
              ctx.lineWidth = highlightEdge ? 1.15 : 0.8;
              ctx.beginPath();
              ctx.moveTo(p1.x, p1.y);
              ctx.lineTo(p2.x, p2.y);
              ctx.stroke();
            }
          }
        }

        for (const p of pulses) {
          p.t += p.speed;
          if (p.t >= 1) {
            p.t = 0;
            p.seg = (p.seg + 1) % (LAYERS.length - 1);
            p.fromIdx = p.toIdx % LAYERS[p.seg].count;
            p.toIdx = Math.floor(Math.random() * LAYERS[p.seg + 1].count);
          }
          const p1 = nodePos(p.seg, p.fromIdx % LAYERS[p.seg].count);
          const p2 = nodePos(p.seg + 1, p.toIdx % LAYERS[p.seg + 1].count);
          const px = p1.x + (p2.x - p1.x) * p.t;
          const py = p1.y + (p2.y - p1.y) * p.t;
          ctx.fillStyle = p.seg === cur ? "#64d2ff" : "rgba(41, 151, 255, 0.85)";
          ctx.beginPath();
          ctx.arc(px, py, 2.4, 0, Math.PI * 2);
          ctx.fill();
        }

        for (let li = 0; li < LAYERS.length; li++) {
          const isAct = li === cur;
          for (let i = 0; i < LAYERS[li].count; i++) {
            const pt = nodePos(li, i);
            const pulseR = isAct ? 4.8 + Math.sin(tick * 2.2 + i) * 0.8 : 3.5;
            if (isAct) {
              ctx.fillStyle = "rgba(41, 151, 255, 0.22)";
              ctx.beginPath();
              ctx.arc(pt.x, pt.y, pulseR + 4.5, 0, Math.PI * 2);
              ctx.fill();
            }
            ctx.fillStyle = isAct ? "#2997ff" : "#d1d1d6";
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, pulseR, 0, Math.PI * 2);
            ctx.fill();
          }
          ctx.fillStyle = isAct ? "#64d2ff" : "#86868b";
          ctx.font = '600 10.5px "JetBrains Mono", monospace';
          ctx.textAlign = "center";
          ctx.fillText(LAYERS[li].name, LAYERS[li].x * w, h - 8);
        }
      }
      rafId = requestAnimationFrame(animate);
    }
    rafId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      window.removeEventListener("resize", resize);
    };
  }, []);

  const current = STAGES[activeLayer];

  return (
    <div className="ff-glass-card">
      <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", gap: 10, marginBottom: 12 }}>
        <div>
          <div className="bento-kicker">Under the Hood · Neural Architecture &amp; Vector Manifold</div>
          <h3 style={{ margin: "0 0 4px" }}>How FaceFind Sees Through 10,000+ Photos</h3>
          <div className="bento-copy">
            Interactive 5-stage inference pipeline—from RGB scaling and SCRFD pyramids to ArcFace 512-D cosine search.
          </div>
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 6, alignItems: "flex-start" }}>
          <span className="ff-funnel-pill">512-D Hypersphere</span>
          <span className="ff-funnel-pill">ONNX Runtime CPU</span>
          <span className="ff-funnel-pill">FAISS IndexFlatIP</span>
        </div>
      </div>

      <div
        style={{
          width: "100%",
          height: 196,
          borderRadius: 16,
          background: "radial-gradient(circle at 50% 50%, rgba(41,151,255,0.09), rgba(0,0,0,0.55) 75%)",
          border: "1px solid rgba(255,255,255,0.08)",
          overflow: "hidden",
          marginBottom: 12,
        }}
      >
        <canvas ref={canvasRef} style={{ width: "100%", height: "100%", display: "block" }} />
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(145px, 1fr))",
          gap: 8,
          marginBottom: 12,
        }}
      >
        {STAGES.map((st, idx) => (
          <button
            key={st.kicker}
            type="button"
            onClick={() => setActiveLayer(idx)}
            className="bento-card"
            style={{
              textAlign: "left",
              cursor: "pointer",
              padding: "10px 12px",
              borderColor: activeLayer === idx ? "rgba(41, 151, 255, 0.65)" : "rgba(255,255,255,0.08)",
              background: activeLayer === idx ? "rgba(41, 151, 255, 0.14)" : "rgba(255,255,255,0.03)",
            }}
          >
            <div className="bento-kicker" style={{ fontSize: "0.62rem" }}>
              {st.kicker}
            </div>
            <div style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "0.82rem", fontWeight: 700, color: "#f8fafc" }}>
              {st.shortTitle}
            </div>
          </button>
        ))}
      </div>

      <div className="bento-grid-2" style={{ alignItems: "center", background: "rgba(255,255,255,0.025)", borderRadius: 14, padding: 14, border: "1px solid rgba(255,255,255,0.08)" }}>
        <div>
          <div className="bento-title" style={{ fontSize: "0.96rem" }}>
            {current.title}
          </div>
          <div className="bento-copy" style={{ fontSize: "0.84rem" }}>
            {current.text}
          </div>
        </div>
        <pre
          style={{
            margin: 0,
            fontFamily: "'JetBrains Mono', monospace",
            fontSize: "0.72rem",
            lineHeight: 1.55,
            color: "#7dd3fc",
            background: "rgba(0,0,0,0.45)",
            border: "1px solid rgba(41, 151, 255, 0.22)",
            borderRadius: 12,
            padding: "10px 12px",
            overflowX: "auto",
          }}
        >
          {current.math}
        </pre>
      </div>
    </div>
  );
}

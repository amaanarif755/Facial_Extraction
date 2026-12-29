"""Apple-minimal dark glass hero, live pipeline visualizer, and neural deep-dive."""

from __future__ import annotations

import base64
import html
from functools import lru_cache
from pathlib import Path
from typing import Any

import streamlit.components.v1 as components

HERO_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap" rel="stylesheet">
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    background: transparent;
    color: #f8fafc;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  }

  .stage {
    position: relative;
    width: 100%;
    border-radius: 26px;
    background:
      radial-gradient(circle at 78% 12%, rgba(56, 189, 248, 0.14), transparent 48%),
      radial-gradient(circle at 18% 0%, rgba(41, 151, 255, 0.16), rgba(9, 12, 20, 0.96) 66%);
    border: 1px solid rgba(148, 163, 184, 0.16);
    overflow: hidden;
    padding: 30px 34px 26px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }

  canvas#mesh {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    opacity: 0.70;
  }

  .editorial-top {
    position: relative;
    z-index: 2;
    display: inline-flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    margin-bottom: 18px;
    opacity: 0;
    transform: translateY(14px);
    animation: riseIn 0.7s cubic-bezier(0.22, 1, 0.36, 1) 0.04s forwards;
  }

  .mhm-pill {
    display: inline-flex;
    align-items: center;
    padding: 5px 12px;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(125, 211, 252, 0.28);
    color: #7dd3fc;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 700;
    font-size: 12px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    border-radius: 999px;
    backdrop-filter: blur(12px);
  }

  .eyebrow-label {
    font-family: 'Inter', sans-serif;
    font-size: 13px;
    font-weight: 500;
    color: #94a3b8;
    letter-spacing: 0.01em;
  }

  .hero-content {
    position: relative;
    z-index: 2;
    max-width: 740px;
  }

  h1 {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    font-size: clamp(2.05rem, 4.4vw, 3.3rem);
    font-weight: 800;
    letter-spacing: -0.04em;
    line-height: 1.07;
    color: #f8fafc;
    opacity: 0;
    transform: translateY(20px) scale(0.98);
    animation: riseIn 0.8s cubic-bezier(0.22, 1, 0.36, 1) 0.14s forwards;
  }

  h1 .sky-accent {
    background: linear-gradient(90deg, #e0f2fe 0%, #7dd3fc 48%, #38bdf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }

  .lead {
    margin-top: 12px;
    font-size: 15px;
    line-height: 1.6;
    color: #94a3b8;
    max-width: 630px;
    opacity: 0;
    transform: translateY(16px);
    animation: riseIn 0.8s cubic-bezier(0.22, 1, 0.36, 1) 0.24s forwards;
  }

  .pipeline {
    position: relative;
    z-index: 2;
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin-top: 24px;
  }

  .step-card {
    background: rgba(255, 255, 255, 0.035);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 15px;
    padding: 13px 14px;
    backdrop-filter: blur(18px);
    opacity: 0;
    transform: translateY(20px) scale(0.96);
    transition: transform 0.35s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.3s ease, background 0.3s ease;
  }

  .step-card.visible {
    opacity: 1;
    transform: translateY(0) scale(1);
    transition: opacity 0.65s ease, transform 0.65s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.3s ease, background 0.3s ease;
  }

  .step-card:hover {
    transform: translateY(-4px) scale(1.02);
    background: rgba(56, 189, 248, 0.08);
    border-color: rgba(56, 189, 248, 0.42);
  }

  .step-num {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 10.5px;
    font-weight: 700;
    color: #7dd3fc;
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }

  .step-name {
    margin-top: 4px;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 13.5px;
    font-weight: 700;
    color: #f8fafc;
  }

  .step-desc {
    margin-top: 3px;
    font-size: 11.5px;
    color: #94a3b8;
  }

  @keyframes riseIn {
    to { opacity: 1; transform: translateY(0) scale(1); }
  }

  @media (max-width: 720px) {
    .stage { padding: 20px 18px 18px; border-radius: 20px; }
    .editorial-top { gap: 8px; margin-bottom: 14px; }
    .pipeline { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin-top: 16px; }
  }
</style>
</head>
<body>
  <div class="stage" id="stage">
    <canvas id="mesh"></canvas>

    <div class="editorial-top">
      <span class="mhm-pill">MHM</span>
      <span class="eyebrow-label">Culrav Photo Search</span>
    </div>

    <div class="hero-content">
      <h1>Your fest photos,<br/><span class="sky-accent">found in seconds.</span></h1>
      <p class="lead">
        Drop one selfie—FaceFind finds every photo you're in across thousands of fest frames
        so you never have to scroll through endless folders. Sab lite hai.
      </p>
    </div>

    <div class="pipeline" id="pipeline">
      <div class="step-card" style="transition-delay: 0.08s">
        <div class="step-num">Step 01</div>
        <div class="step-name">Add a Selfie</div>
        <div class="step-desc">Upload or snap with camera</div>
      </div>
      <div class="step-card" style="transition-delay: 0.16s">
        <div class="step-num">Step 02</div>
        <div class="step-name">Spot Every Face</div>
        <div class="step-desc">Works in stage lights &amp; crowds</div>
      </div>
      <div class="step-card" style="transition-delay: 0.24s">
        <div class="step-num">Step 03</div>
        <div class="step-name">Match Angles</div>
        <div class="step-desc">Finds side profiles &amp; candids</div>
      </div>
      <div class="step-card" style="transition-delay: 0.32s">
        <div class="step-num">Step 04</div>
        <div class="step-name">Download Fast</div>
        <div class="step-desc">One-click ZIP or exact filename</div>
      </div>
    </div>
  </div>

<script>
  function syncHeight() {
    try {
      if (window.frameElement) {
        const h = document.getElementById('stage').getBoundingClientRect().height;
        if (h > 100) window.frameElement.style.height = Math.ceil(h + 6) + 'px';
      }
    } catch (_) {}
  }
  const ro = new ResizeObserver(syncHeight);
  ro.observe(document.getElementById('stage'));
  window.addEventListener('load', syncHeight);

  const cards = document.querySelectorAll('.step-card');
  const observer = new IntersectionObserver((entries) => {
    entries.forEach((e) => { if (e.isIntersecting) e.target.classList.add('visible'); });
  }, { threshold: 0.1 });
  cards.forEach((c) => observer.observe(c));

  const canvas = document.getElementById('mesh');
  const ctx = canvas.getContext('2d');
  const stage = document.getElementById('stage');
  let w = 0, h = 0, mx = 0.5, my = 0.4, tx = 0.5, ty = 0.4;

  const nodes = Array.from({ length: 28 }, (_, i) => ({
    x: Math.random(),
    y: Math.random(),
    vx: (Math.random() - 0.5) * 0.00048,
    vy: (Math.random() - 0.5) * 0.00048,
    r: 1.4 + (i % 3) * 0.7
  }));

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    w = stage.clientWidth;
    h = stage.clientHeight;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    syncHeight();
  }
  window.addEventListener('resize', resize);
  stage.addEventListener('mousemove', (e) => {
    const rect = stage.getBoundingClientRect();
    tx = (e.clientX - rect.left) / rect.width;
    ty = (e.clientY - rect.top) / rect.height;
  });
  resize();

  function draw() {
    mx += (tx - mx) * 0.06;
    my += (ty - my) * 0.06;
    ctx.clearRect(0, 0, w, h);

    const grad = ctx.createRadialGradient(w * mx, h * my, 10, w * mx, h * my, Math.max(w, h) * 0.48);
    grad.addColorStop(0, 'rgba(56, 189, 248, 0.14)');
    grad.addColorStop(0.5, 'rgba(41, 151, 255, 0.05)');
    grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    for (const n of nodes) {
      n.x += n.vx; n.y += n.vy;
      if (n.x < 0.02 || n.x > 0.98) n.vx *= -1;
      if (n.y < 0.04 || n.y > 0.96) n.vy *= -1;
    }

    for (let i = 0; i < nodes.length; i++) {
      const a = nodes[i];
      const ax = a.x * w + (mx - 0.5) * 20;
      const ay = a.y * h + (my - 0.5) * 14;
      for (let j = i + 1; j < nodes.length; j++) {
        const b = nodes[j];
        const bx = b.x * w + (mx - 0.5) * 20;
        const by = b.y * h + (my - 0.5) * 14;
        const dist = Math.hypot(ax - bx, ay - by);
        if (dist < 130) {
          ctx.strokeStyle = `rgba(125, 211, 252, ${(1 - dist / 130) * 0.20})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(ax, ay);
          ctx.lineTo(bx, by);
          ctx.stroke();
        }
      }
      ctx.fillStyle = i % 5 === 0 ? 'rgba(125, 211, 252, 0.65)' : 'rgba(248, 250, 252, 0.48)';
      ctx.beginPath();
      ctx.arc(ax, ay, a.r, 0, Math.PI * 2);
      ctx.fill();
    }
    requestAnimationFrame(draw);
  }
  draw();
</script>
</body>
</html>
"""

NEURAL_DEEP_DIVE_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    background: transparent;
    color: #f5f5f7;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  }

  .lab-shell {
    border-radius: 26px;
    background: linear-gradient(180deg, rgba(16, 18, 26, 0.95) 0%, rgba(7, 8, 12, 0.98) 100%);
    border: 1px solid rgba(255, 255, 255, 0.09);
    padding: 26px 28px;
    position: relative;
  }

  .lab-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 12px;
    margin-bottom: 18px;
  }

  .lab-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #64d2ff;
    margin-bottom: 5px;
  }

  .lab-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: clamp(1.3rem, 2.5vw, 1.7rem);
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #f5f5f7;
  }

  .lab-sub {
    font-size: 13px;
    color: #86868b;
    max-width: 560px;
    margin-top: 5px;
    line-height: 1.45;
  }

  .spec-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }

  .spec-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    padding: 5px 10px;
    border-radius: 999px;
    background: rgba(41, 151, 255, 0.10);
    border: 1px solid rgba(41, 151, 255, 0.28);
    color: #70c0ff;
  }

  .net-wrap {
    position: relative;
    width: 100%;
    height: 205px;
    border-radius: 18px;
    background: radial-gradient(circle at 50% 50%, rgba(41,151,255,0.09), rgba(0,0,0,0.55) 75%);
    border: 1px solid rgba(255,255,255,0.08);
    overflow: hidden;
    margin-bottom: 16px;
  }

  canvas#nn {
    width: 100%;
    height: 100%;
    display: block;
  }

  .stage-tabs {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 8px;
    margin-bottom: 14px;
  }

  .stage-btn {
    text-align: left;
    cursor: pointer;
    padding: 10px 11px;
    border-radius: 13px;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    color: #a1a1a6;
    transition: all 0.25s cubic-bezier(0.22, 1, 0.36, 1);
  }

  .stage-btn:hover {
    background: rgba(255,255,255,0.06);
    transform: translateY(-2px);
  }

  .stage-btn.active {
    background: rgba(41, 151, 255, 0.13);
    border-color: rgba(41, 151, 255, 0.55);
    color: #f5f5f7;
    box-shadow: 0 8px 24px -10px rgba(41, 151, 255, 0.45);
  }

  .sb-kicker {
    font-family: 'JetBrains Mono', monospace;
    font-size: 9.5px;
    color: #2997ff;
    letter-spacing: 0.08em;
  }

  .sb-title {
    margin-top: 3px;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 12px;
    font-weight: 700;
  }

  .detail-panel {
    border-radius: 16px;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    padding: 16px 18px;
    display: grid;
    grid-template-columns: 1.45fr 1fr;
    gap: 16px;
    align-items: center;
  }

  .dp-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 15px;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 5px;
  }

  .dp-text {
    font-size: 13px;
    line-height: 1.55;
    color: #a1a1a6;
  }

  .dp-math {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    line-height: 1.6;
    color: #7dd3fc;
    background: rgba(0, 0, 0, 0.48);
    border: 1px solid rgba(41, 151, 255, 0.22);
    border-radius: 12px;
    padding: 11px 13px;
    overflow-x: auto;
  }

  @media (max-width: 820px) {
    .lab-shell { padding: 18px 16px; }
    .net-wrap { height: 170px; }
    .stage-tabs { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .detail-panel { grid-template-columns: 1fr; gap: 12px; }
  }
</style>
</head>
<body>
  <div class="lab-shell" id="lab-shell">
    <div class="lab-header">
      <div>
        <div class="lab-tag">Under the Hood · Neural Architecture &amp; Vector Manifold</div>
        <div class="lab-title">How FaceFind Sees Through 10,000+ Photos</div>
        <div class="lab-sub">
          An interactive look at the deep-learning pipeline—from raw RGB sensor tensors and multi-scale face pyramids
          to angular-margin hyperspheres and sub-millisecond vector indexing.
        </div>
      </div>
      <div class="spec-badges">
        <span class="spec-badge">512-D ℝ Hypersphere</span>
        <span class="spec-badge">ONNX Runtime CPU</span>
        <span class="spec-badge">FAISS IVF / FlatIP</span>
      </div>
    </div>

    <div class="net-wrap">
      <canvas id="nn"></canvas>
    </div>

    <div class="stage-tabs" id="tabs">
      <button class="stage-btn active" data-idx="0">
        <div class="sb-kicker">LAYER 01</div>
        <div class="sb-title">EXIF + Tensor Scale</div>
      </button>
      <button class="stage-btn" data-idx="1">
        <div class="sb-kicker">LAYER 02</div>
        <div class="sb-title">SCRFD-10G Pyramid</div>
      </button>
      <button class="stage-btn" data-idx="2">
        <div class="sb-kicker">LAYER 03</div>
        <div class="sb-title">5-Point Affine Grid</div>
      </button>
      <button class="stage-btn" data-idx="3">
        <div class="sb-kicker">LAYER 04</div>
        <div class="sb-title">ArcFace R50 + TTA</div>
      </button>
      <button class="stage-btn" data-idx="4">
        <div class="sb-kicker">LAYER 05</div>
        <div class="sb-title">FAISS Manifold</div>
      </button>
    </div>

    <div class="detail-panel" id="panel">
      <div>
        <div class="dp-title" id="dp-title"></div>
        <div class="dp-text" id="dp-text"></div>
      </div>
      <div class="dp-math" id="dp-math"></div>
    </div>
  </div>

<script>
  function syncHeight() {
    try {
      if (window.frameElement) {
        const h = document.getElementById('lab-shell').getBoundingClientRect().height;
        if (h > 100) window.frameElement.style.height = Math.ceil(h + 8) + 'px';
      }
    } catch (_) {}
  }

  const STAGES = [
    {
      title: "Stage 1 · EXIF Auto-Rotation & Adaptive Tensor Scaling",
      text: "Raw 24–48 MP camera JPEGs are decoded with DCT draft scaling and EXIF orientation correction so sideways phone selfies stay upright. Images normalize to <= 1600px on the longest side—cutting pixel load ~15x while keeping distant crowd faces sharp.",
      math: "Input: X_raw ∈ ℝ^(H×W×3)\\nEXIF:  X' = Transpose(DraftJPEG(X_raw))\\nScale: s = min(1, 1600 / max(H, W))\\nOut:   X_in ∈ ℝ^(H'×W'×3)"
    },
    {
      title: "Stage 2 · SCRFD-10G Feature Pyramid + Dense Fallback",
      text: "Sample and Computation Redistribution (SCRFD) scans multi-scale feature maps to detect faces across dramatic stage lighting and occlusion. If a crowded stage photo yields zero hits at 640x640, it automatically escalates to a 1024x1024 dense pass + CLAHE luminance boost.",
      math: "Pass 1: det_size=(640, 640), τ=0.40\\nPass 2: det_size=(1024, 1024), τ=0.32\\nPass 3: CLAHE(L) luminance rescue"
    },
    {
      title: "Stage 3 · 5-Point Similarity Transform Alignment",
      text: "Raw bounding boxes vary wildly with head tilt. Using 5 detected landmarks (left/right eyes, nose tip, mouth corners), an optimal similarity transform warps every face into a canonical 112x112 frontal reference frame.",
      math: "M* = argmin || M · L_det - L_ref ||₂\\nCrop: I_face = WarpAffine(X_in, M*)\\nTensor: I_face ∈ ℝ^(112×112×3)"
    },
    {
      title: "Stage 4 · ArcFace ResNet-50 (WebFace600K) + Flip TTA",
      text: "A 50-layer Residual Network trained with Additive Angular Margin Loss projects each aligned crop onto a 512-D unit hypersphere. Target selfies run through Test-Time Augmentation—averaging original and horizontally mirrored embeddings.",
      math: "L = -log( e^(s·cos(θ_y + m)) / Σ e^(·) )\\ne_orig = ResNet50(I_face)\\ne_tta  = normalize(e_orig + ResNet50(flip(I_face)))"
    },
    {
      title: "Stage 5 · FAISS Inner-Product Vector Manifold",
      text: "All face vectors are L2-normalized and stored in float16 compressed .npz archives (~80% smaller than .pkl). At query time, FAISS computes exact cosine similarity via IndexFlatIP (<2ms) or Voronoi clusters via IndexIVFFlat at 50,000+ faces.",
      math: "cos(θ) = ⟨e_query, e_gallery⟩  (||e||₂ = 1)\\nd_cos  = 1 - cos(θ) ∈ [0, 2]\\nN < 50k → IndexFlatIP | N ≥ 50k → IndexIVFFlat"
    }
  ];

  let activeLayer = 0;
  const btns = document.querySelectorAll('.stage-btn');
  const titleEl = document.getElementById('dp-title');
  const textEl = document.getElementById('dp-text');
  const mathEl = document.getElementById('dp-math');

  function selectStage(idx) {
    activeLayer = idx;
    btns.forEach((b, i) => b.classList.toggle('active', i === idx));
    titleEl.textContent = STAGES[idx].title;
    textEl.innerHTML = STAGES[idx].text;
    mathEl.innerHTML = STAGES[idx].math.replaceAll('\\n', '<br/>');
    syncHeight();
  }
  btns.forEach((b) => b.addEventListener('click', () => selectStage(Number(b.dataset.idx))));
  selectStage(0);

  const ro = new ResizeObserver(syncHeight);
  ro.observe(document.getElementById('lab-shell'));
  window.addEventListener('load', syncHeight);

  const canvas = document.getElementById('nn');
  const ctx = canvas.getContext('2d');
  const layers = [
    { name: 'RGB Tensor', count: 5, x: 0.10 },
    { name: 'SCRFD FPN', count: 7, x: 0.30 },
    { name: 'Affine 112²', count: 5, x: 0.50 },
    { name: 'ArcFace R50', count: 8, x: 0.70 },
    { name: 'FAISS 512-D', count: 4, x: 0.90 }
  ];

  const pulses = Array.from({ length: 18 }, (_, i) => ({
    seg: i % 4,
    t: Math.random(),
    speed: 0.005 + Math.random() * 0.006,
    fromIdx: Math.floor(Math.random() * 8),
    toIdx: Math.floor(Math.random() * 8)
  }));

  let w = 0, h = 0;
  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    w = canvas.parentElement.clientWidth;
    h = canvas.parentElement.clientHeight;
    if (!w || !h) return;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    syncHeight();
  }
  if (typeof ResizeObserver !== 'undefined' && canvas.parentElement) {
    new ResizeObserver(resize).observe(canvas.parentElement);
  }
  window.addEventListener('resize', resize);
  resize();

  function nodePos(layerIdx, nodeIdx) {
    const L = layers[layerIdx];
    const padY = 30;
    const usableH = h - padY * 2;
    const step = L.count > 1 ? usableH / (L.count - 1) : 0;
    const y = L.count > 1 ? padY + nodeIdx * step : h / 2;
    return { x: L.x * w, y };
  }

  let tick = 0;
  function animate() {
    tick += 0.02;
    ctx.clearRect(0, 0, w, h);

    for (let li = 0; li < layers.length - 1; li++) {
      const aL = layers[li], bL = layers[li + 1];
      const highlightEdge = (li === activeLayer || li + 1 === activeLayer);
      for (let i = 0; i < aL.count; i++) {
        const p1 = nodePos(li, i);
        for (let j = 0; j < bL.count; j++) {
          const p2 = nodePos(li + 1, j);
          ctx.strokeStyle = highlightEdge ? 'rgba(41, 151, 255, 0.22)' : 'rgba(255, 255, 255, 0.055)';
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
        p.seg = (p.seg + 1) % (layers.length - 1);
        p.fromIdx = p.toIdx % layers[p.seg].count;
        p.toIdx = Math.floor(Math.random() * layers[p.seg + 1].count);
      }
      const p1 = nodePos(p.seg, p.fromIdx % layers[p.seg].count);
      const p2 = nodePos(p.seg + 1, p.toIdx % layers[p.seg + 1].count);
      const px = p1.x + (p2.x - p1.x) * p.t;
      const py = p1.y + (p2.y - p1.y) * p.t;

      ctx.fillStyle = p.seg === activeLayer ? '#64d2ff' : 'rgba(41, 151, 255, 0.85)';
      ctx.beginPath();
      ctx.arc(px, py, 2.4, 0, Math.PI * 2);
      ctx.fill();
    }

    for (let li = 0; li < layers.length; li++) {
      const isAct = li === activeLayer;
      for (let i = 0; i < layers[li].count; i++) {
        const pt = nodePos(li, i);
        const pulseR = isAct ? 5.0 + Math.sin(tick * 2.2 + i) * 0.9 : 3.6;
        if (isAct) {
          ctx.fillStyle = 'rgba(41, 151, 255, 0.22)';
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, pulseR + 4.5, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.fillStyle = isAct ? '#2997ff' : '#d1d1d6';
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, pulseR, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = isAct ? '#64d2ff' : '#86868b';
      ctx.font = '600 10.5px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.fillText(layers[li].name, layers[li].x * w, h - 9);
    }

    requestAnimationFrame(animate);
  }
  animate();
</script>
</body>
</html>
"""


def _build_neural_svg(active_stage: int = 0, compact: bool = False) -> str:
    """Return an animated SVG neural-network graph with live firing synapses."""
    # 5 layers matching FaceFind pipeline: Input -> EXIF/1600 -> SCRFD -> ArcFace 512-D -> FAISS
    xs = [44, 152, 260, 368, 476]
    counts = [3, 4, 5, 4, 3]
    labels = ["Selfie", "EXIF 1600", "SCRFD FPN", "ArcFace 512D", "FAISS"]
    height = 126 if compact else 186
    pad_y = 22 if compact else 28
    usable_h = height - pad_y * 2 - 18

    def pts(li: int) -> list[tuple[float, float]]:
        c = counts[li]
        step = usable_h / max(1, c - 1)
        return [(xs[li], pad_y + i * step) for i in range(c)]

    edges = []
    for li in range(len(xs) - 1):
        p_a = pts(li)
        p_b = pts(li + 1)
        is_hot = active_stage > 0 and (li + 1 == active_stage or li == active_stage - 1)
        is_done = active_stage > li + 1
        stroke = (
            "rgba(56, 189, 248, 0.72)"
            if is_hot
            else ("rgba(48, 209, 88, 0.36)" if is_done else "rgba(125, 211, 252, 0.16)")
        )
        cls = "synapse-flow active" if is_hot else "synapse-flow"
        sw = "1.5" if is_hot else "0.9"
        for x1, y1 in p_a:
            for x2, y2 in p_b:
                edges.append(
                    f'<line x1="{x1}" y1="{y1:.1f}" x2="{x2}" y2="{y2:.1f}" '
                    f'stroke="{stroke}" stroke-width="{sw}" class="{cls}" />'
                )

    nodes = []
    for li in range(len(xs)):
        is_cur = active_stage == li + 1
        is_done = active_stage > li + 1
        fill = "#30d158" if is_done else ("#38bdf8" if is_cur else "#7dd3fc")
        glow = "rgba(48,209,88,0.28)" if is_done else ("rgba(56,189,248,0.35)" if is_cur else "rgba(125,211,252,0.14)")
        r = "5.2" if is_cur else "3.8"
        for idx, (nx, ny) in enumerate(pts(li)):
            delay = f"{(li * 0.25 + idx * 0.12):.2f}s"
            nodes.append(
                f'<circle cx="{nx}" cy="{ny:.1f}" r="8.5" fill="{glow}" '
                f'class="nn-node-pulse" style="animation-delay:{delay}" />'
            )
            nodes.append(f'<circle cx="{nx}" cy="{ny:.1f}" r="{r}" fill="{fill}" />')
        lbl_color = "#7dd3fc" if is_cur else ("#30d158" if is_done else "#94a3b8")
        nodes.append(
            f'<text x="{xs[li]}" y="{height - 5}" text-anchor="middle" '
            f'fill="{lbl_color}" font-family="JetBrains Mono, monospace" font-size="9.5">{labels[li]}</text>'
        )

    return (
        f'<svg viewBox="0 0 520 {height}" width="100%" height="{height}" '
        f'xmlns="http://www.w3.org/2000/svg">{"".join(edges)}{"".join(nodes)}</svg>'
    )


def build_live_pipeline_html(active_stage: int, stats: dict[str, Any] | None = None) -> str:
    """Return animated SVG neural-network + 4-stage HTML for the live inference pipeline."""
    s = stats or {}
    raw_mb = s.get("raw_mb")
    opt_mb = s.get("optimized_mb")
    photos_done = s.get("photos_done", 0)
    photos_total = s.get("photos_total", 0)
    faces_found = s.get("faces_detected", 0)
    vectors_total = s.get("vectors_total", faces_found)
    search_ms = s.get("search_ms")
    current_file = html.escape(str(s.get("current_file", "")))

    if raw_mb is not None and opt_mb is not None:
        stage1_detail = f"{raw_mb} MB → {opt_mb} MB optimized"
    elif photos_total:
        stage1_detail = f"Orient &amp; scale · {photos_done}/{photos_total} ready"
    else:
        stage1_detail = "EXIF orient &amp; adaptive scale"

    if photos_total:
        stage2_detail = f"{faces_found} face(s) spotted across {photos_done}/{photos_total}"
    elif current_file:
        stage2_detail = f"Scanning {current_file}..."
    else:
        stage2_detail = "Scanning photos for all faces"

    stage3_detail = (
        f"Aligned &amp; mapped ({faces_found} faces)"
        if faces_found
        else "5-point align + 512-D embedding"
    )

    if search_ms is not None:
        stage4_detail = f"Matched in {search_ms:.1f} ms"
    elif vectors_total:
        stage4_detail = "Comparing facial geometry..."
    else:
        stage4_detail = "FAISS cosine similarity match"

    steps = [
        ("Stage 01", "EXIF + Tensor Resize", stage1_detail),
        ("Stage 02", "SCRFD Face Detection", stage2_detail),
        ("Stage 03", "Align + ArcFace 512-D", stage3_detail),
        ("Stage 04", "FAISS Vector Search", stage4_detail),
    ]

    cards_html = []
    for idx, (kicker, name, detail) in enumerate(steps, start=1):
        if active_stage > idx:
            cls, status_txt = "lp-step done", "Complete"
        elif active_stage == idx:
            cls, status_txt = "lp-step active", "Running"
        else:
            cls, status_txt = "lp-step", "Queued"

        cards_html.append(
            f'<div class="{cls}">'
            f'<div class="lp-status"><span class="lp-dot"></span>{kicker} · {status_txt}</div>'
            f'<div class="lp-name">{name}</div>'
            f'<div class="lp-detail">{detail}</div>'
            f"</div>"
        )

    headline = (
        "Neural Pipeline Complete · Ready"
        if active_stage >= 5
        else f"Neural Pipeline Active · {current_file or 'Processing...'}"
    )
    meta = "SCRFD · ArcFace 512-D · FAISS"
    nn_svg = _build_neural_svg(active_stage=active_stage, compact=True)

    return (
        '<div class="live-pipe-shell">'
        '<div class="live-pipe-head">'
        f'<div class="live-pipe-title">{headline}</div>'
        f'<div class="live-pipe-meta">{meta}</div>'
        "</div>"
        f'<div class="nn-live-bar">{nn_svg}</div>'
        f'<div class="live-pipe-grid">{"".join(cards_html)}</div>'
        "</div>"
    )


def render_apple_hero() -> None:
    """Render the auto-height native HTML/CSS hero card so it never overlaps on mobile."""
    import streamlit as st

    gh_icon = (
        '<svg viewBox="0 0 16 16" aria-hidden="true">'
        '<path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 '
        '0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.'
        '63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 '
        '0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 '
        '2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 '
        '3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8Z"/>'
        "</svg>"
    )
    hero_html = "\n".join(
        [
            '<div class="ff-hero-stage">',
            '<div class="ff-hero-top">',
            '<div class="ff-hero-top-left">',
            '<a class="ff-github-pill" href="https://github.com/amaanarif755" target="_blank" rel="noopener noreferrer" title="GitHub: @amaanarif755">',
            gh_icon,
            '<span>amaanarif755</span>',
            "</a>",
            '<span class="ff-eyebrow">Culrav Photo Search</span>',
            "</div>",
            '<span class="ff-culrav26-callout"><span class="ff-culrav26-callout-dot"></span><span class="ff-culrav26-callout-text">Upcoming · Culrav &#39;26</span></span>',
            "</div>",
            '<div class="ff-hero-title" role="heading" aria-level="1">Media House of MNNIT (MHM)<br/>Leftover Work <span class="ff-hero-emoji">😝</span></div>',
            '<p class="ff-hero-lead">',
            "Your fest photos, found in seconds. Drop one selfie—FaceFind scans thousands of fest frames "
            "so you stop looking like a background NPC.",
            '<span class="ff-sab-lite">Sab lite hai.</span>',
            "</p>",
            '<div class="ff-step-grid">',
            '<div class="ff-step-card"><div class="ff-step-num">Step 01</div><div class="ff-step-name">Pick Your Fest</div><div class="ff-step-desc">Select Culrav &#39;25 (or &#39;26 Soon)</div></div>',
            '<div class="ff-step-card"><div class="ff-step-num">Step 02</div><div class="ff-step-name">Upload Your Angles</div><div class="ff-step-desc">Add Front, Left &amp; Right selfies</div></div>',
            '<div class="ff-step-card"><div class="ff-step-num">Step 03</div><div class="ff-step-name">Neural Search</div><div class="ff-step-desc">Model scans thousands of stage shots</div></div>',
            '<div class="ff-step-card"><div class="ff-step-num">Step 04</div><div class="ff-step-name">Get Photos &amp; CSV</div><div class="ff-step-desc">Download .zip previews &amp; file list</div></div>',
            "</div>",
            "</div>",
        ]
    )
    st.markdown(hero_html, unsafe_allow_html=True)


@lru_cache(maxsize=1)
def _load_culrav_mosaic_cards() -> tuple[tuple[str, str, str], ...]:
    """Load and base64-encode the 12 dynamic Culrav Bento frames once per process."""
    specs = (
        ("sample_data/hero_mosaic/01_stage_call.jpg", "Natyamanch · Stage", "slot-1 featured"),
        ("sample_data/hero_mosaic/02_crimson_act.jpg", "Crimson Ensemble", "slot-2"),
        ("sample_data/hero_mosaic/03_duologue.jpg", "Stage Duologue", "slot-3"),
        ("sample_data/hero_mosaic/04_mono_sync.jpg", "Monochrome Sync", "slot-4"),
        ("sample_data/hero_mosaic/05_classical.jpg", "Desi Sync · Grace", "slot-5"),
        ("sample_data/hero_mosaic/06_bhangra.jpg", "Bhangra Finale", "slot-6"),
        ("sample_data/hero_mosaic/07_dsc_0275.jpg", "Nukkad · Spotlight", "slot-7 featured"),
        ("sample_data/hero_mosaic/08_silhouette.jpg", "Shadow Theatre", "slot-8"),
        ("sample_data/hero_mosaic/09_crimson.jpg", "Crimson Stage", "slot-9"),
        ("sample_data/hero_mosaic/10_dance.jpg", "Stage Ensemble", "slot-10"),
        ("sample_data/hero_mosaic/11_mhm_lens.jpg", "Behind the Lens", "slot-11"),
        ("sample_data/hero_mosaic/12_neon_split.jpg", "Dual-Tone Act", "slot-12"),
    )
    cards: list[tuple[str, str, str]] = []
    for rel_path, label, slot_cls in specs:
        p = Path(rel_path)
        if p.is_file():
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            cards.append((f"data:image/jpeg;base64,{b64}", label, slot_cls))
    return tuple(cards)


def render_culrav_collage() -> None:
    """Render an asymmetric dynamic Bento photo showcase on the landing page."""
    import streamlit as st

    cards = _load_culrav_mosaic_cards()
    if not cards:
        return

    card_html = "".join(
        f'<div class="ff-mosaic-card {slot_cls}" style="--stagger:{idx * 0.07:.2f}s;">'
        f'<img class="ff-mosaic-img" src="{uri}" alt="{html.escape(label)}" loading="lazy" />'
        f'<div class="ff-mosaic-tag"><span>{html.escape(label)}</span><span class="ff-mosaic-dot"></span></div>'
        f"</div>"
        for idx, (uri, label, slot_cls) in enumerate(cards)
    )

    st.markdown(
        f"""
        <div class="ff-mosaic-wrap">
          <div class="ff-mosaic-head">
            <span class="ff-mosaic-kicker">Culrav Moments · Through the Lens</span>
            <span class="ff-mosaic-sub">Live drama, stage lights &amp; unfiltered energy</span>
          </div>
          <div class="ff-mosaic-strip">
            {card_html}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_mid_neural_card() -> None:
    """Render an animated SVG neural-network topology card for the mid-right section."""
    import streamlit as st

    svg = _build_neural_svg(active_stage=3, compact=False)
    st.markdown(
        f"""
        <div class="nn-mid-card">
          <div class="bento-kicker">Live Neural Topology</div>
          <div class="nn-mid-title">512-D Hypersphere Pipeline</div>
          <div class="nn-mid-sub">
            Every uploaded photo fires through SCRFD detection, 5-point alignment, ArcFace ResNet-50, and FAISS retrieval.
          </div>
          {svg}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_old_vs_new_section() -> None:
    """Render a clean Apple-minimal comparison of what changed since Culrav '25."""
    import pandas as pd
    import streamlit as st

    st.markdown("### What Changed Since Culrav '25")
    st.caption(
        "What changed under the hood between last year's local script and today's mobile-first cloud engine."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Stage Recall (Pratibimb)", "10 / 14", delta="+900% vs single PFP")
    k2.metric("Cloud RAM Footprint", "~299 MB", delta="-60% vs TensorFlow")
    k3.metric("Vector Archive Size", "9.4 MB", delta="-79% vs 45.5 MB .pkl")
    k4.metric("Search Latency", "~1 ms", delta="FAISS inner-product")

    tab_simple, tab_specs = st.tabs(["✨ Simple Breakdown", "⚙️ Engineering Comparison"])

    with tab_simple:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                """
                <div class="bento-card">
                  <div class="bento-kicker">Last Year · v1 (Culrav '25)</div>
                  <div class="bento-title">Local Laptop Prototype</div>
                  <div class="bento-copy">
                    • Used <b>MTCNN + TensorFlow ArcFace</b> (~750 MB RAM, too heavy for free Cloud).<br/>
                    • Missed dark stage &amp; side-angle drama shots or skipped frames completely.<br/>
                    • Compared vectors one-by-one in a Python loop over a <b>45.5 MB</b> pickle file.<br/>
                    • Required running a local notebook with desktop popups and manual Drive copy-paste.
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                """
                <div class="bento-card" style="border-color: rgba(56, 189, 248, 0.35);">
                  <div class="bento-kicker">Today · v2 (FaceFind Engine)</div>
                  <div class="bento-title">Mobile-First Cloud Architecture</div>
                  <div class="bento-copy">
                    • Uses <b>SCRFD-10G + CLAHE dark-stage rescue</b>, detecting 24/24 faces across 14 stage photos.<br/>
                    • Runs <b>ONNX ArcFace ResNet-50 + Flip TTA</b> in ~299 MB RAM with live selfie quality checks.<br/>
                    • Compresses archives <b>~80% (9.4 MB .npz)</b> and searches via <b>FAISS</b> in ~1 ms.<br/>
                    • Built for phones: camera selfie, live pipeline animation, bounding boxes &amp; 1-click ZIP.
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_specs:
        df = pd.DataFrame(
            [
                {
                    "Layer": "Face Detection",
                    "v1 (Culrav '25)": "MTCNN (1024px single pass)",
                    "v2 (FaceFind)": "SCRFD-10G (1600px + 1024² dense + CLAHE rescue)",
                },
                {
                    "Layer": "Face Alignment & Embedding",
                    "v1 (Culrav '25)": "DeepFace TF Keras ArcFace (~750 MB RAM)",
                    "v2 (FaceFind)": "ONNX ArcFace R50 WebFace600K + Flip TTA (~299 MB RAM)",
                },
                {
                    "Layer": "Query Robustness",
                    "v1 (Culrav '25)": "Single raw photo embedding",
                    "v2 (FaceFind)": "1–3 angle prototype fusion + EXIF fix + quality gate",
                },
                {
                    "Layer": "Storage & Search",
                    "v1 (Culrav '25)": "45.5 MB .pkl + linear Python loop",
                    "v2 (FaceFind)": "9.4 MB float16 .npz + FAISS IndexFlatIP / IndexIVFFlat",
                },
                {
                    "Layer": "Preview & Delivery",
                    "v1 (Culrav '25)": "Local copy to My_Matches + Drive filename table",
                    "v2 (FaceFind)": "SQLite preview packs + face boxes + 1-click .zip & .csv",
                },
            ]
        )
        st.dataframe(df, width="stretch", hide_index=True)


def render_neural_deep_dive() -> None:
    """Render the responsive bottom Neural Network architecture explorer without clipping."""
    components.html(NEURAL_DEEP_DIVE_HTML, height=780, scrolling=True)


CLIPBOARD_PASTE_BRIDGE_HTML = """
<div class="ff-paste-bridge-hook" style="display:none;height:0;overflow:hidden;"></div>
<script>
(function () {
  try {
    const pWin = window;
    const doc = document;
    if (!doc) return;

    function getDropzones() {
      return Array.from(doc.querySelectorAll('[data-testid="stFileUploaderDropzone"]'));
    }

    function setActiveDropzone(dz) {
      getDropzones().forEach((el) => el.classList.remove("ff-paste-target"));
      if (dz) {
        dz.classList.add("ff-paste-target");
        pWin.__ffActiveDropzone = dz;
      }
    }

    function pickTargetDropzone() {
      const zones = getDropzones();
      if (!zones.length) return null;
      if (pWin.__ffActiveDropzone && doc.contains(pWin.__ffActiveDropzone)) {
        return pWin.__ffActiveDropzone;
      }
      const empty = zones.find((dz) => {
        const host = dz.closest('[data-testid="stFileUploader"]');
        return host && !host.querySelector('[data-testid="stFileUploaderFile"]');
      });
      return empty || zones[0];
    }

    function dispatchImagesToDropzone(dz, files) {
      if (!dz || !files || !files.length) return false;
      const input = dz.querySelector('input[data-testid="stFileUploaderDropzoneInput"], input[type="file"]');
      const allowMultiple = Boolean(input && input.multiple);
      const selected = allowMultiple ? Array.from(files) : [files[0]];

      const dt = new DataTransfer();
      selected.forEach((f, idx) => {
        const ext = (f.type && f.type.split("/")[1]) || "png";
        const fname = f.name && f.name !== "image.png" ? f.name : `pasted_photo_${Date.now()}_${idx}.${ext}`;
        const named = new File([f], fname, { type: f.type || "image/png" });
        dt.items.add(named);
      });

      if (input) {
        const filesSetter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "files")?.set;
        if (filesSetter) {
          filesSetter.call(input, dt.files);
        } else {
          input.files = dt.files;
        }
        input.dispatchEvent(new Event("change", { bubbles: true }));
        return true;
      }

      dz.dispatchEvent(new DragEvent("dragenter", { bubbles: true, cancelable: true, dataTransfer: dt }));
      dz.dispatchEvent(new DragEvent("drop", { bubbles: true, cancelable: true, dataTransfer: dt }));
      return true;
    }

    function decorateDropzones() {
      getDropzones().forEach((dz) => {
        if (!dz.dataset.ffBound) {
          dz.dataset.ffBound = "1";
          dz.addEventListener("mouseenter", () => setActiveDropzone(dz));
          dz.addEventListener("click", () => setActiveDropzone(dz));
          dz.addEventListener("dragenter", () => {
            setActiveDropzone(dz);
            dz.classList.add("ff-drag-over");
          });
          dz.addEventListener("dragover", () => dz.classList.add("ff-drag-over"));
          dz.addEventListener("dragleave", () => dz.classList.remove("ff-drag-over"));
          dz.addEventListener("drop", () => dz.classList.remove("ff-drag-over"));
        }

        const hintEl = dz.querySelector(
          '[data-testid="stFileUploaderDropzoneInstructions"] small, [data-testid="stFileUploaderDropzoneInstructions"] span:last-child'
        );
        if (hintEl && /per file/i.test(hintEl.textContent || "")) {
          hintEl.textContent = "Drop photo or Ctrl+V";
        }

        if (!dz.querySelector(".ff-paste-btn")) {
          const btn = doc.createElement("button");
          btn.type = "button";
          btn.className = "ff-paste-btn";
          btn.textContent = "Paste";
          btn.title = "Paste a copied photo (or press Ctrl+V)";
          btn.addEventListener("click", async (ev) => {
            ev.preventDefault();
            ev.stopPropagation();
            setActiveDropzone(dz);
            try {
              if (pWin.navigator && pWin.navigator.clipboard && pWin.navigator.clipboard.read) {
                const items = await pWin.navigator.clipboard.read();
                const imgFiles = [];
                for (const item of items) {
                  const imgType = item.types.find((t) => t.startsWith("image/"));
                  if (imgType) {
                    const blob = await item.getType(imgType);
                    imgFiles.push(new File([blob], `pasted_${Date.now()}.png`, { type: imgType }));
                  }
                }
                if (imgFiles.length) {
                  dispatchImagesToDropzone(dz, imgFiles);
                  btn.textContent = "Pasted";
                  setTimeout(() => { btn.textContent = "Paste"; }, 1600);
                  return;
                }
                btn.textContent = "No image copied";
                setTimeout(() => { btn.textContent = "Paste"; }, 1800);
                return;
              }
            } catch (_) {}
            btn.textContent = "Press Ctrl+V";
            setTimeout(() => { btn.textContent = "Paste"; }, 2200);
          });
          dz.appendChild(btn);
        }
      });
    }

    if (!pWin.__ffPasteListenerAttached) {
      pWin.__ffPasteListenerAttached = true;
      doc.addEventListener("paste", (ev) => {
        const items = ev.clipboardData && ev.clipboardData.items;
        if (!items) return;
        const imgFiles = [];
        for (const item of items) {
          if (item.kind === "file" && item.type.startsWith("image/")) {
            const file = item.getAsFile();
            if (file) imgFiles.push(file);
          }
        }
        if (!imgFiles.length) return;
        const target = pickTargetDropzone();
        if (target && dispatchImagesToDropzone(target, imgFiles)) {
          ev.preventDefault();
          setActiveDropzone(target);
        }
      });

      const obs = new MutationObserver(() => decorateDropzones());
      obs.observe(doc.body, { childList: true, subtree: true });
    }

    decorateDropzones();
  } catch (_) {}
})();
</script>
"""


def render_clipboard_paste_bridge() -> None:
    """Attach live Drag & Drop + Ctrl+V / Paste buttons directly to all file uploaders."""
    import streamlit as st

    st.html(CLIPBOARD_PASTE_BRIDGE_HTML, unsafe_allow_javascript=True)


LIGHTBOX_BRIDGE_HTML = """
<div class="ff-lightbox-hook" style="display:none;height:0;overflow:hidden;"></div>
<script>
(function () {
  try {
    const win = window;
    const doc = document;
    if (!doc || !doc.body) return;

    function ensureModal() {
      let modal = doc.getElementById("ff-lightbox");
      if (modal) return modal;

      modal = doc.createElement("div");
      modal.id = "ff-lightbox";
      modal.setAttribute("role", "dialog");
      modal.setAttribute("aria-modal", "true");
      modal.setAttribute("aria-label", "Photo preview");
      modal.innerHTML =
        '<div class="ff-lb-top">' +
          '<div class="ff-lb-info">' +
            '<div class="ff-lb-caption" id="ff-lb-caption"></div>' +
            '<div class="ff-lb-count" id="ff-lb-count"></div>' +
          "</div>" +
          '<div class="ff-lb-actions">' +
            '<a class="ff-lb-save" id="ff-lb-save" href="#" download="facefind_photo.jpg">&#8595; Save</a>' +
            '<button type="button" class="ff-lb-close" id="ff-lb-close" aria-label="Close zoomed photo">&#10005;</button>' +
          "</div>" +
        "</div>" +
        '<div class="ff-lb-stage" id="ff-lb-stage">' +
          '<button type="button" class="ff-lb-nav ff-lb-prev" id="ff-lb-prev" aria-label="Previous photo">&#8249;</button>' +
          '<img class="ff-lb-img" id="ff-lb-img" src="" alt="Matched photo" />' +
          '<button type="button" class="ff-lb-nav ff-lb-next" id="ff-lb-next" aria-label="Next photo">&#8250;</button>' +
          '<div class="ff-lb-hint">Tap &#10005;, swipe down, or tap background to close</div>' +
        "</div>";
      doc.body.appendChild(modal);

      const closeBtn = modal.querySelector("#ff-lb-close");
      const stageEl = modal.querySelector("#ff-lb-stage");
      const prevBtn = modal.querySelector("#ff-lb-prev");
      const nextBtn = modal.querySelector("#ff-lb-next");
      const saveBtn = modal.querySelector("#ff-lb-save");

      function closeModal() {
        modal.classList.remove("open");
        doc.body.style.overflow = "";
      }

      function showAt(idx) {
        const cards = win.__ffLightboxCards || [];
        if (!cards.length) return;
        const safeIdx = ((idx % cards.length) + cards.length) % cards.length;
        win.__ffLightboxIdx = safeIdx;
        const card = cards[safeIdx];
        const imgEl = card.querySelector("img");
        const lbImg = modal.querySelector("#ff-lb-img");
        const lbCap = modal.querySelector("#ff-lb-caption");
        const lbCnt = modal.querySelector("#ff-lb-count");
        const capTxt = card.getAttribute("data-ff-caption") || "";
        const srcVal = imgEl ? (imgEl.getAttribute("src") || "") : "";
        if (lbImg && imgEl) {
          lbImg.src = srcVal;
          lbImg.alt = capTxt || "Matched photo";
        }
        if (saveBtn && srcVal) {
          saveBtn.setAttribute("href", srcVal);
          const cleanName = (capTxt.split("/").pop() || "facefind_photo.jpg").trim();
          saveBtn.setAttribute("download", cleanName || "facefind_photo.jpg");
        }
        if (lbCap) {
          lbCap.textContent = capTxt;
        }
        if (lbCnt) {
          const score = card.getAttribute("data-ff-score") || "";
          lbCnt.textContent = (score ? score + " · " : "") + (safeIdx + 1) + " / " + cards.length;
        }
        const multi = cards.length > 1;
        if (prevBtn) prevBtn.style.display = multi ? "inline-flex" : "none";
        if (nextBtn) nextBtn.style.display = multi ? "inline-flex" : "none";
      }

      win.__ffOpenLightboxAt = function (cards, idx) {
        win.__ffLightboxCards = cards;
        showAt(idx);
        modal.classList.add("open");
        doc.body.style.overflow = "hidden";
      };
      win.__ffCloseLightbox = closeModal;
      win.__ffShowLightboxAt = showAt;

      if (closeBtn) {
        closeBtn.addEventListener("click", (ev) => {
          ev.preventDefault();
          ev.stopPropagation();
          closeModal();
        });
      }
      if (stageEl) {
        stageEl.addEventListener("click", (ev) => {
          if (ev.target === stageEl) {
            closeModal();
          }
        });
      }
      modal.addEventListener("click", (ev) => {
        if (ev.target === modal) {
          closeModal();
        }
      });
      if (prevBtn) {
        prevBtn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          showAt((win.__ffLightboxIdx || 0) - 1);
        });
      }
      if (nextBtn) {
        nextBtn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          showAt((win.__ffLightboxIdx || 0) + 1);
        });
      }

      let touchStartX = 0;
      let touchStartY = 0;
      modal.addEventListener("touchstart", (ev) => {
        if (ev.touches && ev.touches.length === 1) {
          touchStartX = ev.touches[0].clientX;
          touchStartY = ev.touches[0].clientY;
        }
      }, { passive: true });
      modal.addEventListener("touchend", (ev) => {
        if (!ev.changedTouches || ev.changedTouches.length !== 1) return;
        const dx = ev.changedTouches[0].clientX - touchStartX;
        const dy = ev.changedTouches[0].clientY - touchStartY;
        if (dy > 70 && Math.abs(dy) > Math.abs(dx)) {
          closeModal();
        } else if (Math.abs(dx) > 55 && Math.abs(dx) > Math.abs(dy)) {
          showAt((win.__ffLightboxIdx || 0) + (dx < 0 ? 1 : -1));
        }
      }, { passive: true });

      return modal;
    }

    ensureModal();

    if (!win.__ffLightboxBound) {
      win.__ffLightboxBound = true;
      doc.addEventListener("click", (ev) => {
        const card = ev.target && ev.target.closest ? ev.target.closest(".ff-gallery-card") : null;
        if (!card) return;
        ev.preventDefault();
        const modal = ensureModal();
        const allCards = Array.from(doc.querySelectorAll(".ff-gallery-card"));
        const idx = Math.max(0, allCards.indexOf(card));
        if (modal && typeof win.__ffOpenLightboxAt === "function") {
          win.__ffOpenLightboxAt(allCards, idx);
        }
      });

      doc.addEventListener("keydown", (ev) => {
        const modal = doc.getElementById("ff-lightbox");
        if (!modal || !modal.classList.contains("open")) return;
        if (ev.key === "Escape") {
          win.__ffCloseLightbox && win.__ffCloseLightbox();
        } else if (ev.key === "ArrowLeft") {
          win.__ffShowLightboxAt && win.__ffShowLightboxAt((win.__ffLightboxIdx || 0) - 1);
        } else if (ev.key === "ArrowRight") {
          win.__ffShowLightboxAt && win.__ffShowLightboxAt((win.__ffLightboxIdx || 0) + 1);
        }
      });
    }
  } catch (_) {}
})();
</script>
"""


def render_lightbox_bridge() -> None:
    """Attach an interactive fullscreen lightbox with bright X close & swipe navigation."""
    import streamlit as st

    st.html(LIGHTBOX_BRIDGE_HTML, unsafe_allow_javascript=True)

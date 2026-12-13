"""Apple-style kinetic hero and bottom interactive Neural Network deep-dive showcase."""

from __future__ import annotations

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
    color: #f5f5f7;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    overflow: hidden;
  }

  .stage {
    position: relative;
    width: 100%;
    min-height: 355px;
    border-radius: 26px;
    background: radial-gradient(circle at 50% 0%, rgba(41,151,255,0.16), rgba(10,10,13,0.96) 62%);
    border: 1px solid rgba(255,255,255,0.10);
    overflow: hidden;
    padding: 36px 40px 28px;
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
    opacity: 0.72;
  }

  .hero-content {
    position: relative;
    z-index: 2;
    max-width: 740px;
  }

  .pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 14px;
    border-radius: 999px;
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.12);
    backdrop-filter: blur(12px);
    font-size: 12px;
    font-weight: 500;
    letter-spacing: 0.02em;
    color: #e5e5ea;
    opacity: 0;
    transform: translateY(14px);
    animation: riseIn 0.7s cubic-bezier(0.22, 1, 0.36, 1) 0.05s forwards;
  }

  .dot {
    width: 7px; height: 7px; border-radius: 50%;
    background: #30d158;
    box-shadow: 0 0 10px #30d158;
    animation: pulse 2s ease-in-out infinite;
  }

  h1 {
    margin-top: 16px;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: clamp(2.1rem, 4.4vw, 3.35rem);
    font-weight: 800;
    letter-spacing: -0.04em;
    line-height: 1.05;
    background: linear-gradient(180deg, #ffffff 0%, #c7c7cc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    opacity: 0;
    transform: translateY(22px) scale(0.98);
    animation: riseIn 0.85s cubic-bezier(0.22, 1, 0.36, 1) 0.16s forwards;
  }

  .lead {
    margin-top: 12px;
    font-size: 16px;
    line-height: 1.55;
    color: #a1a1a6;
    max-width: 600px;
    opacity: 0;
    transform: translateY(18px);
    animation: riseIn 0.85s cubic-bezier(0.22, 1, 0.36, 1) 0.28s forwards;
  }

  .pipeline {
    position: relative;
    z-index: 2;
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-top: 24px;
  }

  .step-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 16px;
    padding: 13px 15px;
    backdrop-filter: blur(18px);
    opacity: 0;
    transform: translateY(22px) scale(0.96);
    transition: transform 0.35s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.3s ease, background 0.3s ease;
  }

  .step-card.visible {
    opacity: 1;
    transform: translateY(0) scale(1);
    transition: opacity 0.65s ease, transform 0.65s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.3s ease, background 0.3s ease;
  }

  .step-card:hover {
    transform: translateY(-4px) scale(1.02);
    background: rgba(255,255,255,0.07);
    border-color: rgba(41,151,255,0.45);
  }

  .step-num {
    font-size: 11px;
    font-weight: 600;
    color: #2997ff;
    letter-spacing: 0.06em;
    text-transform: uppercase;
  }

  .step-name {
    margin-top: 4px;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 14px;
    font-weight: 700;
    color: #f5f5f7;
  }

  .step-desc {
    margin-top: 3px;
    font-size: 12px;
    color: #86868b;
  }

  @keyframes riseIn {
    to { opacity: 1; transform: translateY(0) scale(1); }
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.45; transform: scale(0.85); }
  }

  @media (max-width: 720px) {
    .stage { padding: 24px 20px; min-height: 430px; }
    .pipeline { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
</style>
</head>
<body>
  <div class="stage" id="stage">
    <canvas id="mesh"></canvas>

    <div class="hero-content">
      <div class="pill"><span class="dot"></span> FaceFind · Instant Event Photo Finder</div>
      <h1>Your photos.<br/>Found in seconds.</h1>
      <p class="lead">
        Drop one quick selfie and let FaceFind scan thousands of festival moments for you—no more
        scrolling endlessly through crowded drive folders.
      </p>
    </div>

    <div class="pipeline" id="pipeline">
      <div class="step-card" style="transition-delay: 0.08s">
        <div class="step-num">Step 01</div>
        <div class="step-name">Add a Selfie</div>
        <div class="step-desc">One clear photo of your face</div>
      </div>
      <div class="step-card" style="transition-delay: 0.16s">
        <div class="step-num">Step 02</div>
        <div class="step-name">Spot Every Face</div>
        <div class="step-desc">Works in stage lights & crowds</div>
      </div>
      <div class="step-card" style="transition-delay: 0.24s">
        <div class="step-num">Step 03</div>
        <div class="step-name">Match Angles</div>
        <div class="step-desc">Finds side profiles & candids</div>
      </div>
      <div class="step-card" style="transition-delay: 0.32s">
        <div class="step-num">Step 04</div>
        <div class="step-name">Grab Your Shots</div>
        <div class="step-desc">Exact folder & file name ready</div>
      </div>
    </div>
  </div>

<script>
  const cards = document.querySelectorAll('.step-card');
  const observer = new IntersectionObserver((entries) => {
    entries.forEach((e) => { if (e.isIntersecting) e.target.classList.add('visible'); });
  }, { threshold: 0.1 });
  cards.forEach((c) => observer.observe(c));

  const canvas = document.getElementById('mesh');
  const ctx = canvas.getContext('2d');
  const stage = document.getElementById('stage');
  let w = 0, h = 0, mx = 0.5, my = 0.4, tx = 0.5, ty = 0.4;

  const nodes = Array.from({ length: 30 }, (_, i) => ({
    x: Math.random(),
    y: Math.random(),
    vx: (Math.random() - 0.5) * 0.0005,
    vy: (Math.random() - 0.5) * 0.0005,
    r: 1.4 + (i % 3) * 0.7
  }));

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    w = stage.clientWidth;
    h = stage.clientHeight;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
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
    grad.addColorStop(0, 'rgba(41, 151, 255, 0.15)');
    grad.addColorStop(0.5, 'rgba(94, 92, 230, 0.06)');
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
          ctx.strokeStyle = `rgba(41, 151, 255, ${(1 - dist / 130) * 0.20})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(ax, ay);
          ctx.lineTo(bx, by);
          ctx.stroke();
        }
      }
      ctx.fillStyle = 'rgba(245, 245, 247, 0.50)';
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
    padding: 32px;
    position: relative;
    overflow: hidden;
  }

  .lab-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 16px;
    margin-bottom: 22px;
  }

  .lab-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #64d2ff;
    margin-bottom: 6px;
  }

  .lab-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.75rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #f5f5f7;
  }

  .lab-sub {
    font-size: 13.5px;
    color: #86868b;
    max-width: 560px;
    margin-top: 6px;
    line-height: 1.5;
  }

  .spec-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }

  .spec-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    padding: 6px 11px;
    border-radius: 999px;
    background: rgba(41, 151, 255, 0.10);
    border: 1px solid rgba(41, 151, 255, 0.28);
    color: #70c0ff;
  }

  .net-wrap {
    position: relative;
    width: 100%;
    height: 230px;
    border-radius: 20px;
    background: radial-gradient(circle at 50% 50%, rgba(41,151,255,0.09), rgba(0,0,0,0.55) 75%);
    border: 1px solid rgba(255,255,255,0.08);
    overflow: hidden;
    margin-bottom: 20px;
  }

  canvas#nn {
    width: 100%;
    height: 100%;
    display: block;
  }

  .stage-tabs {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 10px;
    margin-bottom: 16px;
  }

  .stage-btn {
    text-align: left;
    cursor: pointer;
    padding: 12px 13px;
    border-radius: 14px;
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
    font-size: 10px;
    color: #2997ff;
    letter-spacing: 0.08em;
  }

  .sb-title {
    margin-top: 4px;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 13px;
    font-weight: 700;
  }

  .detail-panel {
    border-radius: 18px;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    padding: 18px 22px;
    display: grid;
    grid-template-columns: 1.5fr 1fr;
    gap: 20px;
    align-items: center;
  }

  .dp-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 16px;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 6px;
  }

  .dp-text {
    font-size: 13.5px;
    line-height: 1.6;
    color: #a1a1a6;
  }

  .dp-math {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
    line-height: 1.65;
    color: #7dd3fc;
    background: rgba(0, 0, 0, 0.45);
    border: 1px solid rgba(41, 151, 255, 0.22);
    border-radius: 12px;
    padding: 12px 14px;
  }

  @media (max-width: 820px) {
    .stage-tabs { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .detail-panel { grid-template-columns: 1fr; }
    .lab-shell { padding: 20px; }
  }
</style>
</head>
<body>
  <div class="lab-shell">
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
  const STAGES = [
    {
      title: "Stage 1 · EXIF Auto-Rotation & Adaptive Tensor Scaling",
      text: "Raw 24–48 MP camera JPEGs are decoded with DCT draft scaling and EXIF orientation correction so sideways phone selfies stay upright. Images are normalized to <= 1600px on the longest side—cutting pixel load ~15x while keeping distant crowd faces sharp.",
      math: "Input: X_raw ∈ ℝ^(H×W×3)\\nEXIF:  X' = Transpose(DraftJPEG(X_raw))\\nScale: s = min(1, 1600 / max(H, W))\\nOut:   X_in ∈ ℝ^(H'×W'×3)"
    },
    {
      title: "Stage 2 · SCRFD-10G Feature Pyramid + Dense Fallback",
      text: "Sample and Computation Redistribution (SCRFD) scans multi-scale feature maps to detect faces across dramatic stage lighting and occlusion. If a crowded stage photo yields zero hits at 640x640, the engine automatically escalates to a 1024x1024 dense pass.",
      math: "Pass 1: det_size=(640, 640), τ=0.40\\nPass 2: det_size=(1024, 1024), τ=0.32\\nOutput: BBoxes + 5 facial landmarks"
    },
    {
      title: "Stage 3 · 5-Point Similarity Transform Alignment",
      text: "Raw bounding boxes vary wildly with head tilt. Using the 5 detected landmarks (left/right eyes, nose tip, mouth corners), an optimal similarity transform warps every face into a canonical 112x112 frontal reference frame.",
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
  }
  btns.forEach((b) => b.addEventListener('click', () => selectStage(Number(b.dataset.idx))));
  selectStage(0);

  // Interactive animated Neural Network layer topology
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
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  window.addEventListener('resize', resize);
  resize();

  function nodePos(layerIdx, nodeIdx) {
    const L = layers[layerIdx];
    const padY = 36;
    const usableH = h - padY * 2;
    const step = L.count > 1 ? usableH / (L.count - 1) : 0;
    const y = L.count > 1 ? padY + nodeIdx * step : h / 2;
    return { x: L.x * w, y };
  }

  let tick = 0;
  function animate() {
    tick += 0.02;
    ctx.clearRect(0, 0, w, h);

    // Draw synaptic edges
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

    // Draw traveling signal pulses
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

    // Draw neurons + layer labels
    for (let li = 0; li < layers.length; li++) {
      const isAct = li === activeLayer;
      for (let i = 0; i < layers[li].count; i++) {
        const pt = nodePos(li, i);
        const pulseR = isAct ? 5.2 + Math.sin(tick * 2.2 + i) * 0.9 : 3.8;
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
      ctx.font = '600 11px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.fillText(layers[li].name, layers[li].x * w, h - 10);
    }

    requestAnimationFrame(animate);
  }
  animate();
</script>
</body>
</html>
"""


def render_apple_hero() -> None:
    """Render the user-friendly kinetic HTML5 canvas hero inside Streamlit."""
    components.html(HERO_HTML, height=375, scrolling=False)


def render_neural_deep_dive() -> None:
    """Render the interactive bottom Neural Network architecture explorer."""
    components.html(NEURAL_DEEP_DIVE_HTML, height=585, scrolling=False)

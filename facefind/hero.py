"""Apple-style kinetic HTML5 canvas hero and scroll-reveal pipeline showcase."""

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
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700;800&family=JetBrains+Mono:wght@500&display=swap" rel="stylesheet">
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
    min-height: 365px;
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
    opacity: 0.78;
  }

  .hero-content {
    position: relative;
    z-index: 2;
    max-width: 780px;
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
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #2997ff;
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
    font-size: 15.5px;
    line-height: 1.55;
    color: #a1a1a6;
    max-width: 640px;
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
    margin-top: 26px;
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
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    color: #2997ff;
    letter-spacing: 0.08em;
  }

  .step-name {
    margin-top: 4px;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 13.5px;
    font-weight: 700;
    color: #f5f5f7;
  }

  .step-desc {
    margin-top: 3px;
    font-size: 11.5px;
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
    .stage { padding: 24px 20px; min-height: 440px; }
    .pipeline { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
</style>
</head>
<body>
  <div class="stage" id="stage">
    <canvas id="mesh"></canvas>

    <div class="hero-content">
      <div class="pill"><span class="dot"></span> FaceFind Vision Engine · SCRFD + ArcFace R50 + FAISS</div>
      <h1>Every frame.<br/>Found in milliseconds.</h1>
      <p class="lead">
        Drop a single selfie to locate yourself across thousands of event photographs—powered by
        5-point affine alignment, 512-D WebFace600K embeddings, horizontal-flip TTA, and FAISS vector search.
      </p>
    </div>

    <div class="pipeline" id="pipeline">
      <div class="step-card" style="transition-delay: 0.08s">
        <div class="step-num">01 · DETECT</div>
        <div class="step-name">SCRFD-10G</div>
        <div class="step-desc">Adaptive 1600px + dense stage pass</div>
      </div>
      <div class="step-card" style="transition-delay: 0.16s">
        <div class="step-num">02 · ALIGN</div>
        <div class="step-name">5-Point Affine</div>
        <div class="step-desc">Pose-normalized facial crop</div>
      </div>
      <div class="step-card" style="transition-delay: 0.24s">
        <div class="step-num">03 · EMBED</div>
        <div class="step-name">ArcFace R50</div>
        <div class="step-desc">512-D WebFace600K + flip TTA</div>
      </div>
      <div class="step-card" style="transition-delay: 0.32s">
        <div class="step-num">04 · RETRIEVE</div>
        <div class="step-name">FAISS ANN</div>
        <div class="step-desc">&lt;2ms search across 10k+ photos</div>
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

  const nodes = Array.from({ length: 34 }, (_, i) => ({
    x: Math.random(),
    y: Math.random(),
    vx: (Math.random() - 0.5) * 0.00055,
    vy: (Math.random() - 0.5) * 0.00055,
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
    grad.addColorStop(0, 'rgba(41, 151, 255, 0.16)');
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
      const ax = a.x * w + (mx - 0.5) * 22;
      const ay = a.y * h + (my - 0.5) * 14;
      for (let j = i + 1; j < nodes.length; j++) {
        const b = nodes[j];
        const bx = b.x * w + (mx - 0.5) * 22;
        const by = b.y * h + (my - 0.5) * 14;
        const dist = Math.hypot(ax - bx, ay - by);
        if (dist < 135) {
          ctx.strokeStyle = `rgba(41, 151, 255, ${(1 - dist / 135) * 0.22})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(ax, ay);
          ctx.lineTo(bx, by);
          ctx.stroke();
        }
      }
      ctx.fillStyle = 'rgba(245, 245, 247, 0.55)';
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


def render_apple_hero() -> None:
    """Render the kinetic HTML5 canvas hero inside Streamlit."""
    components.html(HERO_HTML, height=385, scrolling=False)

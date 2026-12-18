"""Apple-minimal dark glass UI, auto-height hero CSS, and full-page color-shifting backdrop."""

APPLE_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Outfit:wght@500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&family=Share+Tech+Mono&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --bg-canvas: #03040a;
        --bg-glass: rgba(255, 255, 255, 0.04);
        --border-hairline: rgba(148, 163, 184, 0.16);
        --text-primary: #f8fafc;
        --text-secondary: #94a3b8;
        --accent-blue: #38bdf8;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--text-primary);
        -webkit-font-smoothing: antialiased;
    }

    @keyframes auroraHue {
        0%   { filter: blur(110px) hue-rotate(0deg); }
        50%  { filter: blur(125px) hue-rotate(55deg); }
        100% { filter: blur(110px) hue-rotate(0deg); }
    }
    @keyframes orbFloatA {
        0%   { transform: translate3d(-6%, -4%, 0) scale(1); }
        50%  { transform: translate3d(12%, 10%, 0) scale(1.14); }
        100% { transform: translate3d(-6%, -4%, 0) scale(1); }
    }
    @keyframes orbFloatB {
        0%   { transform: translate3d(8%, 6%, 0) scale(1.06); }
        50%  { transform: translate3d(-12%, -8%, 0) scale(0.95); }
        100% { transform: translate3d(8%, 6%, 0) scale(1.06); }
    }
    @keyframes neuralGridDrift {
        0%   { background-position: 0px 0px, 0px 0px; opacity: 0.40; }
        50%  { background-position: 48px 36px, -32px 24px; opacity: 0.62; }
        100% { background-position: 0px 0px, 0px 0px; opacity: 0.40; }
    }
    @keyframes heroRiseIn {
        from { opacity: 0; transform: translateY(18px) scale(0.98); }
        to   { opacity: 1; transform: translateY(0) scale(1); }
    }

    .stApp {
        background: #03040a;
        overflow-x: hidden;
    }

    .stApp::before {
        content: "";
        position: fixed;
        inset: 0;
        pointer-events: none;
        z-index: 0;
        background-image:
            url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='220' height='220' viewBox='0 0 220 220'%3E%3Cg stroke='rgba(56,189,248,0.11)' stroke-width='0.9' fill='none'%3E%3Cpath d='M0 40 L75 18 L155 72 L220 40'/%3E%3Cpath d='M75 18 L112 128 L200 165 L220 120'/%3E%3Cpath d='M0 150 L54 115 L112 128 L75 215'/%3E%3Cpath d='M155 72 L112 128'/%3E%3Cpath d='M54 115 L75 18'/%3E%3C/g%3E%3Cg fill='rgba(125,211,252,0.28)'%3E%3Ccircle cx='75' cy='18' r='2.2'/%3E%3Ccircle cx='155' cy='72' r='2'/%3E%3Ccircle cx='112' cy='128' r='2.6'/%3E%3Ccircle cx='54' cy='115' r='1.8'/%3E%3Ccircle cx='200' cy='165' r='2'/%3E%3C/g%3E%3C/svg%3E"),
            radial-gradient(rgba(125, 211, 252, 0.16) 1px, transparent 1px);
        background-size: 220px 220px, 52px 52px;
        background-position: 0 0, 14px 22px;
        animation: neuralGridDrift 24s ease-in-out infinite;
    }

    .aurora-backdrop {
        position: fixed;
        inset: 0;
        overflow: hidden;
        pointer-events: none;
        z-index: 0;
        animation: auroraHue 20s ease-in-out infinite;
    }
    .aurora-orb {
        position: absolute;
        border-radius: 50%;
        opacity: 0.40;
    }
    .aurora-orb.a {
        width: 56vw; height: 56vw; max-width: 720px; max-height: 720px;
        top: -16%; left: -12%;
        background: radial-gradient(circle, rgba(41, 151, 255, 0.46), rgba(94, 92, 230, 0.16) 55%, transparent 72%);
        animation: orbFloatA 16s ease-in-out infinite;
    }
    .aurora-orb.b {
        width: 52vw; height: 52vw; max-width: 660px; max-height: 660px;
        top: 28%; right: -14%;
        background: radial-gradient(circle, rgba(94, 92, 230, 0.32), rgba(56, 189, 248, 0.12) 58%, transparent 74%);
        animation: orbFloatB 19s ease-in-out infinite;
    }
    .aurora-orb.c {
        width: 48vw; height: 48vw; max-width: 600px; max-height: 600px;
        bottom: -18%; left: 24%;
        background: radial-gradient(circle, rgba(50, 173, 230, 0.34), rgba(94, 92, 230, 0.14) 55%, transparent 74%);
        animation: orbFloatA 22s ease-in-out infinite reverse;
    }

    header[data-testid="stHeader"] {
        background: rgba(3, 4, 10, 0.50) !important;
        backdrop-filter: blur(14px);
    }

    section.main > div, [data-testid="stAppViewContainer"] > section.main {
        position: relative;
        z-index: 1;
    }

    .block-container {
        padding-top: 3.9rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1100px !important;
    }
    @media (max-width: 640px) {
        .block-container {
            padding-top: 3.6rem !important;
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
        }
    }

    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }

    h1, h2, h3, h4 {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        letter-spacing: -0.03em !important;
        color: var(--text-primary) !important;
    }

    section[data-testid="stSidebar"] {
        background: rgba(8, 10, 18, 0.90) !important;
        backdrop-filter: blur(26px) saturate(180%);
        border-right: 1px solid var(--border-hairline);
    }

    /* Native Responsive Auto-Height Hero Card (Zero iframe overlap on mobile!) */
    .ff-hero-stage {
        position: relative;
        width: 100%;
        border-radius: 26px;
        background:
            radial-gradient(circle at 78% 12%, rgba(56, 189, 248, 0.14), transparent 48%),
            radial-gradient(circle at 18% 0%, rgba(41, 151, 255, 0.16), rgba(9, 12, 20, 0.90) 68%);
        border: 1px solid rgba(148, 163, 184, 0.16);
        backdrop-filter: blur(22px);
        padding: 28px 32px 24px;
        margin-bottom: 14px;
        overflow: hidden;
    }
    .ff-hero-top {
        position: relative;
        z-index: 2;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        width: 100%;
        gap: 10px 14px;
        margin-bottom: 16px;
        animation: heroRiseIn 0.65s cubic-bezier(0.22, 1, 0.36, 1) both;
    }
    .ff-hero-top-left {
        display: inline-flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 10px;
    }
    .ff-github-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        padding: 5px 12px;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(125, 211, 252, 0.30);
        color: #e0f2fe !important;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 700;
        font-size: 12.5px;
        letter-spacing: 0.01em;
        text-decoration: none !important;
        border-radius: 999px;
        transition: background 0.2s ease, border-color 0.2s ease, transform 0.2s ease, box-shadow 0.2s ease;
    }
    .ff-github-pill:hover {
        background: rgba(56, 189, 248, 0.22);
        border-color: rgba(125, 211, 252, 0.62);
        color: #ffffff !important;
        transform: translateY(-1px);
        box-shadow: 0 6px 18px -6px rgba(56, 189, 248, 0.45);
    }
    .ff-github-pill svg {
        width: 14px;
        height: 14px;
        fill: currentColor;
        flex-shrink: 0;
    }
    .ff-culrav26-callout {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: transparent;
        font-family: 'Outfit', 'Plus Jakarta Sans', sans-serif;
        font-weight: 700;
        font-size: clamp(0.95rem, 1.35vw, 1.12rem);
        letter-spacing: 0.02em;
        line-height: 1.2;
        white-space: nowrap;
        text-align: right;
    }
    .ff-culrav26-callout-text {
        display: inline-block;
        background: linear-gradient(90deg, #00e5ff, #7b61ff 45%, #ff4d6d);
        -webkit-background-clip: text;
        background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .ff-culrav26-callout-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: #00e5ff;
        box-shadow: 0 0 8px rgba(0, 229, 255, 0.85);
        flex-shrink: 0;
    }
    @media (max-width: 720px) {
        .ff-culrav26-callout {
            font-size: 0.92rem;
            text-align: left;
        }
    }
    .ff-eyebrow {
        font-size: 13px;
        font-weight: 500;
        color: #94a3b8;
    }
    .ff-hero-stage [data-testid="stHeaderActionElements"],
    .ff-hero-title a[href^="#"] {
        display: none !important;
    }
    .ff-hero-title {
        font-family: 'Share Tech Mono', monospace;
        font-size: clamp(1.95rem, 4.3vw, 3.35rem);
        font-weight: 800;
        letter-spacing: -1.5px;
        line-height: 1.05;
        text-transform: uppercase;
        background: linear-gradient(90deg, #00e5ff, #7b61ff 45%, #ff4d6d);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        animation: heroRiseIn 0.75s cubic-bezier(0.22, 1, 0.36, 1) 0.08s both;
    }
    .ff-hero-emoji {
        display: inline-block;
        background: none !important;
        -webkit-background-clip: border-box !important;
        -webkit-text-fill-color: initial !important;
        font-family: "Apple Color Emoji", "Segoe UI Emoji", "Noto Color Emoji", sans-serif;
        font-size: 0.86em;
        vertical-align: middle;
        margin-left: 6px;
        filter: drop-shadow(0 4px 10px rgba(0, 0, 0, 0.35));
    }
    .ff-sky-accent {
        background: linear-gradient(90deg, #e0f2fe 0%, #7dd3fc 48%, #38bdf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .ff-hero-lead {
        margin-top: 12px;
        margin-bottom: 0;
        font-size: 15px;
        line-height: 1.58;
        color: #94a3b8;
        max-width: 630px;
        animation: heroRiseIn 0.8s cubic-bezier(0.22, 1, 0.36, 1) 0.16s both;
    }
    .ff-sab-lite {
        display: block;
        margin-top: 6px;
        color: #e2e8f0;
        font-weight: 600;
        letter-spacing: -0.01em;
    }
    .ff-step-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 10px;
        margin-top: 22px;
    }
    .ff-step-card {
        background: rgba(255, 255, 255, 0.035);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 15px;
        padding: 13px 14px;
        backdrop-filter: blur(18px);
        transition: transform 0.3s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.3s ease, background 0.3s ease;
    }
    .ff-step-card:hover {
        transform: translateY(-3px);
        background: rgba(56, 189, 248, 0.08);
        border-color: rgba(56, 189, 248, 0.42);
    }
    .ff-step-num {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 10.5px;
        font-weight: 700;
        color: #7dd3fc;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    .ff-step-name {
        margin-top: 4px;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 13.5px;
        font-weight: 700;
        color: #f8fafc;
    }
    .ff-step-desc {
        margin-top: 3px;
        font-size: 11.5px;
        color: #94a3b8;
        line-height: 1.35;
    }
    @media (max-width: 720px) {
        .ff-hero-stage { padding: 20px 18px 18px; border-radius: 20px; }
        .ff-hero-top { margin-bottom: 12px; }
        .ff-hero-lead { font-size: 13.8px; }
        .ff-step-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin-top: 16px; }
        .ff-step-card { padding: 10px 11px; }
    }

    /* Keep dropzones clean & invite drag-drop + copy/paste even in compact 3-column layouts */
    div[data-testid="stFileUploaderDropzoneInstructions"] small {
        color: #94a3b8 !important;
        font-size: 0.74rem !important;
    }

    /* Interactive Drag & Drop + Clipboard Paste Dropzones */
    section[data-testid="stFileUploaderDropzone"],
    div[data-testid="stFileUploaderDropzone"] {
        position: relative !important;
        display: flex !important;
        flex-wrap: wrap !important;
        align-items: center !important;
        justify-content: space-between !important;
        gap: 8px !important;
        padding: 14px 16px !important;
        border: 1.5px dashed rgba(56, 189, 248, 0.36) !important;
        background: rgba(12, 17, 29, 0.62) !important;
        border-radius: 16px !important;
        transition: border-color 0.22s ease, background 0.22s ease, box-shadow 0.22s ease, transform 0.2s ease !important;
    }
    section[data-testid="stFileUploaderDropzone"]:hover,
    div[data-testid="stFileUploaderDropzone"]:hover,
    section[data-testid="stFileUploaderDropzone"].ff-paste-target,
    div[data-testid="stFileUploaderDropzone"].ff-paste-target,
    section[data-testid="stFileUploaderDropzone"].ff-drag-over,
    div[data-testid="stFileUploaderDropzone"].ff-drag-over {
        border-color: rgba(56, 189, 248, 0.85) !important;
        background: rgba(56, 189, 248, 0.11) !important;
        box-shadow: 0 10px 26px -14px rgba(56, 189, 248, 0.55) !important;
    }
    section[data-testid="stFileUploaderDropzone"].ff-drag-over,
    div[data-testid="stFileUploaderDropzone"].ff-drag-over {
        transform: scale(1.01) !important;
    }
    .ff-paste-btn {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        flex-shrink: 0;
        white-space: nowrap;
        padding: 6px 12px;
        border-radius: 999px;
        background: rgba(56, 189, 248, 0.14);
        border: 1px solid rgba(125, 211, 252, 0.36);
        color: #bae6fd;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.75rem;
        font-weight: 600;
        cursor: pointer;
        transition: all 0.18s ease;
    }
    .ff-paste-btn:hover {
        background: rgba(56, 189, 248, 0.26);
        border-color: rgba(125, 211, 252, 0.75);
        color: #ffffff;
    }

    /* Culrav Dynamic Editorial Bento Collage */
    .ff-mosaic-wrap {
        position: relative;
        background:
            radial-gradient(circle at 12% 18%, rgba(56, 189, 248, 0.12), transparent 45%),
            linear-gradient(180deg, rgba(14, 18, 30, 0.78), rgba(7, 9, 16, 0.90));
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 24px;
        padding: 18px 20px 20px;
        margin-bottom: 16px;
        backdrop-filter: blur(22px);
        overflow: hidden;
    }
    .ff-mosaic-head {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 14px;
    }
    .ff-mosaic-kicker {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #7dd3fc;
        display: inline-flex;
        align-items: center;
        gap: 8px;
    }
    .ff-mosaic-sub {
        font-size: 0.79rem;
        color: #94a3b8;
    }
    .ff-mosaic-strip {
        display: grid;
        grid-template-columns: repeat(12, minmax(0, 1fr));
        grid-template-rows: repeat(4, 148px);
        gap: 11px;
    }
    .ff-mosaic-card {
        position: relative;
        border-radius: 16px;
        overflow: hidden;
        background: #070a12;
        border: 1px solid rgba(148, 163, 184, 0.22);
        box-shadow: 0 14px 28px -14px rgba(0, 0, 0, 0.85);
        animation: heroRiseIn 0.7s cubic-bezier(0.22, 1, 0.36, 1) var(--stagger, 0s) both;
        transition: transform 0.42s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.35s ease, box-shadow 0.35s ease;
    }
    .ff-mosaic-card.slot-1  { grid-column: 1 / 4;  grid-row: 1 / 3; }
    .ff-mosaic-card.slot-2  { grid-column: 4 / 7;  grid-row: 1 / 2; }
    .ff-mosaic-card.slot-3  { grid-column: 7 / 10; grid-row: 1 / 2; }
    .ff-mosaic-card.slot-4  { grid-column: 10 / 13; grid-row: 1 / 2; }
    .ff-mosaic-card.slot-5  { grid-column: 4 / 9;  grid-row: 2 / 3; }
    .ff-mosaic-card.slot-6  { grid-column: 9 / 13; grid-row: 2 / 3; }
    .ff-mosaic-card.slot-7  { grid-column: 10 / 13; grid-row: 3 / 5; }
    .ff-mosaic-card.slot-8  { grid-column: 1 / 4;  grid-row: 3 / 4; }
    .ff-mosaic-card.slot-9  { grid-column: 4 / 7;  grid-row: 3 / 4; }
    .ff-mosaic-card.slot-10 { grid-column: 7 / 10; grid-row: 3 / 4; }
    .ff-mosaic-card.slot-11 { grid-column: 1 / 6;  grid-row: 4 / 5; }
    .ff-mosaic-card.slot-12 { grid-column: 6 / 10; grid-row: 4 / 5; }

    .ff-mosaic-card.featured {
        border-color: rgba(125, 211, 252, 0.42);
        box-shadow: 0 18px 38px -14px rgba(56, 189, 248, 0.30);
    }
    .ff-mosaic-card::after {
        content: "";
        position: absolute;
        inset: 0;
        background: linear-gradient(115deg, transparent 30%, rgba(255, 255, 255, 0.14) 50%, transparent 70%);
        transform: translateX(-120%);
        transition: transform 0.75s ease;
        pointer-events: none;
    }
    .ff-mosaic-card:hover::after {
        transform: translateX(120%);
    }
    .ff-mosaic-card:hover {
        transform: translateY(-4px) scale(1.015);
        border-color: rgba(56, 189, 248, 0.62);
        box-shadow: 0 22px 42px -12px rgba(56, 189, 248, 0.38);
        z-index: 4;
    }
    .ff-mosaic-img {
        display: block;
        width: 100%;
        height: 100%;
        object-fit: cover;
        object-position: center 22%;
        transition: transform 0.65s cubic-bezier(0.22, 1, 0.36, 1);
    }
    .ff-mosaic-card:hover .ff-mosaic-img {
        transform: scale(1.06);
    }
    .ff-mosaic-tag {
        position: absolute;
        left: 0;
        right: 0;
        bottom: 0;
        padding: 18px 12px 9px;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.76rem;
        font-weight: 700;
        color: #f8fafc;
        letter-spacing: 0.02em;
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: linear-gradient(180deg, transparent 0%, rgba(4, 6, 12, 0.78) 55%, rgba(4, 6, 12, 0.94) 100%);
    }
    .ff-mosaic-card.featured .ff-mosaic-tag {
        font-size: 0.84rem;
        padding: 24px 14px 11px;
    }
    .ff-mosaic-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #38bdf8;
        box-shadow: 0 0 8px #38bdf8;
        animation: livePulse 2s ease-in-out infinite;
    }
    @media (max-width: 780px) {
        .ff-mosaic-wrap { padding: 14px; border-radius: 18px; }
        .ff-mosaic-strip {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            grid-template-rows: 265px 135px 135px 155px 265px 135px 135px 155px;
            gap: 9px;
        }
        .ff-mosaic-card.slot-1  { grid-column: 1 / 3; grid-row: 1 / 2; }
        .ff-mosaic-card.slot-2  { grid-column: 1 / 2; grid-row: 2 / 3; }
        .ff-mosaic-card.slot-3  { grid-column: 2 / 3; grid-row: 2 / 3; }
        .ff-mosaic-card.slot-4  { grid-column: 1 / 2; grid-row: 3 / 4; }
        .ff-mosaic-card.slot-5  { grid-column: 2 / 3; grid-row: 3 / 4; }
        .ff-mosaic-card.slot-6  { grid-column: 1 / 3; grid-row: 4 / 5; }
        .ff-mosaic-card.slot-7  { grid-column: 1 / 3; grid-row: 5 / 6; }
        .ff-mosaic-card.slot-8  { grid-column: 1 / 2; grid-row: 6 / 7; }
        .ff-mosaic-card.slot-9  { grid-column: 2 / 3; grid-row: 6 / 7; }
        .ff-mosaic-card.slot-10 { grid-column: 1 / 2; grid-row: 7 / 8; }
        .ff-mosaic-card.slot-11 { grid-column: 2 / 3; grid-row: 7 / 8; }
        .ff-mosaic-card.slot-12 { grid-column: 1 / 3; grid-row: 8 / 9; }
    }

    @keyframes synapseDash {
        to { stroke-dashoffset: -48; }
    }
    @keyframes nodeBreath {
        0%, 100% { opacity: 0.65; transform: scale(1); }
        50%      { opacity: 1; transform: scale(1.18); }
    }

    .ff-hero-neural-bg {
        position: absolute;
        top: -10px;
        right: -12px;
        width: 56%;
        height: 110%;
        pointer-events: none;
        opacity: 0.55;
        z-index: 0;
    }
    .ff-hero-stage > *:not(.ff-hero-neural-bg) {
        position: relative;
        z-index: 1;
    }
    .synapse-flow {
        stroke-dasharray: 6 10;
        animation: synapseDash 2.2s linear infinite;
    }
    .synapse-flow.active {
        stroke-dasharray: 8 8;
        animation: synapseDash 0.85s linear infinite;
    }
    .nn-node-pulse {
        transform-box: fill-box;
        transform-origin: center;
        animation: nodeBreath 2.4s ease-in-out infinite;
    }

    .nn-live-bar {
        margin-bottom: 14px;
        padding: 10px 12px 6px;
        border-radius: 14px;
        background: rgba(3, 6, 14, 0.68);
        border: 1px solid rgba(56, 189, 248, 0.18);
    }
    .nn-mid-card {
        background: linear-gradient(180deg, rgba(14, 18, 30, 0.78), rgba(7, 10, 18, 0.90));
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 20px;
        padding: 18px 20px;
        backdrop-filter: blur(22px);
        height: 100%;
    }
    .nn-mid-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 4px;
    }
    .nn-mid-sub {
        font-size: 0.82rem;
        color: #94a3b8;
        margin-bottom: 10px;
    }

    /* Compact Top Bar: Impressive Product Impact (left) + What Changed (pinned top-right) */
    div[data-testid="stElementContainer"]:has(.ff-utility-bar-marker) + div[data-testid="stHorizontalBlock"] {
        display: flex !important;
        flex-direction: row !important;
        justify-content: space-between !important;
        align-items: center !important;
        flex-wrap: nowrap !important;
        width: 100% !important;
        gap: 10px !important;
        margin-bottom: 10px !important;
    }
    div[data-testid="stElementContainer"]:has(.ff-utility-bar-marker) + div[data-testid="stHorizontalBlock"] > div {
        min-width: 0 !important;
    }
    div[data-testid="stElementContainer"]:has(.ff-utility-bar-marker) + div[data-testid="stHorizontalBlock"] > div:first-child,
    div[data-testid="stElementContainer"]:has(.ff-utility-bar-marker) + div[data-testid="stHorizontalBlock"] > div:last-child {
        width: auto !important;
        flex: 0 0 auto !important;
    }
    div[data-testid="stElementContainer"]:has(.ff-utility-bar-marker) + div[data-testid="stHorizontalBlock"] > div:nth-child(2) {
        flex: 1 1 auto !important;
    }
    div[data-testid="stElementContainer"]:has(.ff-utility-bar-marker) + div[data-testid="stHorizontalBlock"] > div:last-child {
        margin-left: auto !important;
        display: flex !important;
        justify-content: flex-end !important;
    }
    @media (max-width: 640px) {
        div[data-testid="stElementContainer"]:has(.ff-utility-bar-marker) + div[data-testid="stHorizontalBlock"] > div:nth-child(2) {
            display: none !important;
        }
    }
    div[data-testid="stElementContainer"]:has(.ff-utility-bar-marker) + div[data-testid="stHorizontalBlock"] .stButton {
        width: auto !important;
    }
    div[data-testid="stElementContainer"]:has(.ff-utility-bar-marker) + div[data-testid="stElementContainer"] button,
    div[data-testid="stElementContainer"]:has(.ff-utility-bar-marker) + div[data-testid="stHorizontalBlock"] button {
        width: auto !important;
        min-height: 36px !important;
        padding: 5px 15px !important;
        border-radius: 999px !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: 0.79rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.01em !important;
        background: rgba(14, 18, 30, 0.78) !important;
        border: 1px solid rgba(148, 163, 184, 0.30) !important;
        color: #cbd5e1 !important;
        backdrop-filter: blur(18px) !important;
        box-shadow: 0 6px 16px -8px rgba(0, 0, 0, 0.55) !important;
        transition: all 0.22s ease !important;
        white-space: nowrap !important;
    }
    div[data-testid="stElementContainer"]:has(.ff-utility-bar-marker) + div[data-testid="stHorizontalBlock"] > div:first-child button {
        display: inline-flex !important;
        align-items: center !important;
        gap: 8px !important;
        padding: 6px 18px !important;
        background: linear-gradient(135deg, rgba(0, 229, 255, 0.16), rgba(123, 97, 255, 0.20), rgba(255, 77, 109, 0.14)) !important;
        border: 1.5px solid rgba(56, 189, 248, 0.62) !important;
        color: #f8fafc !important;
        font-weight: 700 !important;
        font-size: 0.83rem !important;
        box-shadow: 0 0 24px -6px rgba(0, 229, 255, 0.52), inset 0 1px 0 rgba(255, 255, 255, 0.18) !important;
    }
    div[data-testid="stElementContainer"]:has(.ff-utility-bar-marker) + div[data-testid="stHorizontalBlock"] > div:first-child button::before {
        content: "";
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #34d399;
        box-shadow: 0 0 8px rgba(52, 211, 153, 0.95);
        flex-shrink: 0;
    }
    div[data-testid="stElementContainer"]:has(.ff-utility-bar-marker) + div[data-testid="stHorizontalBlock"] > div:first-child button:hover {
        background: linear-gradient(135deg, rgba(0, 229, 255, 0.26), rgba(123, 97, 255, 0.30), rgba(255, 77, 109, 0.22)) !important;
        border-color: rgba(125, 211, 252, 0.90) !important;
        box-shadow: 0 10px 28px -6px rgba(0, 229, 255, 0.68) !important;
        transform: translateY(-1px) !important;
    }
    div[data-testid="stElementContainer"]:has(.ff-utility-bar-marker) + div[data-testid="stElementContainer"] button:hover,
    div[data-testid="stElementContainer"]:has(.ff-utility-bar-marker) + div[data-testid="stHorizontalBlock"] button:hover {
        background: rgba(56, 189, 248, 0.16) !important;
        border-color: rgba(125, 211, 252, 0.65) !important;
        color: #ffffff !important;
        transform: translateY(-1px) !important;
    }

    .ff-top-proof-pill {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        gap: 8px;
        margin: 0 auto;
        padding: 6px 15px;
        border-radius: 999px;
        background: rgba(12, 17, 29, 0.74);
        border: 1px solid rgba(56, 189, 248, 0.28);
        backdrop-filter: blur(18px);
        color: #cbd5e1;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.77rem;
        line-height: 1.2;
        white-space: nowrap;
        box-shadow: 0 6px 20px -10px rgba(56, 189, 248, 0.40);
    }
    .ff-top-proof-pill b {
        color: #f8fafc;
        font-weight: 700;
    }
    .ff-top-proof-pill .ff-proof-sep {
        color: rgba(148, 163, 184, 0.50);
    }
    .ff-live-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: #34d399;
        box-shadow: 0 0 8px rgba(52, 211, 153, 0.95);
        flex-shrink: 0;
    }
    div[data-testid="stElementContainer"]:has(.ff-utility-bar-marker) + div[data-testid="stHorizontalBlock"] > div:nth-child(2) {
        display: flex !important;
        justify-content: center !important;
        align-items: center !important;
    }
    div[data-testid="stElementContainer"]:has(.ff-utility-bar-marker) + div[data-testid="stHorizontalBlock"] > div:nth-child(2) div[data-testid="stMarkdown"] {
        display: flex !important;
        justify-content: center !important;
    }

    /* Subtle Post-Launch Social Proof Pill & Review Quote Cards */
    .ff-mobile-proof-wrap {
        margin-bottom: 12px;
    }
    @media (min-width: 641px) {
        .ff-mobile-proof-wrap {
            display: none !important;
        }
    }
    .ff-proof-strip {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 6px;
        padding: 8px 10px;
        border-radius: 16px;
        background: rgba(12, 17, 29, 0.78);
        border: 1px solid rgba(56, 189, 248, 0.26);
        backdrop-filter: blur(18px);
        text-align: center;
    }
    .ff-proof-chip {
        padding: 5px 4px;
        border-radius: 11px;
        background: rgba(255, 255, 255, 0.03);
    }
    .ff-proof-chip-val {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.84rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.15;
    }
    .ff-proof-chip-lbl {
        font-size: 0.65rem;
        color: #94a3b8;
        margin-top: 2px;
    }
    .ff-proof-highlight {
        color: #7dd3fc;
        font-weight: 600;
    }
    .ff-privacy-note {
        margin-top: 10px;
        padding: 10px 14px;
        border-radius: 14px;
        background: rgba(15, 23, 42, 0.56);
        border: 1px solid rgba(148, 163, 184, 0.16);
        font-size: 0.78rem;
        line-height: 1.5;
        color: #94a3b8;
    }
    .ff-review-card {
        background: rgba(16, 18, 28, 0.68);
        border: 1px solid rgba(125, 211, 252, 0.22);
        border-radius: 16px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .ff-review-meta {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.70rem;
        color: #7dd3fc;
        margin-bottom: 6px;
    }
    .ff-review-body {
        font-size: 0.88rem;
        color: #f1f5f9;
        line-height: 1.45;
    }

    /* Mode Selector Pill Bar (3x1 on desktop, clean 2-col + full-width upcoming pill on mobile) */
    div[data-testid="stElementContainer"]:has(.ff-mode-bar-marker) + div[data-testid="stHorizontalBlock"] {
        display: grid !important;
        grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
        gap: 8px !important;
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid var(--border-hairline);
        border-radius: 18px;
        padding: 6px;
        margin-bottom: 14px;
        backdrop-filter: blur(22px);
    }
    @media (max-width: 720px) {
        div[data-testid="stElementContainer"]:has(.ff-mode-bar-marker) + div[data-testid="stHorizontalBlock"] {
            grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
            gap: 6px !important;
        }
        div[data-testid="stElementContainer"]:has(.ff-mode-bar-marker) + div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(3) {
            grid-column: 1 / -1 !important;
        }
    }
    div[data-testid="stElementContainer"]:has(.ff-mode-bar-marker) + div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
        width: 100% !important;
        min-width: 0 !important;
    }
    div[data-testid="stElementContainer"]:has(.ff-mode-bar-marker) + div[data-testid="stHorizontalBlock"] button {
        min-height: 44px !important;
        border-radius: 12px !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.90rem !important;
        border: 1px solid transparent !important;
        background: transparent !important;
        color: #94a3b8 !important;
        transition: all 0.22s ease !important;
    }
    div[data-testid="stElementContainer"]:has(.ff-mode-bar-marker) + div[data-testid="stHorizontalBlock"] button:hover {
        background: rgba(255, 255, 255, 0.07) !important;
        color: #f8fafc !important;
    }
    div[data-testid="stElementContainer"]:has(.ff-mode-bar-marker) + div[data-testid="stHorizontalBlock"] button:disabled {
        opacity: 1 !important;
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.22), rgba(41, 151, 255, 0.18)) !important;
        border-color: rgba(125, 211, 252, 0.50) !important;
        color: #f8fafc !important;
        box-shadow: 0 6px 18px -6px rgba(56, 189, 248, 0.40) !important;
        cursor: default !important;
    }
    /* Distinct "Upcoming" styling on 3rd mode pill (Culrav '26) */
    div[data-testid="stElementContainer"]:has(.ff-mode-bar-marker) + div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(3) button {
        border: 1px dashed rgba(251, 191, 36, 0.48) !important;
        background: linear-gradient(135deg, rgba(251, 191, 36, 0.08), rgba(255, 77, 109, 0.07)) !important;
        color: #fde68a !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        gap: 7px !important;
    }
    div[data-testid="stElementContainer"]:has(.ff-mode-bar-marker) + div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(3) button::after {
        content: "SOON";
        padding: 1px 6px;
        border-radius: 999px;
        background: rgba(251, 191, 36, 0.18);
        border: 1px solid rgba(251, 191, 36, 0.42);
        color: #fef08a;
        font-size: 0.62rem;
        font-weight: 800;
        letter-spacing: 0.07em;
    }
    div[data-testid="stElementContainer"]:has(.ff-mode-bar-marker) + div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(3) button:hover,
    div[data-testid="stElementContainer"]:has(.ff-mode-bar-marker) + div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(3) button:disabled {
        background: linear-gradient(135deg, rgba(251, 191, 36, 0.18), rgba(123, 97, 255, 0.18)) !important;
        border: 1px solid rgba(251, 191, 36, 0.72) !important;
        color: #fffbeb !important;
        box-shadow: 0 8px 20px -8px rgba(251, 191, 36, 0.48) !important;
    }

    /* Main-page frosted glass studio container */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(14, 16, 24, 0.64);
        border: 1px solid rgba(148, 163, 184, 0.14) !important;
        border-radius: 24px !important;
        backdrop-filter: blur(24px) saturate(160%);
    }

    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid var(--border-hairline);
        border-radius: 18px;
        padding: 16px 18px;
        backdrop-filter: blur(20px);
        transition: transform 0.35s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.35s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-4px);
        border-color: rgba(56, 189, 248, 0.42);
    }

    /* Mobile-responsive 2x2 Results Summary Metrics */
    .ff-res-metrics {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 10px;
        margin: 10px 0 16px;
    }
    .ff-res-stat {
        background: rgba(16, 20, 32, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 16px;
        padding: 12px 14px;
        backdrop-filter: blur(18px);
    }
    .ff-res-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #94a3b8;
    }
    .ff-res-val {
        margin-top: 4px;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.18rem;
        font-weight: 700;
        color: #f8fafc;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    @media (max-width: 720px) {
        .ff-res-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 8px;
        }
        .ff-res-stat { padding: 10px 12px; }
        .ff-res-val { font-size: 1.04rem; }
    }

    div[data-testid="stImage"] {
        opacity: 1 !important;
        border-radius: 16px;
        overflow: hidden;
        border: 1px solid var(--border-hairline);
        background: #09090b;
        transition: transform 0.45s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.45s ease, border-color 0.3s ease;
    }
    div[data-testid="stImage"] img {
        opacity: 1 !important;
        filter: none !important;
    }
    div[data-testid="stImage"]:hover {
        transform: translateY(-5px) scale(1.015);
        box-shadow: 0 22px 45px -15px rgba(0, 0, 0, 0.85), 0 0 0 1px rgba(56, 189, 248, 0.38);
        border-color: rgba(56, 189, 248, 0.48);
    }

    /* Subtle spotlight framing for Sample Portrait */
    div[data-testid="stElementContainer"]:has(.ff-demo-img-marker) + div[data-testid="stElementContainer"] div[data-testid="stImage"],
    div[data-testid="stElementContainer"]:has(.ff-demo-img-marker) + div[data-testid="stImage"] {
        border: 1px solid rgba(125, 211, 252, 0.38) !important;
        box-shadow: 0 14px 36px -14px rgba(56, 189, 248, 0.35), inset 0 0 0 1px rgba(56, 189, 248, 0.12);
        background: rgba(12, 17, 29, 0.92);
    }
    .ff-demo-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 3px 10px;
        margin-bottom: 8px;
        border-radius: 999px;
        background: rgba(56, 189, 248, 0.10);
        border: 1px solid rgba(125, 211, 252, 0.28);
        color: #bae6fd;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.04em;
    }
    .ff-demo-pill-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: #38bdf8;
        box-shadow: 0 0 6px #38bdf8;
    }

    div[data-testid="stExpander"] {
        background: rgba(16, 18, 28, 0.66) !important;
        border: 1px solid var(--border-hairline) !important;
        border-radius: 18px !important;
        backdrop-filter: blur(18px);
        overflow: hidden;
    }
    div[data-testid="stElementContainer"]:has(.ff-more-matches-marker) {
        height: 0 !important;
        min-height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
        overflow: hidden !important;
    }
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .ff-more-matches-marker) div[data-testid="stExpander"] {
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.14), rgba(99, 102, 241, 0.12)) !important;
        border: 1.5px solid rgba(56, 189, 248, 0.56) !important;
        box-shadow: 0 12px 28px -14px rgba(56, 189, 248, 0.62) !important;
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease !important;
    }
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .ff-more-matches-marker) div[data-testid="stExpander"]:hover {
        transform: translateY(-2px);
        border-color: rgba(125, 211, 252, 0.88) !important;
        box-shadow: 0 16px 34px -14px rgba(56, 189, 248, 0.78) !important;
    }
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .ff-more-matches-marker) div[data-testid="stExpander"] details summary {
        color: #e0f2fe !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-weight: 700 !important;
        padding-top: 0.72rem !important;
        padding-bottom: 0.72rem !important;
    }
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .ff-more-matches-marker) div[data-testid="stExpander"] details summary p {
        color: #f0f9ff !important;
        font-weight: 700 !important;
        font-size: 0.96rem !important;
    }
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .ff-more-matches-marker) div[data-testid="stExpander"] details:not([open]) summary::after {
        content: "TAP TO VIEW";
        margin-left: auto;
        padding: 3px 10px;
        border-radius: 999px;
        background: rgba(56, 189, 248, 0.20);
        border: 1px solid rgba(125, 211, 252, 0.55);
        color: #bae6fd;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.70rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        white-space: nowrap;
        flex-shrink: 0;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border-hairline);
        border-radius: 16px;
        overflow: hidden;
    }

    /* Clean modern Plus Jakarta Sans typography on all interactive buttons */
    .stButton > button,
    .stDownloadButton > button,
    .stLinkButton > a {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        font-weight: 600 !important;
        letter-spacing: -0.01em !important;
    }

    /* Mobile-friendly >=50px touch CTA button */
    .stButton > button[kind="primary"] {
        min-height: 50px;
        background: linear-gradient(135deg, #2997ff 0%, #38bdf8 55%, #5e5ce6 100%);
        background-size: 200% 200%;
        color: #ffffff !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-weight: 700 !important;
        font-size: 1rem;
        letter-spacing: -0.015em !important;
        border: none;
        border-radius: 999px;
        padding: 0.78rem 1.5rem;
        box-shadow: 0 10px 28px -6px rgba(41, 151, 255, 0.55);
        transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.25s ease, background-position 0.4s ease;
    }
    .stButton > button[kind="primary"]:hover {
        transform: translateY(-2px) scale(1.01);
        background-position: 100% 50%;
        box-shadow: 0 14px 34px -6px rgba(56, 189, 248, 0.70);
        border: none;
    }

    .stDownloadButton > button, .stLinkButton > a {
        min-height: 44px !important;
        border-radius: 999px !important;
        border: 1px solid var(--border-hairline) !important;
        background: rgba(255, 255, 255, 0.06) !important;
        color: var(--text-primary) !important;
        transition: background 0.25s ease, transform 0.25s ease;
    }
    .stDownloadButton > button:hover, .stLinkButton > a:hover {
        background: rgba(255, 255, 255, 0.12) !important;
        transform: translateY(-1px);
    }

    @keyframes appleReveal {
        0% {
            opacity: 0.72;
            transform: translateY(18px) scale(0.975);
        }
        100% {
            opacity: 1;
            transform: translateY(0px) scale(1);
        }
    }

    @supports (animation-timeline: view()) {
        div[data-testid="stMetric"],
        div[data-testid="stDataFrame"],
        div[data-testid="stExpander"],
        .bento-card {
            animation: appleReveal linear both;
            animation-timeline: view();
            animation-range: entry 0% cover 18%;
        }
    }

    @keyframes scanSweep {
        0%   { transform: translateX(-100%); }
        100% { transform: translateX(250%); }
    }
    @keyframes livePulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50%      { opacity: 0.4; transform: scale(0.8); }
    }

    .live-pipe-shell {
        background: linear-gradient(180deg, rgba(18, 20, 32, 0.88), rgba(10, 11, 18, 0.94));
        border: 1px solid rgba(56, 189, 248, 0.30);
        border-radius: 20px;
        padding: 18px 20px;
        margin: 12px 0 18px;
        backdrop-filter: blur(20px);
        box-shadow: 0 16px 40px -18px rgba(56, 189, 248, 0.35);
    }
    .live-pipe-head {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 14px;
    }
    .live-pipe-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.98rem;
        font-weight: 700;
        color: #f8fafc;
    }
    .live-pipe-meta {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        color: #7dd3fc;
    }
    .live-pipe-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 10px;
    }
    @media (max-width: 780px) {
        .live-pipe-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .lp-step {
        position: relative;
        overflow: hidden;
        border-radius: 14px;
        padding: 12px 13px;
        background: rgba(255, 255, 255, 0.035);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .lp-step.done {
        border-color: rgba(48, 209, 88, 0.42);
        background: rgba(48, 209, 88, 0.08);
    }
    .lp-step.active {
        border-color: rgba(56, 189, 248, 0.65);
        background: rgba(56, 189, 248, 0.14);
    }
    .lp-step.active::after {
        content: "";
        position: absolute;
        top: 0; left: 0;
        width: 45%; height: 2px;
        background: linear-gradient(90deg, transparent, #7dd3fc, transparent);
        animation: scanSweep 1.3s ease-in-out infinite;
    }
    .lp-status {
        display: flex;
        align-items: center;
        gap: 6px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
    }
    .lp-step.done .lp-status { color: #30d158; }
    .lp-step.active .lp-status { color: #7dd3fc; }
    .lp-dot {
        width: 7px; height: 7px; border-radius: 50%;
        background: #64748b;
    }
    .lp-step.done .lp-dot { background: #30d158; }
    .lp-step.active .lp-dot {
        background: #38bdf8;
        box-shadow: 0 0 8px #38bdf8;
        animation: livePulse 1s ease-in-out infinite;
    }
    .lp-name {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.88rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 5px;
    }
    .lp-detail {
        font-size: 0.76rem;
        color: #94a3b8;
        margin-top: 3px;
        line-height: 1.35;
    }

    .bento-card {
        background: rgba(16, 18, 28, 0.60);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 20px;
        padding: 20px 22px;
        margin-bottom: 12px;
        backdrop-filter: blur(22px);
        transition: transform 0.35s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.35s ease;
    }
    .bento-card:hover {
        transform: translateY(-4px);
        border-color: rgba(56, 189, 248, 0.40);
    }
    .bento-kicker {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #7dd3fc;
        margin-bottom: 6px;
    }
    .bento-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.12rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 6px;
    }
    .bento-copy {
        font-size: 0.9rem;
        line-height: 1.5;
        color: #94a3b8;
    }

    /* Dark-Glass Product Impact Funnel, Bento KPIs & Animated Bar Cards */
    .ff-kpi-grid {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 10px;
        margin: 12px 0 14px;
    }
    .ff-kpi-tile {
        background: linear-gradient(180deg, rgba(16, 20, 32, 0.80), rgba(10, 12, 20, 0.92));
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 18px;
        padding: 14px 16px;
        backdrop-filter: blur(18px);
        transition: transform 0.25s ease, border-color 0.25s ease;
    }
    .ff-kpi-tile:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.45);
    }
    .ff-kpi-tile.hero-star {
        border-color: rgba(56, 189, 248, 0.36);
        background: linear-gradient(145deg, rgba(56, 189, 248, 0.12), rgba(10, 14, 24, 0.94));
    }
    .ff-kpi-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.67rem;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: #94a3b8;
    }
    .ff-kpi-value {
        margin-top: 6px;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.45rem;
        font-weight: 800;
        color: #f8fafc;
        line-height: 1.1;
    }
    .ff-kpi-sub {
        margin-top: 5px;
        font-size: 0.75rem;
        color: #7dd3fc;
    }
    @media (max-width: 820px) {
        .ff-kpi-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 8px;
        }
        .ff-kpi-tile.hero-star {
            grid-column: 1 / -1;
        }
        .ff-kpi-value { font-size: 1.25rem; }
    }

    @keyframes ffBarGrow {
        from { transform: scaleX(0); opacity: 0.5; }
        to   { transform: scaleX(1); opacity: 1; }
    }
    .ff-funnel-card, .ff-bar-card {
        background: linear-gradient(180deg, rgba(14, 18, 30, 0.78), rgba(8, 10, 18, 0.92));
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 20px;
        padding: 18px 20px;
        margin-bottom: 12px;
        backdrop-filter: blur(22px);
    }
    .ff-funnel-row, .ff-bar-item {
        margin-top: 12px;
    }
    .ff-funnel-meta, .ff-bar-head {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        font-size: 0.84rem;
        margin-bottom: 6px;
    }
    .ff-funnel-name, .ff-bar-name {
        color: #e2e8f0;
        font-weight: 600;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    .ff-funnel-stat, .ff-bar-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: #bae6fd;
        white-space: nowrap;
    }
    .ff-funnel-pill {
        display: inline-block;
        padding: 2px 8px;
        margin-left: 6px;
        border-radius: 999px;
        background: rgba(56, 189, 248, 0.14);
        border: 1px solid rgba(125, 211, 252, 0.30);
        color: #7dd3fc;
        font-size: 0.70rem;
    }
    .ff-funnel-track, .ff-bar-track {
        width: 100%;
        height: 10px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.06);
        overflow: hidden;
    }
    .ff-bar-track { height: 8px; }
    .ff-funnel-fill, .ff-bar-fill {
        height: 100%;
        border-radius: 999px;
        transform-origin: left center;
        animation: ffBarGrow 0.65s cubic-bezier(0.22, 1, 0.36, 1) both;
    }
    .ff-fill-sky {
        background: linear-gradient(90deg, #0284c7, #38bdf8 70%, #7dd3fc);
        box-shadow: 0 0 14px rgba(56, 189, 248, 0.45);
    }
    .ff-fill-indigo {
        background: linear-gradient(90deg, #4f46e5, #818cf8 75%, #38bdf8);
        box-shadow: 0 0 14px rgba(129, 140, 248, 0.40);
    }
    .ff-fill-emerald {
        background: linear-gradient(90deg, #10b981, #34d399 75%, #6ee7b7);
        box-shadow: 0 0 14px rgba(52, 211, 153, 0.45);
    }
    .ff-fill-amber {
        background: linear-gradient(90deg, #d97706, #f59e0b 75%, #fcd34d);
        box-shadow: 0 0 12px rgba(245, 158, 11, 0.35);
    }

    /* Large Gallery-Scale Review Cat Card + Clean Full-Width Share Panel */
    .ff-cat-frame {
        display: flex;
        flex-direction: column;
        align-items: center;
        text-align: center;
        padding: 10px;
        border-radius: 20px;
        background: linear-gradient(155deg, rgba(56, 189, 248, 0.10), rgba(10, 14, 24, 0.85));
        border: 1px solid rgba(125, 211, 252, 0.28);
        box-shadow: 0 18px 42px -18px rgba(56, 189, 248, 0.42);
    }
    .ff-cat-portrait {
        width: 100%;
        max-width: 240px;
        height: 265px;
        border-radius: 15px;
        object-fit: cover;
        object-position: center 20%;
        border: 1.5px solid rgba(125, 211, 252, 0.42);
        box-shadow: 0 12px 28px -10px rgba(0, 0, 0, 0.75);
    }
    .ff-cat-caption {
        margin-top: 8px;
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        font-size: 0.78rem;
        font-weight: 600;
        color: #bae6fd;
        letter-spacing: -0.01em;
    }
    .ff-cat-hero {
        margin-bottom: 10px;
    }
    .ff-cat-title {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        font-size: 1.24rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: #f8fafc;
        line-height: 1.22;
    }
    .ff-cat-sub {
        margin-top: 4px;
        font-size: 0.88rem;
        line-height: 1.45;
        color: #94a3b8;
    }
    @media (max-width: 720px) {
        .ff-cat-portrait {
            max-width: 210px;
            height: 230px;
        }
        .ff-cat-title { font-size: 1.10rem; }
    }
    .ff-share-box {
        padding: 11px 14px;
        border-radius: 999px;
        background: rgba(10, 14, 24, 0.76);
        border: 1px solid rgba(148, 163, 184, 0.16);
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: #bae6fd;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .ff-pipe-section-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #7dd3fc;
        margin: 8px 0 2px;
    }
</style>

<div class="aurora-backdrop">
  <div class="aurora-orb a"></div>
  <div class="aurora-orb b"></div>
  <div class="aurora-orb c"></div>
</div>
"""

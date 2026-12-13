"""Apple-inspired editorial dark UI, live pipeline animations, and CSS scroll-driven reveal."""

APPLE_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --bg-canvas: #000000;
        --bg-surface: rgba(22, 22, 26, 0.72);
        --bg-glass: rgba(255, 255, 255, 0.035);
        --border-hairline: rgba(255, 255, 255, 0.09);
        --text-primary: #f5f5f7;
        --text-secondary: #86868b;
        --accent-blue: #2997ff;
        --accent-indigo: #5e5ce6;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--text-primary);
        -webkit-font-smoothing: antialiased;
    }

    .stApp {
        background:
            radial-gradient(ellipse 80% 45% at 50% -10%, rgba(41, 151, 255, 0.12), transparent 65%),
            radial-gradient(ellipse 50% 35% at 85% 15%, rgba(94, 92, 230, 0.08), transparent 60%),
            #000000;
    }

    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }

    h1, h2, h3 {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        letter-spacing: -0.03em !important;
        color: var(--text-primary) !important;
    }

    section[data-testid="stSidebar"] {
        background: rgba(12, 12, 15, 0.90) !important;
        backdrop-filter: blur(24px) saturate(180%);
        border-right: 1px solid var(--border-hairline);
    }

    /* Apple-style segmented pill radio bar */
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        background: rgba(255, 255, 255, 0.035);
        border: 1px solid var(--border-hairline);
        border-radius: 16px;
        padding: 6px;
        margin-bottom: 12px;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label {
        flex: 1 1 auto;
        justify-content: center;
        border-radius: 11px;
        padding: 8px 14px !important;
        margin: 0 !important;
        background: transparent;
        border: 1px solid transparent;
        transition: all 0.22s ease;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover {
        background: rgba(255, 255, 255, 0.06);
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
        background: rgba(41, 151, 255, 0.16);
        border-color: rgba(41, 151, 255, 0.45);
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {
        display: none;
    }

    /* Main-page upload & camera frosted studio container */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, 0.028);
        border: 1px solid rgba(255, 255, 255, 0.09) !important;
        border-radius: 22px !important;
        backdrop-filter: blur(20px);
    }

    div[data-testid="stMetric"] {
        background: var(--bg-glass);
        border: 1px solid var(--border-hairline);
        border-radius: 18px;
        padding: 16px 18px;
        backdrop-filter: blur(18px);
        transition: transform 0.35s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.35s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-4px);
        border-color: rgba(41, 151, 255, 0.38);
    }
    div[data-testid="stMetricValue"] {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-weight: 700 !important;
        letter-spacing: -0.03em;
    }

    div[data-testid="stImage"] {
        border-radius: 16px;
        overflow: hidden;
        border: 1px solid var(--border-hairline);
        background: #09090b;
        transition: transform 0.45s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.45s ease, border-color 0.3s ease;
    }
    div[data-testid="stImage"]:hover {
        transform: translateY(-5px) scale(1.015);
        box-shadow: 0 22px 45px -15px rgba(0, 0, 0, 0.85), 0 0 0 1px rgba(41, 151, 255, 0.35);
        border-color: rgba(41, 151, 255, 0.45);
    }

    div[data-testid="stExpander"] {
        background: var(--bg-glass) !important;
        border: 1px solid var(--border-hairline) !important;
        border-radius: 18px !important;
        overflow: hidden;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border-hairline);
        border-radius: 16px;
        overflow: hidden;
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #2997ff 0%, #5e5ce6 100%);
        color: #ffffff !important;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 600;
        font-size: 0.98rem;
        letter-spacing: -0.01em;
        border: none;
        border-radius: 999px;
        padding: 0.7rem 1.5rem;
        box-shadow: 0 8px 24px -6px rgba(41, 151, 255, 0.5);
        transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.25s ease;
    }
    .stButton > button[kind="primary"]:hover {
        transform: translateY(-2px) scale(1.01);
        box-shadow: 0 14px 32px -6px rgba(41, 151, 255, 0.65);
        border: none;
    }

    .stDownloadButton > button, .stLinkButton > a {
        border-radius: 999px !important;
        border: 1px solid var(--border-hairline) !important;
        background: rgba(255, 255, 255, 0.05) !important;
        color: var(--text-primary) !important;
        transition: background 0.25s ease, transform 0.25s ease;
    }
    .stDownloadButton > button:hover, .stLinkButton > a:hover {
        background: rgba(255, 255, 255, 0.11) !important;
        transform: translateY(-1px);
    }

    /* Native CSS Scroll-Driven Viewport Reveal */
    @keyframes appleReveal {
        0% {
            opacity: 0.15;
            transform: translateY(34px) scale(0.95);
        }
        100% {
            opacity: 1;
            transform: translateY(0px) scale(1);
        }
    }

    @supports (animation-timeline: view()) {
        div[data-testid="stMetric"],
        div[data-testid="stImage"],
        div[data-testid="stDataFrame"],
        div[data-testid="stExpander"] {
            animation: appleReveal linear both;
            animation-timeline: view();
            animation-range: entry 0% cover 24%;
        }
    }

    /* Live Backend Pipeline Visualizer */
    @keyframes scanSweep {
        0%   { transform: translateX(-100%); }
        100% { transform: translateX(250%); }
    }
    @keyframes livePulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50%      { opacity: 0.4; transform: scale(0.8); }
    }

    .live-pipe-shell {
        background: linear-gradient(180deg, rgba(18, 20, 29, 0.94), rgba(10, 11, 16, 0.98));
        border: 1px solid rgba(41, 151, 255, 0.28);
        border-radius: 20px;
        padding: 18px 20px;
        margin: 12px 0 18px;
        box-shadow: 0 16px 40px -18px rgba(41, 151, 255, 0.35);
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
        color: #f5f5f7;
    }
    .live-pipe-meta {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        color: #64d2ff;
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
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .lp-step.done {
        border-color: rgba(48, 209, 88, 0.40);
        background: rgba(48, 209, 88, 0.07);
    }
    .lp-step.active {
        border-color: rgba(41, 151, 255, 0.65);
        background: rgba(41, 151, 255, 0.12);
    }
    .lp-step.active::after {
        content: "";
        position: absolute;
        top: 0; left: 0;
        width: 45%; height: 2px;
        background: linear-gradient(90deg, transparent, #64d2ff, transparent);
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
        color: #86868b;
    }
    .lp-step.done .lp-status { color: #30d158; }
    .lp-step.active .lp-status { color: #64d2ff; }
    .lp-dot {
        width: 7px; height: 7px; border-radius: 50%;
        background: #636366;
    }
    .lp-step.done .lp-dot { background: #30d158; }
    .lp-step.active .lp-dot {
        background: #2997ff;
        box-shadow: 0 0 8px #2997ff;
        animation: livePulse 1s ease-in-out infinite;
    }
    .lp-name {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.88rem;
        font-weight: 700;
        color: #f5f5f7;
        margin-top: 5px;
    }
    .lp-detail {
        font-size: 0.76rem;
        color: #a1a1a6;
        margin-top: 3px;
        line-height: 1.35;
    }

    .bento-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 20px;
        padding: 22px 24px;
        margin-bottom: 12px;
        backdrop-filter: blur(20px);
        transition: transform 0.35s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.35s ease;
    }
    .bento-card:hover {
        transform: translateY(-4px);
        border-color: rgba(41, 151, 255, 0.35);
    }
    .bento-kicker {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #2997ff;
        margin-bottom: 6px;
    }
    .bento-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.15rem;
        font-weight: 700;
        color: #f5f5f7;
        margin-bottom: 6px;
    }
    .bento-copy {
        font-size: 0.9rem;
        line-height: 1.5;
        color: #86868b;
    }
</style>
"""

"""CSS styling helpers for the FaceFind Streamlit interface."""

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=DM+Sans:wght@300;400;500;600;800&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

    .stApp::before {
        content: '';
        position: fixed; inset: 0;
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='300'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.75' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='300' height='300' filter='url(%23n)' opacity='0.03'/%3E%3C/svg%3E");
        pointer-events: none; z-index: 9999; opacity: 0.35;
    }

    .blob {
        position: fixed; border-radius: 50%;
        filter: blur(120px); pointer-events: none; z-index: 0;
        animation: drift 12s ease-in-out infinite alternate;
    }
    .blob1 { width: 460px; height: 460px; background: rgba(123,97,255,0.07); top: -100px; left: -80px; }
    .blob2 { width: 380px; height: 380px; background: rgba(0,229,255,0.06); bottom: 0; right: -60px; animation-delay: -6s; }
    .blob3 { width: 280px; height: 280px; background: rgba(255,77,109,0.04); top: 40%; left: 40%; animation-delay: -3s; }

    @keyframes drift {
        from { transform: translate(0, 0) scale(1); }
        to   { transform: translate(40px, 30px) scale(1.06); }
    }

    .hero-title {
        font-family: 'Share Tech Mono', monospace;
        font-size: 3.4rem;
        background: linear-gradient(90deg, #00e5ff, #7b61ff 45%, #ff4d6d);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 6px;
        line-height: 1.08;
        text-transform: uppercase;
        font-weight: 800;
        letter-spacing: -1.5px;
    }

    .subtitle {
        font-size: 1.15rem;
        color: #a0aec0;
        margin-bottom: 20px;
        font-weight: 400;
    }

    .tech-pill {
        display: inline-block;
        background: rgba(0,229,255,0.07);
        border: 1px solid rgba(0,229,255,0.22);
        color: #00e5ff;
        font-family: 'Share Tech Mono', monospace;
        font-size: 0.85rem;
        padding: 5px 13px;
        border-radius: 20px;
        margin-right: 8px;
        margin-bottom: 14px;
        box-shadow: 0 0 10px rgba(0,229,255,0.08);
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #7b61ff 0%, #00e5ff 100%);
        color: #000 !important;
        font-family: 'Share Tech Mono', monospace;
        font-size: 1.02rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        border: none;
        transition: transform 0.15s;
    }
    .stButton > button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(0,229,255,0.4);
        border: none;
    }
</style>

<div class="blob blob1"></div>
<div class="blob blob2"></div>
<div class="blob blob3"></div>
"""

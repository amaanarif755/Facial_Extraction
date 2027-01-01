# ◈ FaceFind — AI Event Photo Search

**FaceFind** is a mobile-first AI facial search engine built to locate a person across thousands of high-resolution college festival photographs in milliseconds—from a quick selfie or camera snap.

> **Live App:** https://facefind-amaan.streamlit.app/

---

## Architecture & ML Upgrades

FaceFind pairs a dark-glass responsive interface with an ONNX + FAISS computer vision pipeline engineered for dramatic stage lighting, side profiles, and `10,000+` face archives within free cloud memory limits (~1 GB RAM):

1. **SCRFD-10G Detection + Group & Low-Light Rescue:** Uses InsightFace's `SCRFD-10G` detector (`buffalo_l`) up to `1600px` max side with `1024×1024` group detection (`det_thresh=0.35`), EXIF orientation auto-correction, and automatic **CLAHE luminance enhancement** when dark drama frames initially yield zero faces.
2. **5-Point Affine Alignment + ArcFace ResNet-50 (WebFace600K):** Aligns eye/nose/mouth landmarks and extracts L2-normalized 512-D embeddings via ONNX Runtime (~299 MB RSS—less than half of TensorFlow's memory footprint).
3. **Multi-Angle Probes + Horizontal-Flip TTA:** Supports dedicated **Front**, **Left**, and **Right** selfie slots (plus live browser **Camera** input), horizontal-flip test-time augmentation, and a normalized multi-view centroid alongside individual angle probes.
4. **FAISS Retrieval + Cohort Z-Score Calibration:** Searches batched cosine inner-product similarity via `IndexFlatIP` / `IndexIVFFlat` in `~1 ms`, filters background stranger noise using **Cohort Z-Score normalization** (over ranks `50..500` on large archives), and supports human-in-the-loop **✨ Find More Like This** refinement from any confirmed match.
5. **SQLite Preview Packs & Mobile Verification:** Stores compressed `320×320` preview thumbnails inside lightweight SQLite packs alongside `float16` `.npz` archives (~80% smaller than `.pkl`) for **Show Face Boxes**, **✂️ Zoom to Face** crops, **Event Folder** filtering, `.csv` lists, and 1-click `.zip` downloads—plus **Drag & Drop** and **Copy-Paste (`Ctrl+V` / `📋 Paste`)** on all upload slots.

```mermaid
flowchart LR
    A["Front / Left / Right Selfie or Camera"] --> B["EXIF Fix + Adaptive Resize (<= 1600px)"]
    B --> C["SCRFD-10G (1024^2 Group + CLAHE Rescue)"]
    C --> D["5-Point Affine + ArcFace R50 (512-D + Flip TTA)"]
    D --> E["FAISS IndexFlatIP / IVF + Cohort Z-Score"]
    E --> F["Zoom-to-Face Grid, Boxes, ZIP & Drive Table"]
```

---

## App Modes

- **Demo Gallery:** Pre-loaded festival stage portrait & `10` indexed sample scenes (`sample_data/demo_index.npz`) alongside the 12-frame **Culrav Moments** showcase for instant 1-click testing.
- **Live Search:** Upload up to `20` group/event photos + multi-angle selfies (or paste directly with `Ctrl+V` / `📋 Paste`) for live in-memory indexing and matching.
- **Culrav '25:** Searches **`12,658` v2 `InsightFace buffalo_l` face vectors** across `2,051` photos in `Desi Sync`, `Hasyamanch`, `Natyamanch`, `Nukkad`, and `Pratibimb` (`databases/culrav_25_index.npz`, `11.50 MB`) with instant SQLite preview thumbnails (`databases/culrav_25_thumbs.db`, `26.18 MB`), `.zip` previews, exact folder/file names, and a direct OneDrive originals link.
- **Culrav '26:** Pre-wired for server-hosted `databases/culrav_26_index.npz` and `databases/culrav_26_thumbs.db`.
- **✦ What Changed (v2):** Compact top-right corner toggle revealing the v1 → v2 architecture breakdown and interactive 5-layer neural pipeline visualizer.
- **📊 Product Impact & Case Study:** Public read-only product funnel dashboard (North Star conversion, median latency, quality-gate pass rate, observational multi-angle vs single-angle lift, dynamic event folder trends, approved reviews, and an interactive **PM Case Study** — see also [docs/CASE_STUDY.md](docs/CASE_STUDY.md)).

---

## Product Telemetry, Feedback & Moderation Setup (Free / Zero-Card)

FaceFind ships with a lightweight, async **Supabase REST telemetry layer** (`facefind/analytics.py`, zero extra SDK dependencies) designed to work cleanly on Streamlit Community Cloud **and** Docker/Azure VMs:

1. **Create a free Supabase project** and run [sql/supabase_schema.sql](sql/supabase_schema.sql) in the SQL Editor (creates `events` and `feedback` tables with strict `INSERT`-only `anon` RLS plus the aggregated `get_public_product_metrics(target_mode)` RPC).
2. **Add configuration** via OS environment variables (`.env` / Docker / Azure) or `.streamlit/secrets.toml` (Streamlit Cloud):
   ```toml
   SUPABASE_URL = "https://YOUR_PROJECT.supabase.co"
   SUPABASE_ANON_KEY = "YOUR_ANON_KEY"
   SUPABASE_SERVICE_ROLE_KEY = "YOUR_SERVICE_ROLE_KEY"
   ANALYTICS_PIN = "choose-a-strong-pin"
   CULRAV_26_DRIVE_URL = "https://your-culrav-26-drive-link"
   ```
3. **Keep-Alive Cron:** Add `SUPABASE_URL` and `SUPABASE_ANON_KEY` to **GitHub Repository Secrets** so `.github/workflows/keepalive.yml` pings the Postgres read RPC every 4 days (preventing Supabase free-tier sleep without inflating Streamlit session counts).
4. **Trackable QR / Social Links & Admin Moderation:**
   - Share links with UTM attribution such as `?src=sac_qr`, `?src=insta`, or `?src=whatsapp`.
   - Open `?admin=1` and enter `ANALYTICS_PIN` to approve/hide student reviews (`approved=false` by default), handle deletion requests, or export `events.csv` / `feedback.csv`.
   - If secrets are omitted, FaceFind falls back silently to local offline mode with zero runtime impact.

---

## Indexing, Evaluation & Compression CLI

Build a checkpointed v2 `.npz` vector index + SQLite preview thumbnail pack from local event folders (supports `--resume` every 100 photos):

```bash
python scripts/build_index.py --input ./Culrav26 --output databases/culrav_26_index.npz --thumbs-out databases/culrav_26_thumbs.db --workers 2 --resume
```

Benchmark **Recall@K**, **Precision**, **False Positives**, and **Cohort Z-Score** ablations (with a dedicated `1–3` photo rare-subject breakdown) on labeled friend selfies:

```bash
python scripts/evaluate.py --dataset ./eval_data --index databases/culrav_25_index.npz --compare-zscore
```

Or convert an existing `.pkl` archive into a compressed `float16` `.npz`:

```bash
python scripts/export_index.py your_large_index.pkl databases/culrav_26_index.npz
```

---

## Dual Deployment (Streamlit Cloud + Vercel Next.js)

FaceFind supports **both** deployments cleanly from the same repository without breaking Streamlit Cloud:

1. **Streamlit Cloud (Single-Server Mode — Untouched):**
   - Deploys directly from repo root (`app.py` + lean `requirements.txt`).
2. **Vercel Frontend (`web/`) + Stateless Python ML API (`api/main.py`):**
   - **Step A — Deploy Python ML API (`Dockerfile.api`, port `7860`):**
     - Push to a Docker host such as **Hugging Face Spaces (Docker SDK, 16 GB RAM, $0, no card)**, **Azure Container Apps**, **Render**, or **Railway** using `Dockerfile.api` (`requirements-api.txt` keeps Streamlit's `requirements.txt` untouched).
     - Set optional env vars on the backend: `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY`, `ANALYTICS_PIN`, `CULRAV_25_DRIVE_URL`, `CULRAV_26_DRIVE_URL`, `ALLOWED_ORIGINS`.
   - **Step B — Deploy Next.js Frontend on Vercel:**
     - Import `amaanarif755/Facial_Extraction` in Vercel and set **Root Directory** to `web`.
     - Add Environment Variable `NEXT_PUBLIC_API_URL=https://YOUR_ML_BACKEND_URL` (no trailing slash).
     - Deploy: static hero/collage/mascot assets serve from Vercel Edge CDN while selfies resize in-browser and query `api/main.py`.

---

## Local Setup & Tests

```bash
# 1. Core + Streamlit + FastAPI tests
pip install -r requirements-dev.txt
pip install -r requirements-api.txt
pytest -v

# 2. Run Streamlit locally
streamlit run app.py

# 3. Run FastAPI ML backend + Next.js Vercel frontend locally
uvicorn api.main:app --reload --port 7860
cd web && npm install && npm run build && npm run dev
```

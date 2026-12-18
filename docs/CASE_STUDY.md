# FaceFind — Product Case Study (Culrav '25 Pilot -> Culrav '26 Scale)

## 1. Problem & User Pain
After major college cultural festivals like **Culrav** (MNNIT Allahabad), media teams upload **2,000–10,000+ high-resolution DSLR photographs** (`150+ GB`) across unindexed event folders (`Desi Sync`, `Natyamanch`, `Nukkad`, `Hasyamanch`, `Pratibimb`).
- **Student pain:** Finding 4–10 photos of yourself takes 45–90 minutes of manual mobile scrolling, often over slow hostel Wi-Fi, with low-res previews or filenames scattered across subfolders.
- **Cold-start ML constraint:** Standard laptop notebooks (MTCNN + TensorFlow ArcFace) consumed ~750 MB RAM just to boot, missed dramatic stage lighting and side-angle drama shots, and were impossible to host inside a free `~1 GB` Cloud container.

---

## 2. Target Users & Success Criteria
- **Primary user:** Students & performers opening a WhatsApp/Instagram link on their **mobile phone** right after fest days.
- **North-Star Metric:** `% of searched sessions converting to a Value Action` (**Preview Photos `.zip`**, **Exact Names `.csv`**, or **Open Drive Originals** click).
- **Guardrail Metrics:**
  - Median FAISS retrieval latency (`< 50 ms`)
  - Zero-match search rate (`%` of real uploaded searches returning `0` photos)
  - Selfie quality-gate fail rate (`%` of blurry/no-face uploads caught upfront)

---

## 3. Product Hypotheses & Key Architectural Trade-Offs (v1 -> v2)

| Decision | Trade-Off Considered | v2 Product Outcome |
|---|---|---|
| **ONNX `SCRFD-10G + ArcFace R50` over TF DeepFace** | Dropped TensorFlow legacy weights from Cloud container | Cut RSS memory footprint by ~60% (`~290–335 MB` ONNX load vs `~750 MB`), recovered `+20.6%` more faces in dark/wide stage shots |
| **`float16 .npz` + SQLite Preview Pack vs raw `.pkl`** | Extra local pre-indexing step via `scripts/build_index.py` | Shrunk Culrav '25 (`12,658` vectors) to `11.50 MB .npz` + `26.18 MB` on-demand thumbnails (`~1 ms` FAISS search) |
| **Multi-Angle Probes + Manual `Find More Like This`** | Asking for optional Left/Right selfies + manual boost vs auto query expansion | Avoided false-positive identity drift while letting stage performers recover dark/side shots on demand |
| **Cohort Z-Score Normalization (large archives)** | Slightly tighter filtering on tiny stranger tails | Allowed opening threshold up to `0.66–0.72` without flooding results with stranger look-alikes |
| **Zero-Popups Post-Results Feedback + DPDP Privacy** | Placed feedback *below* download buttons rather than blocking downloads | Higher download completion + captures explicit miss-reason diagnostics (`Side angle`, `Dark lighting`, `Far crowd`) |

---

## 4. Culrav '25 Baseline vs Culrav '26 Rollout Plan
- **Culrav '25 Archive (Live Production Benchmark):** `2,051` photographs indexed into **`12,658` `insightface_buffalo_l` 512-D embeddings**, verified live on challenging monochrome (`DSC_0206.jpg`), outdoor drama (`Nukkad/DSC_0695.jpg`), and high-angle stage shots.
- **Culrav '26 Rollout Architecture:**
  - Instrument full acquisition-to-download funnel (`?src=sac_qr|insta|whatsapp`, device bucket, quality pass, multi-angle usage, boost usage, Drive/ZIP clicks) into Supabase Postgres via non-blocking async REST calls (`0 ms` search impact).
  - Run `scripts/build_index.py --resume` on Culrav '26 DSLR drops and drop `culrav_26_index.npz` + `culrav_26_thumbs.db` (plus optional Azure/Docker deploy for high concurrency) with zero UI code rewrites.

---

## 5. Honest Methodology Note & Next Roadmap
- Multi-angle vs single-angle comparisons on live traffic are **observational** (users who upload multiple angles may differ from single-selfie users), and feedback carries natural response bias toward highly satisfied or frustrated visitors.
- **Next Iterations:**
  1. **Cohort-calibrated dynamic thresholds** per event folder (`Nukkad` daylight vs `Natyamanch` spotlight).
  2. **Public cloud object storage thumbnails (R2)** + **Azure for Students Docker VM (`4–8 GB RAM`)** once Culrav '26 surpasses `50,000+` indexed faces.
  3. **2x2 overlapping tiled detection** in `build_index.py` specifically to boost recall on 1-photo crowd/audience students.

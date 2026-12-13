"""High-speed parallel local indexer using InsightFace buffalo_l (SCRFD + ArcFace R50).

Usage:
    python scripts/build_index.py --input ./Culrav26 --output databases/culrav_26_index.npz --workers 4
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np

from facefind.config import MAX_IMAGE_SIDE, PRIMARY_ENGINE
from facefind.matcher import FaceIndex, normalize_posix_path, save_npz_index

ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
SKIP_DIRS = {".venv", "venv", "myenv", ".git", "__pycache__", "My_Matches", "sample_data", "databases"}

_WORKER_ENGINE = None


def _init_worker(threads_per_worker: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads_per_worker)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads_per_worker)
    from facefind.vision import load_face_models

    global _WORKER_ENGINE
    _WORKER_ENGINE = load_face_models(engine_name=PRIMARY_ENGINE)


def _process_image(img_path: str) -> tuple[str, list[np.ndarray]]:
    from facefind.vision import extract_embeddings, load_image_from_path

    try:
        img = load_image_from_path(img_path, max_side=MAX_IMAGE_SIDE)
        vecs = extract_embeddings(
            img,
            loaded_engine=_WORKER_ENGINE,
            engine_name=PRIMARY_ENGINE,
            enforce_detection=False,
            dense_fallback=True,
        )
        return normalize_posix_path(img_path), vecs
    except Exception:
        return normalize_posix_path(img_path), []


def collect_image_paths(root_dir: Path) -> list[str]:
    paths: list[str] = []
    for root, dirs, files in os.walk(root_dir):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for fname in sorted(files):
            if fname.lower().endswith(ALLOWED_EXTENSIONS):
                paths.append(os.path.join(root, fname))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Build compressed FaceFind .npz index with InsightFace")
    parser.add_argument("--input", default=".", help="Root folder containing event photo directories")
    parser.add_argument("--output", required=True, help="Output .npz path (e.g. databases/culrav_26_index.npz)")
    parser.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 4) // 4)))
    args = parser.parse_args()

    image_paths = collect_image_paths(Path(args.input))
    if not image_paths:
        print(f"No images found under {args.input}")
        return

    print(f"Indexing {len(image_paths):,} images with {args.workers} worker(s)...")
    t0 = time.time()
    threads = max(1, (os.cpu_count() or 4) // max(1, args.workers))

    out_paths: list[str] = []
    out_vecs: list[np.ndarray] = []

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(threads,),
    ) as pool:
        futures = [pool.submit(_process_image, p) for p in image_paths]
        for idx, fut in enumerate(as_completed(futures), start=1):
            rel_path, vecs = fut.result()
            for v in vecs:
                out_paths.append(rel_path)
                out_vecs.append(v)
            if idx % 50 == 0 or idx == len(image_paths):
                elapsed = time.time() - t0
                print(f"Processed {idx:,}/{len(image_paths):,} | Faces: {len(out_paths):,} | {elapsed:.1f}s")

    if not out_vecs:
        print("No faces detected across input folder.")
        return

    mat = np.ascontiguousarray(np.vstack(out_vecs), dtype=np.float32)
    index = FaceIndex(paths=out_paths, embeddings=mat, engine=PRIMARY_ENGINE)
    saved = save_npz_index(index, args.output, engine=PRIMARY_ENGINE)
    size_mb = saved.stat().st_size / (1024 * 1024)
    print(f"Saved {len(index):,} faces to {saved} ({size_mb:.2f} MB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

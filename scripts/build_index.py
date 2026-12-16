"""High-speed parallel local indexer using InsightFace buffalo_l (SCRFD + ArcFace R50).

Optionally generates a compact SQLite preview thumbnail pack (~10-20 KB/photo) alongside
the compressed .npz vector index so hosted web apps can preview matches without 25 MB RAWs.

Usage:
    python scripts/build_index.py --input ./Culrav26 --output databases/culrav_26_index.npz --thumbs-out databases/culrav_26_thumbs.db --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np

from facefind.config import ARCHIVE_PREVIEW_MAX_SIZE, MAX_IMAGE_SIDE, PRIMARY_ENGINE
from facefind.matcher import FaceIndex, load_face_index, normalize_posix_path, save_npz_index

ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
SKIP_DIRS = {".venv", "venv", "myenv", ".git", "__pycache__", "My_Matches", "sample_data", "databases"}

_WORKER_ENGINE = None


def _init_worker(threads_per_worker: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads_per_worker)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads_per_worker)
    from facefind.vision import load_face_models

    global _WORKER_ENGINE
    _WORKER_ENGINE = load_face_models(engine_name=PRIMARY_ENGINE)


def _process_image(task: tuple[str, bool]) -> tuple[str, list[np.ndarray], list[list[int] | None], bytes | None]:
    img_path, make_thumb = task
    from facefind.vision import encode_thumbnail_jpeg, extract_faces_with_boxes, load_image_from_path

    try:
        img = load_image_from_path(img_path, max_side=MAX_IMAGE_SIDE)
        pairs = extract_faces_with_boxes(
            img,
            loaded_engine=_WORKER_ENGINE,
            engine_name=PRIMARY_ENGINE,
            enforce_detection=False,
            dense_fallback=True,
            group_mode=True,
        )
        vecs = [v for v, _ in pairs]
        boxes = [b for _, b in pairs]
        thumb = (
            encode_thumbnail_jpeg(img, max_size=ARCHIVE_PREVIEW_MAX_SIZE, quality=72)
            if (make_thumb and vecs)
            else None
        )
        return normalize_posix_path(img_path), vecs, boxes, thumb
    except Exception:
        return normalize_posix_path(img_path), [], [], None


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
    parser.add_argument(
        "--thumbs-out",
        default=None,
        help="Optional output SQLite thumbnail DB (e.g. databases/culrav_26_thumbs.db)",
    )
    parser.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 4) // 4)))
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint files if present")
    args = parser.parse_args()

    image_paths = collect_image_paths(Path(args.input))
    if not image_paths:
        print(f"No images found under {args.input}")
        return

    out_path = Path(args.output)
    ckpt_npz = out_path.with_suffix(".ckpt.npz")
    ckpt_json = out_path.with_suffix(".ckpt.json")

    out_paths: list[str] = []
    out_vecs: list[np.ndarray] = []
    out_boxes: list[list[int] | None] = []
    scanned_set: set[str] = set()

    if args.resume and ckpt_npz.exists() and ckpt_json.exists():
        prev_db = load_face_index(ckpt_npz)
        out_paths = list(prev_db.paths)
        if prev_db.embeddings.size:
            out_vecs = [prev_db.embeddings[i].astype(np.float32) for i in range(len(prev_db))]
        if prev_db.bboxes is not None:
            out_boxes = list(prev_db.bboxes)
        else:
            out_boxes = [None] * len(out_paths)
        scanned_set = set(json.loads(ckpt_json.read_text(encoding="utf-8")))
        print(f"Resumed {len(scanned_set):,} scanned images ({len(out_paths):,} faces) from checkpoint.", flush=True)

    pending_paths = [p for p in image_paths if normalize_posix_path(p) not in scanned_set]
    total_all = len(image_paths)
    print(f"Indexing {len(pending_paths):,} remaining images ({total_all:,} total) with {args.workers} worker(s)...", flush=True)
    t0 = time.time()
    threads = max(1, (os.cpu_count() or 4) // max(1, args.workers))

    def _save_checkpoint() -> None:
        if out_vecs:
            mat_ckpt = np.ascontiguousarray(np.vstack(out_vecs), dtype=np.float32)
            has_boxes = all(b is not None for b in out_boxes)
            ckpt_db = FaceIndex(
                paths=out_paths,
                embeddings=mat_ckpt,
                engine=PRIMARY_ENGINE,
                bboxes=out_boxes if has_boxes else None,
            )
            tmp_npz = ckpt_npz.with_suffix(".tmp.npz")
            save_npz_index(ckpt_db, tmp_npz, engine=PRIMARY_ENGINE)
            tmp_npz.replace(ckpt_npz)
        tmp_json = ckpt_json.with_suffix(".tmp.json")
        tmp_json.write_text(json.dumps(sorted(scanned_set)), encoding="utf-8")
        tmp_json.replace(ckpt_json)

    thumb_conn = None
    if args.thumbs_out:
        from facefind.vision import init_thumbnail_db

        thumb_conn = init_thumbnail_db(args.thumbs_out)

    def _iter_results():
        if not pending_paths:
            return
        if args.workers <= 1:
            _init_worker(min(8, threads))
            for img_path in pending_paths:
                yield _process_image((img_path, thumb_conn is not None))
        else:
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_init_worker,
                initargs=(threads,),
            ) as pool:
                futures = [pool.submit(_process_image, (p, thumb_conn is not None)) for p in pending_paths]
                for fut in as_completed(futures):
                    yield fut.result()

    try:
        done_base = len(scanned_set)
        for idx, (rel_path, vecs, boxes, thumb_bytes) in enumerate(_iter_results(), start=1):
            scanned_set.add(rel_path)
            for v, b in zip(vecs, boxes):
                out_paths.append(rel_path)
                out_vecs.append(v)
                out_boxes.append(b)
            if thumb_conn is not None and thumb_bytes is not None:
                thumb_conn.execute(
                    "INSERT OR REPLACE INTO thumbnails (file_path, thumb) VALUES (?, ?)",
                    (rel_path, thumb_bytes),
                )
            done_total = done_base + idx
            if done_total % 100 == 0 and thumb_conn is not None:
                thumb_conn.commit()
            if idx % 100 == 0:
                _save_checkpoint()
            if idx % 50 == 0 or idx == len(pending_paths):
                elapsed = time.time() - t0
                print(f"Processed {done_total:,}/{total_all:,} | Faces: {len(out_paths):,} | {elapsed:.1f}s", flush=True)
    finally:
        if thumb_conn is not None:
            thumb_conn.commit()
            thumb_conn.close()

    if not out_vecs:
        print("No faces detected across input folder.")
        return

    mat = np.ascontiguousarray(np.vstack(out_vecs), dtype=np.float32)
    has_all_boxes = all(b is not None for b in out_boxes)
    index = FaceIndex(
        paths=out_paths,
        embeddings=mat,
        engine=PRIMARY_ENGINE,
        bboxes=out_boxes if has_all_boxes else None,
    )
    saved = save_npz_index(index, args.output, engine=PRIMARY_ENGINE)
    for leftover in (ckpt_npz, ckpt_json):
        if leftover.exists():
            leftover.unlink()
    size_mb = saved.stat().st_size / (1024 * 1024)
    print(f"Saved {len(index):,} faces to {saved} ({size_mb:.2f} MB) in {time.time() - t0:.1f}s")
    if args.thumbs_out:
        t_mb = Path(args.thumbs_out).stat().st_size / (1024 * 1024)
        print(f"Saved preview thumbnail pack to {args.thumbs_out} ({t_mb:.2f} MB)")


if __name__ == "__main__":
    main()

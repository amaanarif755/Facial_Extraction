"""Benchmark FaceFind Recall@K, Precision, and False Positives on labeled friend sets.

Supports two dataset layouts under --dataset:
1. manifest.json:
   [
     {
       "name": "friend_rare_1",
       "selfies": ["eval_data/friend_rare_1/front.jpg", "eval_data/friend_rare_1/left.jpg"],
       "positives": ["Desi Sync/DSC_0415.jpg"]
     }
   ]
2. Subfolder convention:
   <dataset>/<person_name>/selfies/*.jpg (or *.jpeg, *.png)
   <dataset>/<person_name>/positives.txt (one relative image path per line)

Usage:
    python scripts/evaluate.py --dataset ./eval_data --index databases/culrav_26_index.npz --compare-zscore
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from facefind.config import DEFAULT_THRESHOLD, PRIMARY_ENGINE
from facefind.matcher import (
    FaceIndex,
    calibrate_threshold_for_engine,
    find_matches,
    load_face_index,
    normalize_posix_path,
)
from facefind.vision import extract_selfie_embeddings, load_face_models

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


@dataclass
class LabeledSubject:
    """One labeled person with query selfie paths and ground-truth photo paths."""

    name: str
    selfies: list[Path]
    positives: set[str]


def _normalize_gt_path(path_str: str) -> str:
    cleaned = normalize_posix_path(path_str.strip())
    return cleaned[2:] if cleaned.startswith("./") else cleaned


def load_labeled_subjects(dataset_dir: str | Path) -> list[LabeledSubject]:
    """Load labeled evaluation subjects from manifest.json or <person>/selfies + positives.txt."""
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"Evaluation dataset directory not found: {root}")

    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        subjects: list[LabeledSubject] = []
        for item in raw:
            selfies = [Path(p) if Path(p).is_absolute() else (root / p if (root / p).exists() else Path(p)) for p in item["selfies"]]
            positives = {_normalize_gt_path(p) for p in item["positives"] if p.strip()}
            subjects.append(LabeledSubject(name=item["name"], selfies=selfies, positives=positives))
        return subjects

    subjects = []
    for sub_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        selfie_dir = sub_dir / "selfies"
        pos_file = sub_dir / "positives.txt"
        if not selfie_dir.is_dir() or not pos_file.is_file():
            continue
        selfies = sorted(p for p in selfie_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        positives = {
            _normalize_gt_path(line)
            for line in pos_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        if selfies and positives:
            subjects.append(LabeledSubject(name=sub_dir.name, selfies=selfies, positives=positives))
    return subjects


class _NamedBytesIO(io.BytesIO):
    def __init__(self, data: bytes, name: str) -> None:
        super().__init__(data)
        self.name = name


def evaluate_embeddings_against_index(
    subjects: Sequence[tuple[str, Sequence[Any], set[str]]],
    database: FaceIndex,
    threshold: float = DEFAULT_THRESHOLD,
    top_k: int = 40,
    use_cohort_zscore: bool = False,
    min_zscore: float = 2.5,
) -> dict[str, Any]:
    """Run FAISS retrieval for pre-extracted subject embeddings and compute Recall@K & Precision."""
    eff_thresh = calibrate_threshold_for_engine(threshold, database.engine)
    per_person: list[dict[str, Any]] = []

    for name, query_vecs, gt_paths in subjects:
        norm_gt = {_normalize_gt_path(p) for p in gt_paths}
        hits = find_matches(
            query_vecs,
            database,
            threshold=eff_thresh,
            top_n=top_k,
            verify_paths=False,
            use_cohort_zscore=use_cohort_zscore,
            min_zscore=min_zscore,
        )
        retrieved_paths = [_normalize_gt_path(h["path"]) for h in hits]
        tp = sum(1 for p in retrieved_paths if p in norm_gt)
        fp_paths = [p for p in retrieved_paths if p not in norm_gt]
        recall = (tp / len(norm_gt)) if norm_gt else 0.0
        precision = (tp / len(retrieved_paths)) if retrieved_paths else 0.0

        per_person.append(
            {
                "name": name,
                "gt_count": len(norm_gt),
                "retrieved": len(retrieved_paths),
                "tp": tp,
                "fp": len(fp_paths),
                "recall": round(recall, 4),
                "precision": round(precision, 4),
                "fp_examples": fp_paths[:5],
            }
        )

    def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"count": 0, "macro_recall": 0.0, "macro_precision": 0.0, "total_fp": 0}
        return {
            "count": len(rows),
            "macro_recall": round(sum(r["recall"] for r in rows) / len(rows), 4),
            "macro_precision": round(sum(r["precision"] for r in rows) / len(rows), 4),
            "total_fp": sum(r["fp"] for r in rows),
        }

    rare_rows = [r for r in per_person if 1 <= r["gt_count"] <= 3]
    frequent_rows = [r for r in per_person if r["gt_count"] >= 4]
    return {
        "threshold": threshold,
        "effective_threshold": eff_thresh,
        "top_k": top_k,
        "use_cohort_zscore": use_cohort_zscore,
        "min_zscore": min_zscore if use_cohort_zscore else None,
        "overall": _summarize(per_person),
        "rare_1_to_3": _summarize(rare_rows),
        "frequent_4_plus": _summarize(frequent_rows),
        "per_person": per_person,
    }


def _print_report(title: str, report: dict[str, Any]) -> None:
    print(f"\n=== {title} ===")
    print(
        f"Config: threshold={report['threshold']} (eff={report['effective_threshold']}) | "
        f"top_k={report['top_k']} | cohort_zscore={report['use_cohort_zscore']}"
    )
    ov = report["overall"]
    rare = report["rare_1_to_3"]
    print(
        f"Overall ({ov['count']} people): Recall@{report['top_k']}={ov['macro_recall']:.1%} | "
        f"Precision={ov['macro_precision']:.1%} | Total FP={ov['total_fp']}"
    )
    if rare["count"]:
        print(
            f"Rare 1-3 Photos ({rare['count']} people): Recall@{report['top_k']}={rare['macro_recall']:.1%} | "
            f"Precision={rare['macro_precision']:.1%} | Total FP={rare['total_fp']}"
        )
    print("-" * 78)
    for row in report["per_person"]:
        tag = "[1-3]" if row["gt_count"] <= 3 else "[4+ ]"
        print(
            f"{tag} {row['name']:<20} GT={row['gt_count']:<3} TP={row['tp']:<3} "
            f"FP={row['fp']:<3} Recall={row['recall']:.1%} Prec={row['precision']:.1%}"
        )
        if row["fp_examples"]:
            print(f"     Sample FP: {', '.join(row['fp_examples'])}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FaceFind accuracy on labeled friend selfies.")
    parser.add_argument("--dataset", required=True, help="Folder with manifest.json or <person>/selfies + positives.txt")
    parser.add_argument("--index", required=True, help="Path to .npz or .pkl face index")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="UI distance threshold")
    parser.add_argument("--top-k", type=int, default=40, help="Top-K retrieved photos per person")
    parser.add_argument("--zscore", action="store_true", help="Enable Cohort Z-Score normalization")
    parser.add_argument("--min-zscore", type=float, default=2.5, help="Minimum z-score when --zscore is enabled")
    parser.add_argument("--compare-zscore", action="store_true", help="Compare Baseline vs +Cohort Z-Score side-by-side")
    args = parser.parse_args()

    subjects = load_labeled_subjects(args.dataset)
    if not subjects:
        print(f"No labeled subjects found under {args.dataset}")
        return

    db = load_face_index(args.index)
    engine_name = db.engine or PRIMARY_ENGINE
    loaded_engine = load_face_models(engine_name)

    extracted: list[tuple[str, Sequence[Any], set[str]]] = []
    for subj in subjects:
        file_objs = [_NamedBytesIO(p.read_bytes(), p.name) for p in subj.selfies]
        vecs = extract_selfie_embeddings(file_objs, loaded_engine=loaded_engine, engine_name=engine_name)
        extracted.append((subj.name, vecs, subj.positives))

    if args.compare_zscore:
        base = evaluate_embeddings_against_index(
            extracted, db, threshold=args.threshold, top_k=args.top_k, use_cohort_zscore=False
        )
        _print_report("Baseline (Raw Cosine)", base)
        z_rep = evaluate_embeddings_against_index(
            extracted,
            db,
            threshold=args.threshold,
            top_k=args.top_k,
            use_cohort_zscore=True,
            min_zscore=args.min_zscore,
        )
        _print_report(f"Ablation (+Cohort Z-Score >= {args.min_zscore})", z_rep)
    else:
        rep = evaluate_embeddings_against_index(
            extracted,
            db,
            threshold=args.threshold,
            top_k=args.top_k,
            use_cohort_zscore=args.zscore,
            min_zscore=args.min_zscore,
        )
        _print_report("Evaluation Report", rep)


if __name__ == "__main__":
    main()

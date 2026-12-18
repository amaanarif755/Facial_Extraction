"""FAISS-accelerated cosine matching, engine detection, and memory-safe index I/O."""

from __future__ import annotations

import gc
import io
import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

import faiss
import numpy as np

from facefind.config import LEGACY_ENGINE, PRIMARY_ENGINE


def normalize_posix_path(path: str) -> str:
    """Normalize Windows/Unix separators so Linux Cloud parses Windows-indexed paths cleanly."""
    return str(path).replace("\\", "/")


def split_folder_and_name(path: str, default_folder: str = "Gallery") -> tuple[str, str]:
    """Return (folder_name, file_name) from a Windows or POSIX relative path."""
    posix = PurePosixPath(normalize_posix_path(path))
    file_name = posix.name or str(path)
    parent_name = posix.parent.name
    if not parent_name or parent_name == ".":
        parent_name = default_folder
    return parent_name, file_name


def infer_engine_from_embeddings(embeddings: np.ndarray, explicit_engine: str | None = None) -> str:
    """Infer whether embeddings came from InsightFace (unit-norm) or legacy DeepFace ArcFace."""
    if explicit_engine in (PRIMARY_ENGINE, LEGACY_ENGINE):
        return explicit_engine
    if embeddings.size == 0:
        return PRIMARY_ENGINE

    sample = embeddings[: min(32, embeddings.shape[0])]
    norms = np.linalg.norm(sample, axis=1)
    median_norm = float(np.median(norms)) if norms.size else 1.0
    return PRIMARY_ENGINE if 0.90 <= median_norm <= 1.10 else LEGACY_ENGINE


def calibrate_threshold_for_engine(threshold: float, engine_name: str) -> float:
    """Map UI slider threshold cleanly to the active model's calibrated cosine distance scale.

    InsightFace ArcFace R50 produces ~0.00-0.24 similarity on strangers (>0.76 distance),
    supporting 0.55-0.72 distances cleanly. Legacy DeepFace ArcFace clusters strangers tighter
    around 0.62-0.70, so we remap to [0.44, 0.61] to prevent false-positive spikes.
    """
    if engine_name != LEGACY_ENGINE:
        return float(threshold)
    # Linear map: 0.55 -> 0.50, 0.66 -> 0.56, 0.72 -> 0.60 (clamped to [0.44, 0.61])
    mapped = 0.50 + (float(threshold) - 0.55) * (0.10 / 0.17)
    return round(max(0.44, min(0.61, mapped)), 4)


@dataclass
class FaceIndex:
    """Memory-efficient FAISS-backed index of face paths, embeddings, and optional bboxes."""

    paths: list[str]
    embeddings: np.ndarray  # shape: (N, D), dtype: float32
    engine: str = PRIMARY_ENGINE
    bboxes: list[list[int] | None] | None = None
    _faiss_index: Any = field(default=None, init=False, repr=False, compare=False)

    def __len__(self) -> int:
        return len(self.paths)

    def get_faiss_index(self) -> Any:
        """Lazily build and cache a FAISS inner-product index over L2-normalized vectors."""
        if self._faiss_index is not None:
            return self._faiss_index
        if self.embeddings.size == 0:
            return None

        dim = int(self.embeddings.shape[1])
        vectors = np.ascontiguousarray(self.embeddings, dtype=np.float32).copy()
        faiss.normalize_L2(vectors)

        n_vecs = vectors.shape[0]
        if n_vecs >= 50_000:
            nlist = min(256, max(16, int(np.sqrt(n_vecs))))
            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
            index.train(vectors)
            index.add(vectors)
            index.nprobe = min(32, nlist)
        else:
            index = faiss.IndexFlatIP(dim)
            index.add(vectors)

        del vectors
        self._faiss_index = index
        return self._faiss_index


def cosine_distance(vec_a: np.ndarray | Sequence[float], vec_b: np.ndarray | Sequence[float]) -> float:
    """Return cosine distance (1 - cosine_similarity) in [0.0, 2.0]."""
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)

    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Embedding shape mismatch: {a.shape} vs {b.shape}")

    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0

    similarity = float(np.dot(a, b) / (norm_a * norm_b))
    similarity = max(-1.0, min(1.0, similarity))
    return 1.0 - similarity


def _to_face_index(database: FaceIndex | Sequence[dict[str, Any]]) -> FaceIndex:
    if isinstance(database, FaceIndex):
        return database
    # Duck-type guard across Streamlit hot-reloads where @st.cache_resource may hold a prior FaceIndex class ref
    if hasattr(database, "paths") and hasattr(database, "embeddings") and hasattr(database, "get_faiss_index"):
        rebound = FaceIndex(
            paths=database.paths,
            embeddings=database.embeddings,
            engine=getattr(database, "engine", PRIMARY_ENGINE),
            bboxes=getattr(database, "bboxes", None),
        )
        rebound._faiss_index = getattr(database, "_faiss_index", None)
        return rebound

    paths: list[str] = []
    vectors: list[np.ndarray] = []
    bboxes: list[list[int] | None] = []
    for entry in database:
        if isinstance(entry, dict) and "embedding" in entry and "file_path" in entry:
            paths.append(normalize_posix_path(entry["file_path"]))
            vectors.append(np.asarray(entry["embedding"], dtype=np.float32))
            bboxes.append(entry.get("bbox"))

    if not vectors:
        return FaceIndex(paths=[], embeddings=np.empty((0, 0), dtype=np.float32), engine=PRIMARY_ENGINE)

    mat = np.ascontiguousarray(np.vstack(vectors), dtype=np.float32)
    engine = infer_engine_from_embeddings(mat)
    has_boxes = any(b is not None for b in bboxes)
    return FaceIndex(paths=paths, embeddings=mat, engine=engine, bboxes=bboxes if has_boxes else None)


def _compute_cohort_params(sorted_sims_row: np.ndarray) -> tuple[float, float] | None:
    """Estimate background stranger similarity (mean, std) from ranks 50..500."""
    n_sims = int(sorted_sims_row.shape[0])
    if n_sims < 150:
        return None
    start = min(50, n_sims // 5)
    end = min(500, n_sims)
    bg = sorted_sims_row[start:end]
    if bg.size < 20:
        return None
    mu = float(np.mean(bg))
    sigma = max(1e-4, float(np.std(bg)))
    return mu, sigma


def find_matches(
    selfie_embeddings: Sequence[np.ndarray | Sequence[float]],
    database: FaceIndex | Sequence[dict[str, Any]],
    threshold: float = 0.60,
    top_n: int | None = 30,
    verify_paths: bool = True,
    use_cohort_zscore: bool = False,
    min_zscore: float = 2.5,
) -> list[dict[str, Any]]:
    """Search FAISS cosine index across selfie embeddings and deduplicate by photo path."""
    if not selfie_embeddings:
        raise ValueError("At least one selfie embedding is required.")

    index = _to_face_index(database)
    if len(index) == 0:
        return []

    queries = np.ascontiguousarray(
        np.vstack([np.asarray(v, dtype=np.float32) for v in selfie_embeddings]),
        dtype=np.float32,
    )
    if queries.ndim != 2 or queries.shape[1] != index.embeddings.shape[1]:
        raise ValueError(
            f"Embedding shape mismatch: query {queries.shape} vs index {index.embeddings.shape}"
        )

    q_norms = np.linalg.norm(queries, axis=1)
    valid_mask = q_norms > 0.0
    if not np.any(valid_mask):
        return []

    valid_queries = np.ascontiguousarray(queries[valid_mask], dtype=np.float32).copy()
    faiss.normalize_L2(valid_queries)

    faiss_index = index.get_faiss_index()
    if faiss_index is None:
        return []

    n_total = len(index)
    search_k = n_total if n_total <= 5_000 else min(n_total, max(2_000, (top_n or 30) * 40))
    sims_mat, idx_mat = faiss_index.search(valid_queries, search_k)

    best_dist_by_idx: dict[int, float] = {}
    best_z_by_idx: dict[int, float] = {}
    for q_row in range(sims_mat.shape[0]):
        row_valid = idx_mat[q_row] >= 0
        cohort = _compute_cohort_params(sims_mat[q_row, row_valid]) if use_cohort_zscore else None
        for col in range(sims_mat.shape[1]):
            cand_idx = int(idx_mat[q_row, col])
            if cand_idx < 0:
                continue
            if float(np.linalg.norm(index.embeddings[cand_idx])) == 0.0:
                sim = 0.0
                dist = 1.0
            else:
                sim = float(np.clip(sims_mat[q_row, col], -1.0, 1.0))
                dist = 1.0 - sim

            z_val: float | None = None
            if cohort is not None:
                mu, sigma = cohort
                z_val = (sim - mu) / sigma
                if z_val < min_zscore:
                    continue

            if dist <= threshold:
                prev = best_dist_by_idx.get(cand_idx)
                if prev is None or dist < prev:
                    best_dist_by_idx[cand_idx] = dist
                if z_val is not None:
                    prev_z = best_z_by_idx.get(cand_idx)
                    if prev_z is None or z_val > prev_z:
                        best_z_by_idx[cand_idx] = z_val

    if not best_dist_by_idx:
        return []

    sorted_candidates = sorted(best_dist_by_idx.items(), key=lambda item: item[1])

    unique_matches: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for cand_idx, dist in sorted_candidates:
        path = index.paths[cand_idx]
        if path in seen_paths:
            continue
        if verify_paths and not os.path.exists(path):
            continue
        bbox = (
            index.bboxes[cand_idx]
            if (index.bboxes is not None and cand_idx < len(index.bboxes))
            else None
        )
        entry: dict[str, Any] = {
            "path": path,
            "distance": float(dist),
            "score_percent": round(max(0.0, 1.0 - float(dist)) * 100.0, 1),
            "bbox": bbox,
            "vector_idx": cand_idx,
        }
        if cand_idx in best_z_by_idx:
            entry["z_score"] = round(float(best_z_by_idx[cand_idx]), 2)
        unique_matches.append(entry)
        seen_paths.add(path)
        if top_n is not None and len(unique_matches) >= top_n:
            break

    return unique_matches


def load_pickle_database(db_path: str | Path) -> list[dict[str, Any]]:
    """Load a precomputed pickle embedding index and cast vectors to float32."""
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"Index file not found: {path}")

    with path.open("rb") as fh:
        data = pickle.load(fh)

    return _normalize_pickle_records(data, source=str(path))


def _normalize_pickle_records(data: Any, source: str) -> list[dict[str, Any]]:
    if isinstance(data, dict) and "paths" in data and "embeddings" in data:
        paths = [normalize_posix_path(p) for p in data["paths"]]
        embs = np.asarray(data["embeddings"], dtype=np.float32)
        return [{"file_path": p, "embedding": e} for p, e in zip(paths, embs)]

    if not isinstance(data, list):
        raise ValueError(f"Invalid index format in {source}: expected a list of face records.")

    normalized: list[dict[str, Any]] = []
    for item in data:
        if isinstance(item, dict) and "file_path" in item and "embedding" in item:
            normalized.append(
                {
                    "file_path": normalize_posix_path(item["file_path"]),
                    "embedding": np.asarray(item["embedding"], dtype=np.float32),
                }
            )
    return normalized


def _pickle_payload_to_face_index(data: Any, source: str) -> FaceIndex:
    """Convert raw pickle structure directly into a compact FaceIndex and free Python objects."""
    if isinstance(data, dict) and "paths" in data and "embeddings" in data:
        paths = [normalize_posix_path(p) for p in data["paths"]]
        mat = np.ascontiguousarray(data["embeddings"], dtype=np.float32)
        explicit_engine = data.get("engine")
        engine = infer_engine_from_embeddings(mat, explicit_engine=explicit_engine)
        return FaceIndex(paths=paths, embeddings=mat, engine=engine)

    if not isinstance(data, list):
        raise ValueError(f"Invalid index format in {source}: expected a list of face records.")

    paths: list[str] = []
    vectors: list[np.ndarray] = []
    for item in data:
        if isinstance(item, dict) and "file_path" in item and "embedding" in item:
            paths.append(normalize_posix_path(item["file_path"]))
            vectors.append(np.asarray(item["embedding"], dtype=np.float32))

    if not vectors:
        raise ValueError(f"No valid face embeddings found inside '{source}'.")

    mat = np.ascontiguousarray(np.vstack(vectors), dtype=np.float32)
    del vectors
    gc.collect()
    engine = infer_engine_from_embeddings(mat)
    return FaceIndex(paths=paths, embeddings=mat, engine=engine)


def _load_npz_from_fileobj(file_obj: Any, source: str) -> FaceIndex:
    with np.load(file_obj, allow_pickle=False) as data:
        if "embeddings" not in data or "paths" not in data:
            raise ValueError(f"Invalid .npz index in {source}: expected 'embeddings' and 'paths'.")
        embeddings = np.ascontiguousarray(data["embeddings"], dtype=np.float32)
        paths = [normalize_posix_path(p) for p in data["paths"].tolist()]
        explicit_engine = str(data["engine"][0]) if "engine" in data and len(data["engine"]) > 0 else None
        bboxes = data["bboxes"].tolist() if "bboxes" in data else None

    if len(paths) != embeddings.shape[0]:
        raise ValueError(f"Corrupt .npz index in {source}: path/embedding count mismatch.")

    engine = infer_engine_from_embeddings(embeddings, explicit_engine=explicit_engine)
    return FaceIndex(paths=paths, embeddings=embeddings, engine=engine, bboxes=bboxes)


def load_face_index(db_path: str | Path) -> FaceIndex:
    """Load either a compressed .npz or .pkl face index into a compact FAISS-ready FaceIndex."""
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"Index file not found: {path}")

    if path.suffix.lower() == ".npz":
        return _load_npz_from_fileobj(path, source=str(path))

    with path.open("rb") as fh:
        data = pickle.load(fh)
    index = _pickle_payload_to_face_index(data, source=str(path))
    del data
    gc.collect()
    return index


def load_index_from_bytes(raw_bytes: bytes, filename: str) -> FaceIndex:
    """Parse an uploaded .npz or .pkl training index file into compact memory."""
    if not raw_bytes:
        raise ValueError(f"Uploaded index file '{filename}' is empty.")

    lower = filename.lower()
    if lower.endswith(".npz"):
        return _load_npz_from_fileobj(io.BytesIO(raw_bytes), source=filename)
    if lower.endswith(".pkl"):
        data = pickle.loads(raw_bytes)
        index = _pickle_payload_to_face_index(data, source=filename)
        del data
        gc.collect()
        return index

    raise ValueError("Unsupported training index format. Upload a .pkl or .npz file.")


def save_npz_index(
    database: FaceIndex | Sequence[dict[str, Any]],
    output_path: str | Path,
    engine: str | None = None,
) -> Path:
    """Export a face index to a compressed float16 .npz archive (~80% smaller than pickle)."""
    index = _to_face_index(database)
    resolved_engine = engine or index.engine
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {
        "embeddings": index.embeddings.astype(np.float16),
        "paths": np.asarray(index.paths),
        "engine": np.asarray([resolved_engine]),
    }
    if index.bboxes is not None and all(b is not None for b in index.bboxes):
        kwargs["bboxes"] = np.asarray(index.bboxes, dtype=np.int32)
    np.savez_compressed(out, **kwargs)
    return out

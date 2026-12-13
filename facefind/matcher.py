"""Cosine-similarity matching and index loading utilities for FaceFind."""

from __future__ import annotations

import io
import os
import pickle
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

import numpy as np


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


@dataclass
class FaceIndex:
    """Memory-efficient vectorized index of face paths and float32 embeddings."""

    paths: list[str]
    embeddings: np.ndarray  # shape: (N, D), dtype: float32

    def __len__(self) -> int:
        return len(self.paths)


def cosine_distance(vec_a: np.ndarray | Sequence[float], vec_b: np.ndarray | Sequence[float]) -> float:
    """Return cosine distance (1 - cosine_similarity) in [0.0, 2.0].

    Returns 1.0 safely if either vector has zero norm.
    """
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

    paths: list[str] = []
    vectors: list[np.ndarray] = []
    for entry in database:
        if isinstance(entry, dict) and "embedding" in entry and "file_path" in entry:
            paths.append(normalize_posix_path(entry["file_path"]))
            vectors.append(np.asarray(entry["embedding"], dtype=np.float32))

    if not vectors:
        return FaceIndex(paths=[], embeddings=np.empty((0, 0), dtype=np.float32))
    return FaceIndex(paths=paths, embeddings=np.vstack(vectors).astype(np.float32, copy=False))


def find_matches(
    selfie_embeddings: Sequence[np.ndarray | Sequence[float]],
    database: FaceIndex | Sequence[dict[str, Any]],
    threshold: float = 0.60,
    top_n: int | None = 30,
    verify_paths: bool = True,
) -> list[dict[str, Any]]:
    """Match selfie embeddings against indexed face entries and deduplicate by photo path."""
    if not selfie_embeddings:
        raise ValueError("At least one selfie embedding is required.")

    index = _to_face_index(database)
    if len(index) == 0:
        return []

    queries = np.vstack([np.asarray(v, dtype=np.float32) for v in selfie_embeddings])
    if queries.ndim != 2 or queries.shape[1] != index.embeddings.shape[1]:
        raise ValueError(
            f"Embedding shape mismatch: query {queries.shape} vs index {index.embeddings.shape}"
        )

    db_vecs = index.embeddings
    db_norms = np.linalg.norm(db_vecs, axis=1, keepdims=True)
    q_norms = np.linalg.norm(queries, axis=1, keepdims=True)

    # Guard against zero-norm vectors without producing NaNs
    safe_db = np.divide(db_vecs, np.where(db_norms == 0.0, 1.0, db_norms))
    safe_q = np.divide(queries, np.where(q_norms == 0.0, 1.0, q_norms))

    sims = safe_db @ safe_q.T  # shape: (N, Q)
    sims = np.clip(sims, -1.0, 1.0)
    dists = 1.0 - sims

    # Zero-norm vectors always have distance 1.0
    zero_db = (db_norms[:, 0] == 0.0)[:, None]
    zero_q = (q_norms[:, 0] == 0.0)[None, :]
    dists = np.where(zero_db | zero_q, 1.0, dists)

    best_dists = np.min(dists, axis=1)
    hit_indices = np.where(best_dists <= threshold)[0]
    if hit_indices.size == 0:
        return []

    sorted_hits = hit_indices[np.argsort(best_dists[hit_indices])]

    unique_matches: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for idx in sorted_hits:
        path = index.paths[int(idx)]
        if path in seen_paths:
            continue
        if verify_paths and not os.path.exists(path):
            continue
        dist = float(best_dists[int(idx)])
        unique_matches.append(
            {
                "path": path,
                "distance": dist,
                "score_percent": round(max(0.0, 1.0 - dist) * 100.0, 1),
            }
        )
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


def _load_npz_from_fileobj(file_obj: Any, source: str) -> FaceIndex:
    with np.load(file_obj, allow_pickle=False) as data:
        if "embeddings" not in data or "paths" not in data:
            raise ValueError(f"Invalid .npz index in {source}: expected 'embeddings' and 'paths'.")
        embeddings = np.asarray(data["embeddings"], dtype=np.float32)
        paths = [normalize_posix_path(p) for p in data["paths"].tolist()]
    if len(paths) != embeddings.shape[0]:
        raise ValueError(f"Corrupt .npz index in {source}: path/embedding count mismatch.")
    return FaceIndex(paths=paths, embeddings=embeddings)


def load_face_index(db_path: str | Path) -> FaceIndex:
    """Load either a compressed .npz or legacy .pkl face index into a compact FaceIndex."""
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"Index file not found: {path}")

    if path.suffix.lower() == ".npz":
        return _load_npz_from_fileobj(path, source=str(path))

    records = load_pickle_database(path)
    return _to_face_index(records)


def load_index_from_bytes(raw_bytes: bytes, filename: str) -> FaceIndex:
    """Parse an uploaded .npz or .pkl training index file in memory."""
    if not raw_bytes:
        raise ValueError(f"Uploaded index file '{filename}' is empty.")

    lower = filename.lower()
    if lower.endswith(".npz"):
        return _load_npz_from_fileobj(io.BytesIO(raw_bytes), source=filename)
    if lower.endswith(".pkl"):
        data = pickle.loads(raw_bytes)
        records = _normalize_pickle_records(data, source=filename)
        if not records:
            raise ValueError(f"No valid face embeddings found inside '{filename}'.")
        return _to_face_index(records)

    raise ValueError("Unsupported training index format. Upload a .pkl or .npz file.")


def save_npz_index(database: FaceIndex | Sequence[dict[str, Any]], output_path: str | Path) -> Path:
    """Export a face index to a compressed float16 .npz archive (~80% smaller than pickle)."""
    index = _to_face_index(database)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        embeddings=index.embeddings.astype(np.float16),
        paths=np.asarray(index.paths),
    )
    return out

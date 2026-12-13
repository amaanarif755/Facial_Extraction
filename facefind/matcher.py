"""Cosine-similarity matching and index loading utilities for FaceFind."""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any, Sequence

import numpy as np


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


def find_matches(
    selfie_embeddings: Sequence[np.ndarray | Sequence[float]],
    database: Sequence[dict[str, Any]],
    threshold: float = 0.60,
    top_n: int | None = 30,
    verify_paths: bool = True,
) -> list[dict[str, Any]]:
    """Match selfie embeddings against indexed face entries and deduplicate by photo path."""
    if not selfie_embeddings:
        raise ValueError("At least one selfie embedding is required.")

    raw_matches: list[dict[str, Any]] = []
    for entry in database:
        if not isinstance(entry, dict) or "embedding" not in entry or "file_path" not in entry:
            continue

        stored_vec = np.asarray(entry["embedding"], dtype=np.float32)
        best_distance = min(cosine_distance(selfie_vec, stored_vec) for selfie_vec in selfie_embeddings)

        if best_distance <= threshold:
            raw_matches.append(
                {
                    "path": entry["file_path"],
                    "distance": best_distance,
                    "score_percent": round(max(0.0, 1.0 - best_distance) * 100.0, 1),
                }
            )

    raw_matches.sort(key=lambda item: item["distance"])

    unique_matches: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for match in raw_matches:
        path = match["path"]
        if path in seen_paths:
            continue
        if verify_paths and not os.path.exists(path):
            continue
        unique_matches.append(match)
        seen_paths.add(path)
        if top_n is not None and len(unique_matches) >= top_n:
            break

    return unique_matches


def load_pickle_database(db_path: str | Path) -> list[dict[str, Any]]:
    """Load a precomputed pickle embedding index and cast vectors to float32 to save RAM."""
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"Index file not found: {path}")

    with path.open("rb") as fh:
        data = pickle.load(fh)

    if not isinstance(data, list):
        raise ValueError(f"Invalid index format in {path}: expected a list of face records.")

    normalized: list[dict[str, Any]] = []
    for item in data:
        if isinstance(item, dict) and "file_path" in item and "embedding" in item:
            normalized.append(
                {
                    "file_path": str(item["file_path"]),
                    "embedding": np.asarray(item["embedding"], dtype=np.float32),
                }
            )
    return normalized

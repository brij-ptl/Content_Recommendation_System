"""Sparse cosine similarity utilities with strict zero-score filtering & stable ranking."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine_similarity

from ml.config.ml_config import DEFAULT_SIMILARITY_CONFIG


def compute_item_similarities(feature_matrix: csr_matrix, item_index: int) -> np.ndarray:
    """Compute cosine similarity between one item and all items in `feature_matrix`."""
    if item_index < 0 or item_index >= feature_matrix.shape[0]:
        raise IndexError(
            f"item_index {item_index} out of bounds for matrix with {feature_matrix.shape[0]} rows."
        )
    item_vector = feature_matrix[item_index]
    scores = sk_cosine_similarity(item_vector, feature_matrix, dense_output=True).ravel()
    return scores.astype(np.float32, copy=False)


def compute_batch_similarities(
    feature_matrix: csr_matrix,
    item_indices: np.ndarray | list[int],
) -> np.ndarray:
    """Compute cosine similarity rows for a batch of item indices."""
    subset = feature_matrix[item_indices]
    return sk_cosine_similarity(subset, feature_matrix, dense_output=True).astype(
        np.float32, copy=False
    )


def compute_top_k_indices(
    scores: np.ndarray,
    exclude_index: int,
    top_k: int,
    allowed_indices: np.ndarray | None = None,
    min_similarity: float = DEFAULT_SIMILARITY_CONFIG.min_similarity,
) -> tuple[np.ndarray, np.ndarray]:
    """Return top-K item indices and similarity scores, strictly excluding zero/low matches.

    Never pads results with zero-similarity unrelated items just to reach `top_k`.
    Uses deterministic tie-breaking by index so ranking is reproducible.
    """
    work = np.asarray(scores, dtype=np.float32).copy()
    work[exclude_index] = -1.0

    if allowed_indices is not None:
        mask = np.ones(work.shape[0], dtype=bool)
        mask[allowed_indices] = False
        mask[exclude_index] = True
        work[mask] = -1.0

    valid_idx = np.flatnonzero(work >= float(min_similarity))
    if valid_idx.size == 0 or top_k <= 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32)

    valid_scores = work[valid_idx]
    # Stable descending sort on score, ascending on index for deterministic tie-breaks
    order = np.lexsort((valid_idx, -valid_scores))
    k = min(int(top_k), order.size)
    top_idx = valid_idx[order[:k]]
    top_scores = work[top_idx]
    return top_idx.astype(np.int64), top_scores.astype(np.float32)


def compute_channel_similarities(
    feature_matrix: csr_matrix,
    channel_slices: Dict[str, Tuple[int, int]],
    source_index: int,
    candidate_index: int,
) -> Dict[str, float]:
    """Compute independent cosine similarity (0.0 to 1.0) per feature channel.

    Note: Because each channel block is scaled by its weight before global L2
    normalization, slicing the block and re-normalizing recovers the true unweighted
    cosine similarity for that individual channel — never confusing channel similarity
    with weighted contribution.
    """
    breakdown: Dict[str, float] = {}
    for channel, (start, end) in channel_slices.items():
        if end <= start:
            continue
        vec_a = feature_matrix[source_index, start:end]
        vec_b = feature_matrix[candidate_index, start:end]
        norm_a = float(np.sqrt(vec_a.multiply(vec_a).sum()))
        norm_b = float(np.sqrt(vec_b.multiply(vec_b).sum()))
        if norm_a == 0.0 or norm_b == 0.0:
            breakdown[channel] = 0.0
        else:
            dot = float(vec_a.multiply(vec_b).sum())
            sim = max(0.0, min(1.0, dot / (norm_a * norm_b)))
            breakdown[channel] = round(sim, 4)
    return breakdown

"""Full and sparse top-K similarity matrix builders."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine_similarity


def build_similarity_matrix(feature_matrix: csr_matrix, max_rows: int = 10000) -> np.ndarray:
    """Build a dense cosine similarity matrix when catalog size is within `max_rows`."""
    n_items = feature_matrix.shape[0]
    if n_items > max_rows:
        raise ValueError(
            f"Catalog has {n_items} items, exceeding dense max_rows={max_rows}. "
            "Use sparse top-K or per-query similarity computation instead."
        )
    sim = sk_cosine_similarity(feature_matrix, dense_output=True).astype(np.float32)
    return sim


def build_topk_neighbor_cache(
    feature_matrix: csr_matrix,
    top_k: int = 50,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute top-K nearest neighbors in memory-safe batches.

    Returns:
        neighbor_indices: int32 array of shape (N, top_k)
        neighbor_scores: float32 array of shape (N, top_k)
    """
    n_items = feature_matrix.shape[0]
    k = min(top_k, max(0, n_items - 1))
    neighbor_indices = np.zeros((n_items, k), dtype=np.int32)
    neighbor_scores = np.zeros((n_items, k), dtype=np.float32)

    for start in range(0, n_items, batch_size):
        end = min(start + batch_size, n_items)
        batch_sim = sk_cosine_similarity(
            feature_matrix[start:end], feature_matrix, dense_output=True
        ).astype(np.float32)

        for local_i, global_i in enumerate(range(start, end)):
            batch_sim[local_i, global_i] = -1.0

        part = np.argpartition(batch_sim, -k, axis=1)[:, -k:]
        part_scores = np.take_along_axis(batch_sim, part, axis=1)
        order = np.argsort(-part_scores, axis=1)

        neighbor_indices[start:end] = np.take_along_axis(part, order, axis=1).astype(np.int32)
        neighbor_scores[start:end] = np.take_along_axis(part_scores, order, axis=1).astype(np.float32)

    return neighbor_indices, neighbor_scores

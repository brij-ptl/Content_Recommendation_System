"""Diagnostic analysis utilities for cosine similarity score distributions."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy.sparse import csr_matrix

from ml.similarity.cosine_similarity import compute_item_similarities


def summarize_similarity_scores(scores: np.ndarray) -> Dict[str, float]:
    """Compute summary statistics over a 1D array of similarity scores."""
    if scores.size == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "p25": 0.0,
            "median": 0.0,
            "p75": 0.0,
            "p95": 0.0,
            "max": 0.0,
        }
    return {
        "count": int(scores.size),
        "mean": round(float(np.mean(scores)), 4),
        "std": round(float(np.std(scores)), 4),
        "min": round(float(np.min(scores)), 4),
        "p25": round(float(np.percentile(scores, 25)), 4),
        "median": round(float(np.percentile(scores, 50)), 4),
        "p75": round(float(np.percentile(scores, 75)), 4),
        "p95": round(float(np.percentile(scores, 95)), 4),
        "max": round(float(np.max(scores)), 4),
    }


def analyze_catalog_similarity_distribution(
    feature_matrix: csr_matrix,
    sample_indices: List[int],
    top_k: int = 10,
) -> Dict[str, Dict[str, float]]:
    """Analyze both overall and top-K similarity distributions across sampled titles."""
    all_scores_list: List[np.ndarray] = []
    topk_scores_list: List[np.ndarray] = []

    for idx in sample_indices:
        row_scores = compute_item_similarities(feature_matrix, idx)
        row_scores[idx] = -1.0
        valid = row_scores[row_scores >= 0.0]
        if valid.size == 0:
            continue
        all_scores_list.append(valid)
        k = min(top_k, valid.size)
        topk = np.partition(valid, -k)[-k:]
        topk_scores_list.append(topk)

    all_concat = np.concatenate(all_scores_list) if all_scores_list else np.array([], dtype=np.float32)
    topk_concat = np.concatenate(topk_scores_list) if topk_scores_list else np.array([], dtype=np.float32)

    return {
        "overall_distribution": summarize_similarity_scores(all_concat),
        "topk_distribution": summarize_similarity_scores(topk_concat),
    }

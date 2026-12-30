"""Evaluation framework for content-based Netflix recommendations.

IMPORTANT METHODOLOGICAL NOTE:
    This dataset has no user interaction, rating, or click logs. Therefore:
    - Precision@K, Recall@K, and F1@K below are **metadata-based proxy metrics**
      computed using canonical genre overlap (Jaccard similarity >= 0.50 or shared
      director) as the relevance definition. They measure metadata consistency and
      retrieval coherence — NOT actual user satisfaction.
    - Intra-list similarity, diversity, catalog coverage, average similarity, and
      execution time are **descriptive / structural metrics** that do not require
      ground-truth user labels.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Set

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine_similarity

from ml.config.ml_config import DEFAULT_RECOMMENDATION_CONFIG, EVALUATION_REPORTS_DIR
from ml.feature_engineering.genre_features import extract_canonical_genres
from ml.similarity.cosine_similarity import compute_item_similarities, compute_top_k_indices
from ml.similarity.similarity_analyzer import summarize_similarity_scores


logger = logging.getLogger(__name__)


def _build_genre_sets(df: pd.DataFrame) -> List[Set[str]]:
    if "canonical_genres" in df.columns:
        return [set(g) if isinstance(g, (list, set, tuple)) else set() for g in df["canonical_genres"]]
    return [set(extract_canonical_genres(str(val))) for val in df["listed_in"].fillna("")]


def _build_director_sets(df: pd.DataFrame) -> List[Set[str]]:
    out: List[Set[str]] = []
    for val in df["director"].fillna("").astype(str):
        cleaned = val.strip().lower()
        if not cleaned or cleaned in {"unknown", "not given"}:
            out.append(set())
        else:
            out.append({p.strip() for p in cleaned.split(",") if p.strip()})
    return out


def _is_proxy_relevant(
    src_genres: Set[str],
    cand_genres: Set[str],
    src_dirs: Set[str],
    cand_dirs: Set[str],
    jaccard_threshold: float = 0.5,
) -> bool:
    """Proxy relevance: shared director OR canonical genre Jaccard >= threshold."""
    if src_dirs and cand_dirs and (src_dirs & cand_dirs):
        return True
    if not src_genres or not cand_genres:
        return False
    inter = len(src_genres & cand_genres)
    union = len(src_genres | cand_genres)
    return (inter / union) >= jaccard_threshold if union > 0 else False


def evaluate_representation(
    name: str,
    df: pd.DataFrame,
    feature_matrix: csr_matrix,
    k: int = 10,
    sample_size: int = DEFAULT_RECOMMENDATION_CONFIG.eval_sample_size,
    random_seed: int = DEFAULT_RECOMMENDATION_CONFIG.random_seed,
    jaccard_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Evaluate a sparse feature representation on a reproducible catalog sample."""
    n_items = len(df)
    rng = np.random.default_rng(random_seed)
    actual_sample = min(sample_size, n_items)
    sample_indices = sorted(rng.choice(n_items, size=actual_sample, replace=False).tolist())

    genre_sets = _build_genre_sets(df)
    director_sets = _build_director_sets(df)
    types_arr = df["type"].astype(str).tolist()

    precisions: List[float] = []
    recalls: List[float] = []
    f1_scores: List[float] = []
    intra_list_sims: List[float] = []
    rec_scores_all: List[float] = []
    recommended_items: Set[int] = set()
    cross_type_hits = 0
    total_recs = 0

    t_start = time.perf_counter()

    # Pre-check total relevant items per sampled query using exact proxy definition.
    for src_idx in sample_indices:
        scores = compute_item_similarities(feature_matrix, src_idx)
        top_idx, top_scores = compute_top_k_indices(scores, exclude_index=src_idx, top_k=k)
        if top_idx.size == 0:
            continue

        src_g = genre_sets[src_idx]
        src_d = director_sets[src_idx]
        src_t = types_arr[src_idx]

        # Count hits in top-K
        hits = 0
        for cand_idx, score in zip(top_idx.tolist(), top_scores.tolist()):
            recommended_items.add(cand_idx)
            rec_scores_all.append(float(score))
            total_recs += 1
            if types_arr[cand_idx] != src_t:
                cross_type_hits += 1
            if _is_proxy_relevant(src_g, genre_sets[cand_idx], src_d, director_sets[cand_idx], jaccard_threshold):
                hits += 1

        # Count total relevant pool size (capped denominator avoids trivial 0 for huge genres)
        rel_total = 0
        for j in range(n_items):
            if j == src_idx:
                continue
            if _is_proxy_relevant(src_g, genre_sets[j], src_d, director_sets[j], jaccard_threshold):
                rel_total += 1

        p_at_k = hits / float(len(top_idx))
        r_at_k = hits / float(rel_total) if rel_total > 0 else 0.0
        f1_at_k = (2 * p_at_k * r_at_k / (p_at_k + r_at_k)) if (p_at_k + r_at_k) > 0 else 0.0

        precisions.append(p_at_k)
        recalls.append(r_at_k)
        f1_scores.append(f1_at_k)

        # Intra-list similarity (pairwise cosine similarity among recommended items)
        if len(top_idx) > 1:
            sub_mat = feature_matrix[top_idx]
            pair_sim = sk_cosine_similarity(sub_mat, dense_output=True)
            iu = np.triu_indices(len(top_idx), k=1)
            intra_list_sims.append(float(np.mean(pair_sim[iu])))

    elapsed = time.perf_counter() - t_start
    avg_ils = float(np.mean(intra_list_sims)) if intra_list_sims else 0.0
    coverage = len(recommended_items) / float(n_items) if n_items > 0 else 0.0
    cross_type_rate = cross_type_hits / float(total_recs) if total_recs > 0 else 0.0
    sim_stats = summarize_similarity_scores(np.array(rec_scores_all, dtype=np.float32))

    return {
        "experiment": name,
        "k": k,
        "sample_size": actual_sample,
        "num_features": int(feature_matrix.shape[1]),
        "precision_at_k": round(float(np.mean(precisions)), 4) if precisions else 0.0,
        "recall_at_k": round(float(np.mean(recalls)), 4) if recalls else 0.0,
        "f1_at_k": round(float(np.mean(f1_scores)), 4) if f1_scores else 0.0,
        "intra_list_similarity": round(avg_ils, 4),
        "diversity": round(1.0 - avg_ils, 4),
        "catalog_coverage": round(coverage, 4),
        "avg_recommendation_similarity": sim_stats["mean"],
        "cross_type_rec_rate": round(cross_type_rate, 4),
        "evaluation_time_seconds": round(elapsed, 4),
        "similarity_stats": sim_stats,
        "metric_disclaimer": (
            "Precision@K, Recall@K, and F1@K use metadata-based proxy relevance "
            "(canonical genre Jaccard >= 0.50 or shared director), not user preference logs."
        ),
    }


def save_evaluation_report(
    results: List[Dict[str, Any]],
    filename: str = "evaluation_summary.json",
) -> None:
    """Save evaluation results to JSON and CSV inside `ml/evaluation_reports/`."""
    EVALUATION_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = EVALUATION_REPORTS_DIR / filename
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    csv_rows = [
        {k: v for k, v in row.items() if k not in {"similarity_stats", "metric_disclaimer", "weights"}}
        for row in results
    ]
    csv_path = EVALUATION_REPORTS_DIR / filename.replace(".json", ".csv")
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
    logger.info("Saved evaluation reports to %s and %s", json_path, csv_path)

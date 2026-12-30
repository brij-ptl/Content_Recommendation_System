"""Title lookup and title-based similarity ranking helpers."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from ml.similarity.cosine_similarity import compute_item_similarities, compute_top_k_indices


def build_title_indices(df: pd.DataFrame) -> Tuple[Dict[str, int], Dict[str, List[int]]]:
    """Build exact show_id -> row index and lowercase title -> row indices mappings."""
    id_to_index: Dict[str, int] = {}
    title_to_indices: Dict[str, List[int]] = {}
    for idx, row in enumerate(df.itertuples(index=False)):
        show_id = str(getattr(row, "show_id")).strip()
        title_key = str(getattr(row, "title")).strip().lower()
        id_to_index[show_id] = idx
        id_to_index[show_id.lower()] = idx
        title_to_indices.setdefault(title_key, []).append(idx)
    return id_to_index, title_to_indices


def resolve_title_index(
    query: str,
    df: pd.DataFrame,
    id_to_index: Dict[str, int],
    title_to_indices: Dict[str, List[int]],
) -> Optional[int]:
    """Resolve a show_id or title string to a single DataFrame row index."""
    if not query or not str(query).strip():
        return None
    cleaned = str(query).strip()
    if cleaned in id_to_index:
        return id_to_index[cleaned]
    lower = cleaned.lower()
    if lower in id_to_index:
        return id_to_index[lower]
    if lower in title_to_indices:
        return title_to_indices[lower][0]
    return None


def search_titles(
    query: str,
    df: pd.DataFrame,
    limit: int = 20,
    content_type: Optional[str] = None,
) -> List[int]:
    """Return row indices matching `query` by substring (prefix matches ranked first)."""
    subset = df
    if content_type and content_type.strip().lower() in {"movie", "tv show"}:
        subset = subset[subset["type"].str.lower() == content_type.strip().lower()]

    if not query or not str(query).strip():
        return subset.index.tolist()[:limit]

    q_lower = str(query).strip().lower()
    titles_lower = subset["title"].astype(str).str.lower()

    exact = subset.index[titles_lower == q_lower].tolist()
    prefix = subset.index[titles_lower.str.startswith(q_lower) & (titles_lower != q_lower)].tolist()
    contains = subset.index[
        titles_lower.str.contains(q_lower, regex=False, na=False)
        & ~titles_lower.str.startswith(q_lower)
    ].tolist()

    return (exact + prefix + contains)[:limit]


def rank_similar_titles(
    feature_matrix: csr_matrix,
    source_index: int,
    top_k: int,
    allowed_indices: Optional[np.ndarray] = None,
    min_similarity: float = 0.0001,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute cosine similarities for `source_index` and return ranked top-K indices/scores."""
    scores = compute_item_similarities(feature_matrix, source_index)
    return compute_top_k_indices(
        scores=scores,
        exclude_index=source_index,
        top_k=top_k,
        allowed_indices=allowed_indices,
        min_similarity=min_similarity,
    )

"""Genre/category filtering and genre-based recommendation helpers."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from ml.feature_engineering.category_features import extract_categories


def collect_available_genres(df: pd.DataFrame) -> List[Dict[str, object]]:
    """Return sorted unique `listed_in` categories with their catalog counts."""
    counts: Dict[str, int] = {}
    for raw in df["listed_in"].astype(str):
        for cat in extract_categories(raw):
            counts[cat] = counts.get(cat, 0) + 1
    return [
        {"name": name, "count": count}
        for name, count in sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    ]


def filter_indices_by_genre(df: pd.DataFrame, genre: str) -> np.ndarray:
    """Return row indices whose `listed_in` contains `genre` (case-insensitive)."""
    target = genre.strip().lower()
    if not target:
        return np.arange(len(df), dtype=np.int64)
    mask = df["listed_in"].astype(str).str.lower().str.contains(target, regex=False, na=False)
    return np.flatnonzero(mask.to_numpy()).astype(np.int64)


def recommend_by_genre(
    df: pd.DataFrame,
    genre: str,
    top_k: int = 10,
) -> List[int]:
    """Return representative recent titles matching a requested genre/category."""
    indices = filter_indices_by_genre(df, genre)
    if indices.size == 0:
        return []
    subset = df.iloc[indices].sort_values(by=["release_year", "title"], ascending=[False, True])
    return subset.index.tolist()[:top_k]

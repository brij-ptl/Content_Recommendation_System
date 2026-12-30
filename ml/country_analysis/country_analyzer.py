"""Country-wise analytics over the Netflix catalog (properly splitting multi-country entries)."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

import pandas as pd

from ml.data_processing.text_normalization import split_multivalue_field
from ml.feature_engineering.category_features import extract_categories


def extract_countries_list(country_field: str) -> List[str]:
    """Split a Netflix `country` string into clean individual country names (excluding Unknown)."""
    if not country_field:
        return []
    return [
        item
        for item in split_multivalue_field(str(country_field))
        if item.lower() not in {"unknown", "not given", "none", ""}
    ]


def collect_available_countries(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Return dynamically generated list of all countries with movie/TV counts."""
    total_counts: Counter[str] = Counter()
    movie_counts: Counter[str] = Counter()
    tv_counts: Counter[str] = Counter()

    for row in df.itertuples(index=False):
        countries = extract_countries_list(getattr(row, "country", ""))
        ctype = str(getattr(row, "type", "")).strip().lower()
        for c in countries:
            total_counts[c] += 1
            if ctype == "movie":
                movie_counts[c] += 1
            elif ctype == "tv show":
                tv_counts[c] += 1

    return [
        {
            "name": name,
            "total": count,
            "movies": movie_counts[name],
            "tv_shows": tv_counts[name],
        }
        for name, count in sorted(total_counts.items(), key=lambda x: (-x[1], x[0]))
    ]


def compute_country_stats(
    df: pd.DataFrame,
    country: Optional[str] = None,
    top_n: int = 15,
) -> Dict[str, Any]:
    """Compute country-level statistics including top genres and release-year distribution."""
    all_countries = collect_available_countries(df)

    if not country or not country.strip():
        return {
            "total_countries": len(all_countries),
            "top_countries": all_countries[:top_n],
            "selected_country": None,
        }

    target = country.strip().lower()
    matched_indices: List[int] = []
    genre_counter: Counter[str] = Counter()
    year_counter: Counter[int] = Counter()
    type_counter: Counter[str] = Counter()
    display_name = country.strip()

    for idx, row in enumerate(df.itertuples(index=False)):
        countries = extract_countries_list(getattr(row, "country", ""))
        matched = next((c for c in countries if c.lower() == target), None)
        if not matched:
            continue
        display_name = matched
        matched_indices.append(idx)
        type_counter[str(getattr(row, "type", "Unknown"))] += 1
        year = getattr(row, "release_year", None)
        if year is not None and pd.notna(year):
            year_counter[int(year)] += 1
        for cat in extract_categories(str(getattr(row, "listed_in", ""))):
            genre_counter[cat] += 1

    return {
        "selected_country": display_name,
        "total_titles": len(matched_indices),
        "movies": type_counter.get("Movie", 0),
        "tv_shows": type_counter.get("TV Show", 0),
        "top_genres": [
            {"name": g, "count": cnt} for g, cnt in genre_counter.most_common(10)
        ],
        "release_year_distribution": [
            {"year": y, "count": cnt} for y, cnt in sorted(year_counter.items())
        ],
    }

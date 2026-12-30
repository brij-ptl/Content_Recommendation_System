"""Unified content feature builder combining all engineered Netflix attributes."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from ml.feature_engineering.category_features import extract_categories, extract_category_tokens
from ml.feature_engineering.genre_features import extract_canonical_genres, extract_genre_tokens
from ml.feature_engineering.metadata_features import (
    extract_country_tokens,
    extract_director_tokens,
    extract_duration_tokens,
    extract_era_tokens,
    extract_rating_tokens,
    extract_type_tokens,
    release_year_to_era,
)


FEATURE_CHANNELS = (
    "genre",
    "category",
    "director",
    "country",
    "rating",
    "release_era",
    "duration",
    "content_type",
)


def build_feature_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Attach engineered feature text columns and structured metadata lists to `df`."""
    result = df.copy()

    genre_lists: List[List[str]] = []
    category_lists: List[List[str]] = []
    genre_text: List[str] = []
    category_text: List[str] = []
    director_text: List[str] = []
    country_text: List[str] = []
    rating_text: List[str] = []
    era_text: List[str] = []
    duration_text: List[str] = []
    type_text: List[str] = []
    era_labels: List[str] = []
    combined_text: List[str] = []

    for row in result.itertuples(index=False):
        listed_in = getattr(row, "listed_in", "")
        director = getattr(row, "director", "")
        country = getattr(row, "country", "")
        rating = getattr(row, "rating", "")
        release_year = getattr(row, "release_year", None)
        duration_value = getattr(row, "duration_value", None)
        duration_unit = getattr(row, "duration_unit", "unknown")
        content_type = getattr(row, "type", "")

        g_list = extract_canonical_genres(listed_in)
        c_list = extract_categories(listed_in)
        g_tokens = extract_genre_tokens(listed_in)
        c_tokens = extract_category_tokens(listed_in)
        d_tokens = extract_director_tokens(director)
        ctry_tokens = extract_country_tokens(country)
        r_tokens = extract_rating_tokens(rating)
        e_tokens = extract_era_tokens(release_year)
        dur_tokens = extract_duration_tokens(duration_value, duration_unit)
        t_tokens = extract_type_tokens(content_type)

        genre_lists.append(g_list)
        category_lists.append(c_list)
        genre_text.append(" ".join(g_tokens))
        category_text.append(" ".join(c_tokens))
        director_text.append(" ".join(d_tokens))
        country_text.append(" ".join(ctry_tokens))
        rating_text.append(" ".join(r_tokens))
        era_text.append(" ".join(e_tokens))
        duration_text.append(" ".join(dur_tokens))
        type_text.append(" ".join(t_tokens))
        era_labels.append(release_year_to_era(release_year))

        all_tokens = (
            g_tokens
            + c_tokens
            + d_tokens
            + ctry_tokens
            + r_tokens
            + e_tokens
            + dur_tokens
            + t_tokens
        )
        combined_text.append(" ".join(all_tokens))

    result["canonical_genres"] = genre_lists
    result["categories_list"] = category_lists
    result["feat_genre"] = genre_text
    result["feat_category"] = category_text
    result["feat_director"] = director_text
    result["feat_country"] = country_text
    result["feat_rating"] = rating_text
    result["feat_release_era"] = era_text
    result["feat_duration"] = duration_text
    result["feat_content_type"] = type_text
    result["release_era"] = era_labels
    result["combined_features"] = combined_text

    # Plain normalized text column for classic baseline TF-IDF comparison.
    result["baseline_text"] = (
        result["listed_in"].fillna("").astype(str)
        + " "
        + result["type"].fillna("").astype(str)
        + " "
        + result["rating"].fillna("").astype(str)
        + " "
        + result["country"].where(result["country"].str.lower() != "unknown", "").fillna("")
        + " "
        + result["director"].where(result["director"].str.lower() != "unknown", "").fillna("")
    ).str.strip()

    return result


def get_channel_texts(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Return a dictionary mapping each feature channel name to its document list."""
    return {
        channel: df[f"feat_{channel}"].fillna("").astype(str).tolist()
        for channel in FEATURE_CHANNELS
    }

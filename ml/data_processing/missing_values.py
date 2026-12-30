"""Missing value analysis and imputation utilities.

Handles both true NaN/null values and placeholder strings present in the dataset
(such as 'Not Given' in director and country columns).
"""

from __future__ import annotations

from typing import Dict

import pandas as pd

from ml.config.ml_config import PLACEHOLDER_MISSING_VALUES


def count_missing_values(df: pd.DataFrame) -> Dict[str, int]:
    """Count true nulls plus placeholder missing tokens (e.g. 'Not Given') per column.

    Note: The `title` column is only checked for truly empty strings because real
    movies/shows can be titled e.g. 'Unknown'.
    """
    counts: Dict[str, int] = {}
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        if df[col].dtype == "object":
            series = df[col].dropna().astype(str).str.strip().str.lower()
            if col == "title":
                placeholder_count = int((series == "").sum())
            else:
                placeholder_count = int(series.isin(PLACEHOLDER_MISSING_VALUES).sum())
        else:
            placeholder_count = 0
        counts[col] = null_count + placeholder_count
    return counts


def normalize_missing_placeholders(df: pd.DataFrame) -> pd.DataFrame:
    """Replace placeholder missing strings with standard NaN prior to imputation."""
    result = df.copy()
    for col in result.select_dtypes(include="object").columns:
        if col == "title":
            mask = result[col].notna() & (result[col].astype(str).str.strip() == "")
        else:
            mask = result[col].notna() & (
                result[col].astype(str).str.strip().str.lower().isin(PLACEHOLDER_MISSING_VALUES)
            )
        result.loc[mask, col] = pd.NA
    return result


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values cleanly while marking unknown metadata separately.

    We replace missing `director` and `country` with `"Unknown"` for display, while
    feature engineering explicitly skips `"Unknown"` so titles with missing metadata
    are never falsely matched together.
    """
    result = normalize_missing_placeholders(df)

    text_defaults = {
        "type": "Unknown",
        "title": "Untitled",
        "director": "Unknown",
        "country": "Unknown",
        "rating": "Unrated",
        "duration": "Unknown",
        "listed_in": "Uncategorized",
    }
    for col, default in text_defaults.items():
        if col in result.columns:
            result[col] = result[col].fillna(default).astype(str)

    if "date_added" in result.columns:
        result["date_added"] = result["date_added"].fillna("")

    if "release_year" in result.columns:
        result["release_year"] = pd.to_numeric(result["release_year"], errors="coerce")
        median_year = int(result["release_year"].dropna().median())
        result["release_year"] = result["release_year"].fillna(median_year).astype(int)

    return result

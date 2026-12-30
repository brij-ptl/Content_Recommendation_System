"""Dataset cleaning and deduplication utilities."""

from __future__ import annotations

import re
from typing import Tuple

import pandas as pd

from ml.data_processing.text_normalization import normalize_whitespace


_DURATION_NUM_RE = re.compile(r"(\d+)")


def clean_whitespace_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip and normalize whitespace across all object/string columns."""
    result = df.copy()
    for col in result.select_dtypes(include="object").columns:
        result[col] = result[col].apply(
            lambda x: normalize_whitespace(x) if pd.notna(x) else x
        )
    return result


def remove_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, int, int]:
    """Remove exact row duplicates and content duplicates differing only by show_id.

    Returns:
        (deduplicated_df, exact_dups_removed, content_dups_removed)
    """
    before = len(df)
    result = df.drop_duplicates().copy()
    exact_removed = before - len(result)

    content_subset = [
        col
        for col in ("type", "title", "director", "release_year", "listed_in")
        if col in result.columns
    ]
    before_content = len(result)
    if content_subset:
        result = result.drop_duplicates(subset=content_subset, keep="first").copy()
    content_removed = before_content - len(result)

    result.reset_index(drop=True, inplace=True)
    return result, exact_removed, content_removed


def parse_duration_value(duration_str: str) -> Tuple[float | None, str]:
    """Parse a Netflix duration string into numeric value and unit ('min' or 'season')."""
    if not duration_str or str(duration_str).strip().lower() == "unknown":
        return None, "unknown"
    text = str(duration_str).strip().lower()
    match = _DURATION_NUM_RE.search(text)
    if not match:
        return None, "unknown"
    value = float(match.group(1))
    if "season" in text:
        return value, "season"
    if "min" in text:
        return value, "min"
    return value, "unknown"


def standardize_data_types(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize release_year, parsed date_added, and duration helper columns."""
    result = df.copy()

    if "release_year" in result.columns:
        result["release_year"] = pd.to_numeric(result["release_year"], errors="coerce").astype("Int64")

    if "date_added" in result.columns:
        parsed_dates = pd.to_datetime(result["date_added"], errors="coerce")
        result["date_added_parsed"] = parsed_dates.dt.strftime("%Y-%m-%d").fillna("")

    if "duration" in result.columns:
        parsed = result["duration"].apply(parse_duration_value)
        result["duration_value"] = parsed.apply(lambda t: t[0])
        result["duration_unit"] = parsed.apply(lambda t: t[1])

    if "show_id" in result.columns:
        result["show_id"] = result["show_id"].astype(str).str.strip()

    if "type" in result.columns:
        result["type"] = result["type"].astype(str).str.strip()

    return result

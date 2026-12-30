"""End-to-end preprocessing pipeline for the Netflix dataset.

Preserves the original dataset untouched, saves the cleaned dataset artifact, and
writes a detailed JSON preprocessing report to `ml/evaluation_reports/`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

from ml.config.ml_config import (
    ARTIFACTS_DIR,
    CLEANED_DATASET_PATH,
    EVALUATION_REPORTS_DIR,
    PREPROCESSING_REPORT_PATH,
    RAW_DATASET_PATH,
)
from ml.data_processing.cleaning import (
    clean_whitespace_columns,
    remove_duplicates,
    standardize_data_types,
)
from ml.data_processing.missing_values import count_missing_values, handle_missing_values
from ml.feature_engineering.category_features import extract_categories
from ml.feature_engineering.content_features import build_feature_dataframe


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_raw_dataset(path: Path = RAW_DATASET_PATH) -> pd.DataFrame:
    """Load the raw Netflix CSV dataset from disk."""
    if not path.is_file():
        raise FileNotFoundError(f"Raw dataset not found at: {path}")
    df = pd.read_csv(path)
    logger.info("Loaded raw dataset from %s with shape %s", path, df.shape)
    return df


def run_preprocessing(
    raw_path: Path = RAW_DATASET_PATH,
    save_outputs: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run cleaning, missing value handling, deduplication, and feature engineering."""
    raw_df = load_raw_dataset(raw_path)
    original_count = int(len(raw_df))
    missing_before = count_missing_values(raw_df)

    df = clean_whitespace_columns(raw_df)
    df, exact_dups_removed, content_dups_removed = remove_duplicates(df)
    df = handle_missing_values(df)
    df = standardize_data_types(df)

    missing_after = count_missing_values(df)
    featured_df = build_feature_dataframe(df)

    all_categories = sorted(
        {
            cat
            for raw_val in featured_df["listed_in"]
            for cat in extract_categories(raw_val)
        }
    )

    columns_used_for_rec = [
        "type",
        "listed_in",
        "director",
        "country",
        "rating",
        "release_year",
        "duration",
    ]
    columns_unavailable_in_dataset = ["cast", "description"]

    report: Dict[str, Any] = {
        "raw_dataset_path": str(raw_path.name),
        "original_record_count": original_count,
        "cleaned_record_count": int(len(featured_df)),
        "exact_duplicates_removed": int(exact_dups_removed),
        "content_duplicates_removed": int(content_dups_removed),
        "total_duplicates_removed": int(exact_dups_removed + content_dups_removed),
        "missing_values_before": missing_before,
        "missing_values_after": missing_after,
        "note_on_missing_values": (
            "Counts include both true nulls and placeholder strings such as 'Not Given'. "
            "Unknown directors/countries are preserved as 'Unknown' for display and excluded "
            "from similarity tokens so missing values never induce false similarity."
        ),
        "content_type_distribution": featured_df["type"].value_counts().to_dict(),
        "unique_categories_count": len(all_categories),
        "release_year_range": {
            "min": int(featured_df["release_year"].min()),
            "max": int(featured_df["release_year"].max()),
        },
        "columns_used_for_recommendation": columns_used_for_rec,
        "columns_not_present_in_dataset": columns_unavailable_in_dataset,
    }

    if save_outputs:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        EVALUATION_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        # Save cleaned CSV with JSON-safe string columns (excluding list columns).
        save_cols = [
            col
            for col in featured_df.columns
            if col not in {"canonical_genres", "categories_list"}
        ]
        featured_df[save_cols].to_csv(CLEANED_DATASET_PATH, index=False)
        PREPROCESSING_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("Saved cleaned dataset to %s", CLEANED_DATASET_PATH)
        logger.info("Saved preprocessing report to %s", PREPROCESSING_REPORT_PATH)

    return featured_df, report


if __name__ == "__main__":
    _, summary = run_preprocessing(save_outputs=True)
    print(json.dumps(summary, indent=2))

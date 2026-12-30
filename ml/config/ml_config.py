"""Centralized, editable configuration for the Netflix Content Recommendation System (CRS 2.0).

All paths are resolved relative to the project root so the codebase stays portable
across machines and working directories.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple


MODEL_VERSION: str = "2.0.0"

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
ML_DIR: Path = PROJECT_ROOT / "ml"
DATASET_DIR: Path = ML_DIR / "dataset"
ARTIFACTS_DIR: Path = ML_DIR / "artifacts"
EVALUATION_REPORTS_DIR: Path = ML_DIR / "evaluation_reports"
EXTERNAL_METADATA_CACHE_DIR: Path = ML_DIR / "external_metadata" / "cache"
AWARDS_CACHE_DIR: Path = ML_DIR / "awards_analysis" / "cache"


def resolve_raw_dataset_path() -> Path:
    """Locate the existing Netflix dataset without moving or overwriting it.

    Checks `ml/dataset/Dataset.csv` first, then falls back to `<project_root>/Dataset.csv`.
    """
    candidates = [
        DATASET_DIR / "Dataset.csv",
        PROJECT_ROOT / "Dataset.csv",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Netflix dataset 'Dataset.csv' not found in ml/dataset/ or project root."
    )


RAW_DATASET_PATH: Path = resolve_raw_dataset_path()
CLEANED_DATASET_PATH: Path = ARTIFACTS_DIR / "cleaned_dataset.csv"
PREPROCESSING_REPORT_PATH: Path = EVALUATION_REPORTS_DIR / "preprocessing_report.json"

ARTIFACTS_BUNDLE_FILENAME: str = "recommender_artifacts.joblib"
FEATURE_MATRIX_FILENAME: str = "feature_matrix.npz"
TITLE_INDEX_FILENAME: str = "title_index.joblib"

ARTIFACTS_BUNDLE_PATH: Path = ARTIFACTS_DIR / ARTIFACTS_BUNDLE_FILENAME
FEATURE_MATRIX_PATH: Path = ARTIFACTS_DIR / FEATURE_MATRIX_FILENAME
TITLE_INDEX_PATH: Path = ARTIFACTS_DIR / TITLE_INDEX_FILENAME


PLACEHOLDER_MISSING_VALUES = frozenset(
    {
        "",
        "not given",
        "unknown",
        "none",
        "null",
        "n/a",
        "na",
        "nan",
        "-",
    }
)


@dataclass(frozen=True)
class VectorizerConfig:
    """Centralized, configurable parameters for text and structured-channel vectorizers."""

    # Free-text baseline settings (used by Experiment A / baseline plain-text TF-IDF)
    tfidf_max_features: int = 5000
    tfidf_ngram_range: Tuple[int, int] = (1, 2)
    tfidf_min_df: int = 1
    tfidf_max_df: float = 0.90
    tfidf_sublinear_tf: bool = True
    tfidf_stop_words: str | None = "english"

    count_max_features: int = 5000
    count_ngram_range: Tuple[int, int] = (1, 2)
    count_min_df: int = 1
    count_max_df: float = 0.90
    count_stop_words: str | None = "english"

    # Structured per-channel settings (no hidden overrides inside encoder!)
    channel_ngram_range: Tuple[int, int] = (1, 1)
    channel_min_df: int = 1
    channel_max_df_high_card: float = 0.95
    channel_max_df_low_card: float = 1.0
    channel_stop_words: str | None = None
    low_cardinality_channels: Tuple[str, ...] = (
        "content_type",
        "rating",
        "release_era",
        "duration",
    )


@dataclass(frozen=True)
class FeatureWeightConfig:
    """Editable feature importance weights for the weighted content representation.

    Note: The original Netflix Dataset.csv contains:
        show_id, type, title, director, country, date_added,
        release_year, rating, duration, listed_in
    It does NOT contain 'cast' or 'description'. External metadata enrichment is kept
    strictly separate and does not silently alter core similarity weights.
    """

    genre: float = 3.0         # Canonical/cross-type genre themes extracted from listed_in
    category: float = 2.5      # Exact Netflix listed_in categories
    director: float = 2.0      # Director identity tokens (excluding missing/'Not Given')
    country: float = 1.0       # Production country tokens (excluding missing/'Not Given')
    rating: float = 1.2        # Content maturity rating + audience group
    release_era: float = 0.8   # Release decade / era bucket
    duration: float = 0.6      # Duration bucket (movie minutes / TV seasons)
    content_type: float = 0.5  # Movie vs TV Show (low weight to allow cross-type recs)

    def as_dict(self) -> Dict[str, float]:
        return {
            "genre": self.genre,
            "category": self.category,
            "director": self.director,
            "country": self.country,
            "rating": self.rating,
            "release_era": self.release_era,
            "duration": self.duration,
            "content_type": self.content_type,
        }


@dataclass(frozen=True)
class SimilarityConfig:
    """Thresholds and ranking parameters for cosine similarity."""

    min_similarity: float = 0.0001  # Strictly exclude zero-similarity unrelated items
    stable_tie_break: bool = True


@dataclass(frozen=True)
class TitleMatchingConfig:
    """Confidence thresholds for exact, alias, and fuzzy title resolution."""

    auto_correct_threshold: float = 0.88   # Auto-resolve if top match >= 0.88 and clearly leads
    ambiguous_margin: float = 0.05         # If #1 - #2 < 0.05 and #2 >= 0.72, ask user to disambiguate
    suggestion_threshold: float = 0.55     # Minimum similarity to show in suggestions
    max_candidates: int = 8


@dataclass(frozen=True)
class ExternalMetadataConfig:
    """Environment-driven settings for optional external metadata providers."""

    tmdb_api_key: str = field(default_factory=lambda: os.getenv("TMDB_API_KEY", "").strip())
    omdb_api_key: str = field(default_factory=lambda: os.getenv("OMDB_API_KEY", "").strip())
    cache_ttl_days: int = field(
        default_factory=lambda: int(os.getenv("METADATA_CACHE_TTL_DAYS", "30"))
    )
    request_timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("METADATA_REQUEST_TIMEOUT", "6"))
    )
    enable_live_fetch: bool = True
    user_agent: str = "NetflixCRS/2.0 (Educational Content Recommendation System)"


@dataclass(frozen=True)
class RecommendationConfig:
    """Default parameters for recommendation generation and evaluation."""

    default_top_k: int = 10
    min_top_k: int = 1
    max_top_k: int = 50
    eval_k_values: Tuple[int, ...] = (5, 10)
    eval_sample_size: int = 300
    random_seed: int = 42


DEFAULT_VECTORIZER_CONFIG = VectorizerConfig()
DEFAULT_FEATURE_WEIGHTS = FeatureWeightConfig()
DEFAULT_SIMILARITY_CONFIG = SimilarityConfig()
DEFAULT_TITLE_MATCHING_CONFIG = TitleMatchingConfig()
DEFAULT_EXTERNAL_METADATA_CONFIG = ExternalMetadataConfig()
DEFAULT_RECOMMENDATION_CONFIG = RecommendationConfig()

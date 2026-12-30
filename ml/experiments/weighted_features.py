"""Experiment 3 (Combined Unweighted) & Experiment 4 (Weighted Feature Tuning)."""

from __future__ import annotations

import time
from typing import Any, Dict

import pandas as pd

from ml.config.ml_config import DEFAULT_FEATURE_WEIGHTS
from ml.evaluation import evaluate_representation
from ml.vectorization.feature_encoder import WeightedFeatureEncoder


def run_combined_unweighted_experiment(
    df: pd.DataFrame,
    k: int = 10,
    sample_size: int = 300,
) -> Dict[str, Any]:
    """Experiment 3: All engineered channels combined with equal weights (1.0)."""
    equal_weights = {
        "genre": 1.0,
        "category": 1.0,
        "director": 1.0,
        "country": 1.0,
        "rating": 1.0,
        "release_era": 1.0,
        "duration": 1.0,
        "content_type": 1.0,
    }
    t0 = time.perf_counter()
    encoder = WeightedFeatureEncoder(weights=equal_weights, vectorizer_type="tfidf")
    matrix = encoder.fit_transform(df)
    fit_time = round(time.perf_counter() - t0, 4)

    result = evaluate_representation(
        name="Exp 3: Combined Unweighted Features",
        df=df,
        feature_matrix=matrix,
        k=k,
        sample_size=sample_size,
    )
    result["fit_time_seconds"] = fit_time
    result["configuration"] = "All 8 engineered channels weighted equally (1.0), TF-IDF"
    result["weights"] = equal_weights
    return result


def run_weighted_features_experiment(
    df: pd.DataFrame,
    k: int = 10,
    sample_size: int = 300,
) -> Dict[str, Any]:
    """Experiment 4: Production weighted multi-channel TF-IDF configuration."""
    weights = DEFAULT_FEATURE_WEIGHTS.as_dict()
    t0 = time.perf_counter()
    encoder = WeightedFeatureEncoder(weights=weights, vectorizer_type="tfidf")
    matrix = encoder.fit_transform(df)
    fit_time = round(time.perf_counter() - t0, 4)

    result = evaluate_representation(
        name="Exp 4: Weighted Features (TF-IDF)",
        df=df,
        feature_matrix=matrix,
        k=k,
        sample_size=sample_size,
    )
    result["fit_time_seconds"] = fit_time
    result["configuration"] = f"Tuned multi-channel weights from ml_config.py: {weights}"
    result["weights"] = weights
    return result

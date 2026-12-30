"""Experiment 1 (Baseline TF-IDF) & Experiment 2 (Genre/Category-Only)."""

from __future__ import annotations

import time
from typing import Any, Dict

import pandas as pd

from ml.evaluation import evaluate_representation
from ml.vectorization.feature_encoder import WeightedFeatureEncoder
from ml.vectorization.tfidf_vectorizer import TfidfTextVectorizer


def run_baseline_tfidf_experiment(
    df: pd.DataFrame,
    k: int = 10,
    sample_size: int = 300,
) -> Dict[str, Any]:
    """Experiment 1: Classic TF-IDF on concatenated plain metadata text."""
    t0 = time.perf_counter()
    vec = TfidfTextVectorizer(ngram_range=(1, 2), max_features=5000, min_df=1, max_df=0.95, stop_words="english")
    matrix = vec.fit_transform(df["baseline_text"].fillna("").astype(str).tolist())
    fit_time = round(time.perf_counter() - t0, 4)

    result = evaluate_representation(
        name="Exp 1: Baseline TF-IDF (Plain Text)",
        df=df,
        feature_matrix=matrix,
        k=k,
        sample_size=sample_size,
    )
    result["fit_time_seconds"] = fit_time
    result["configuration"] = "Plain text concatenation of listed_in, type, rating, country, director (TF-IDF 1-2 grams)"
    return result


def run_genre_only_experiment(
    df: pd.DataFrame,
    k: int = 10,
    sample_size: int = 300,
) -> Dict[str, Any]:
    """Experiment 2: Genre and category features only (TF-IDF)."""
    t0 = time.perf_counter()
    encoder = WeightedFeatureEncoder(
        weights={
            "genre": 1.0,
            "category": 1.0,
            "director": 0.0,
            "country": 0.0,
            "rating": 0.0,
            "release_era": 0.0,
            "duration": 0.0,
            "content_type": 0.0,
        },
        vectorizer_type="tfidf",
    )
    matrix = encoder.fit_transform(df)
    fit_time = round(time.perf_counter() - t0, 4)

    result = evaluate_representation(
        name="Exp 2: Genre & Category Only",
        df=df,
        feature_matrix=matrix,
        k=k,
        sample_size=sample_size,
    )
    result["fit_time_seconds"] = fit_time
    result["configuration"] = "Canonical genres (1.0) + exact listed_in categories (1.0), TF-IDF"
    return result

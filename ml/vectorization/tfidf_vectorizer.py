"""Configurable TF-IDF vectorizer wrapper."""

from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from ml.config.ml_config import DEFAULT_VECTORIZER_CONFIG, VectorizerConfig


class TfidfTextVectorizer:
    """Reusable wrapper around scikit-learn's TfidfVectorizer."""

    def __init__(
        self,
        config: VectorizerConfig = DEFAULT_VECTORIZER_CONFIG,
        token_pattern: str = r"(?u)\b\w+\b",
        stop_words: str | None = None,
        ngram_range: Tuple[int, int] | None = None,
        max_features: int | None = None,
        min_df: int | None = None,
        max_df: float | None = None,
    ) -> None:
        self.config = config
        self.vectorizer = TfidfVectorizer(
            max_features=max_features if max_features is not None else config.tfidf_max_features,
            ngram_range=ngram_range if ngram_range is not None else config.tfidf_ngram_range,
            min_df=min_df if min_df is not None else config.tfidf_min_df,
            max_df=max_df if max_df is not None else config.tfidf_max_df,
            sublinear_tf=config.tfidf_sublinear_tf,
            stop_words=stop_words,
            token_pattern=token_pattern,
            dtype=np.float32,
        )

    def fit_transform(self, documents: Iterable[str]) -> csr_matrix:
        """Fit the vectorizer on `documents` and return a sparse CSR matrix."""
        return self.vectorizer.fit_transform(documents).tocsr()

    def transform(self, documents: Iterable[str]) -> csr_matrix:
        """Transform new documents using the fitted vocabulary."""
        return self.vectorizer.transform(documents).tocsr()

    def get_feature_names(self) -> list[str]:
        """Return learned vocabulary feature names."""
        return self.vectorizer.get_feature_names_out().tolist()

"""Multi-channel weighted feature encoder producing normalized sparse matrices.

Each content channel (genre, category, director, country, rating, release_era,
duration, content_type) is vectorized independently using centralized parameters from
`ml/config/ml_config.py`, L2-normalized so channel scale never skews importance,
scaled by its configurable weight, horizontally stacked, and L2-normalized again for
efficient cosine similarity.

Also records each channel's column slice `(start, end)` so the explainer and title
comparator can compute exact, independent per-channel cosine similarities.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Tuple

import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import normalize

from ml.config.ml_config import (
    DEFAULT_FEATURE_WEIGHTS,
    DEFAULT_VECTORIZER_CONFIG,
    FeatureWeightConfig,
    VectorizerConfig,
)
from ml.feature_engineering.content_features import FEATURE_CHANNELS, get_channel_texts
from ml.vectorization.count_vectorizer import CountTextVectorizer
from ml.vectorization.tfidf_vectorizer import TfidfTextVectorizer


VectorizerType = Literal["tfidf", "count"]


class WeightedFeatureEncoder:
    """Encodes multiple engineered Netflix feature channels into one sparse matrix."""

    def __init__(
        self,
        weights: FeatureWeightConfig | Dict[str, float] = DEFAULT_FEATURE_WEIGHTS,
        vectorizer_type: VectorizerType = "tfidf",
        vectorizer_config: VectorizerConfig = DEFAULT_VECTORIZER_CONFIG,
    ) -> None:
        self.weights: Dict[str, float] = (
            weights.as_dict() if isinstance(weights, FeatureWeightConfig) else dict(weights)
        )
        self.vectorizer_type = vectorizer_type
        self.vectorizer_config = vectorizer_config
        self.vectorizers: Dict[str, TfidfTextVectorizer | CountTextVectorizer] = {}
        self.channel_dims: Dict[str, int] = {}
        self.channel_slices: Dict[str, Tuple[int, int]] = {}

    def _create_vectorizer(self, channel: str) -> TfidfTextVectorizer | CountTextVectorizer:
        cfg = self.vectorizer_config
        max_df = (
            cfg.channel_max_df_low_card
            if channel in cfg.low_cardinality_channels
            else cfg.channel_max_df_high_card
        )
        common_kwargs = {
            "config": cfg,
            "ngram_range": cfg.channel_ngram_range,
            "min_df": cfg.channel_min_df,
            "max_df": max_df,
            "stop_words": cfg.channel_stop_words,
        }
        if self.vectorizer_type == "count":
            return CountTextVectorizer(**common_kwargs)
        return TfidfTextVectorizer(**common_kwargs)

    def fit_transform(self, df: pd.DataFrame) -> csr_matrix:
        """Fit per-channel vectorizers and return the weighted L2-normalized CSR matrix."""
        channel_texts = get_channel_texts(df)
        blocks: List[csr_matrix] = []
        self.vectorizers = {}
        self.channel_dims = {}
        self.channel_slices = {}

        col_cursor = 0
        for channel in FEATURE_CHANNELS:
            weight = float(self.weights.get(channel, 0.0))
            if weight <= 0.0:
                continue
            docs = channel_texts[channel]
            if not any(d.strip() for d in docs):
                continue
            vec = self._create_vectorizer(channel)
            mat = vec.fit_transform(docs)
            mat = normalize(mat, norm="l2", axis=1, copy=False)
            if weight != 1.0:
                mat = mat.multiply(weight)
            mat = mat.tocsr()
            width = int(mat.shape[1])
            blocks.append(mat)
            self.vectorizers[channel] = vec
            self.channel_dims[channel] = width
            self.channel_slices[channel] = (col_cursor, col_cursor + width)
            col_cursor += width

        if not blocks:
            raise ValueError("No active feature channels with positive weight were encoded.")

        combined = hstack(blocks, format="csr").astype("float32")
        return normalize(combined, norm="l2", axis=1, copy=False).tocsr()

    def get_feature_summary(self) -> Dict[str, object]:
        """Return dimensionality, slice map, and weight summary for reporting."""
        return {
            "vectorizer_type": self.vectorizer_type,
            "weights": {k: v for k, v in self.weights.items() if v > 0},
            "channel_dimensions": self.channel_dims,
            "channel_slices": {k: list(v) for k, v in self.channel_slices.items()},
            "total_features": int(sum(self.channel_dims.values())),
        }

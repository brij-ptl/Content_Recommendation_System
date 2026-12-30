"""Exact Netflix `listed_in` category feature extraction."""

from __future__ import annotations

from typing import List

from ml.data_processing.text_normalization import split_multivalue_field, to_token


def extract_categories(listed_in: str) -> List[str]:
    """Return cleaned individual Netflix category labels from `listed_in`."""
    if not listed_in or listed_in.strip().lower() == "uncategorized":
        return []
    return split_multivalue_field(listed_in)


def extract_category_tokens(listed_in: str) -> List[str]:
    """Return prefixed exact-category tokens for vectorization."""
    tokens: List[str] = []
    for category in extract_categories(listed_in):
        token = to_token(category, prefix="cat")
        if token:
            tokens.append(token)
    return tokens

"""Title normalization and optional year-extraction helpers."""

from __future__ import annotations

import re
import unicodedata
from typing import Optional, Tuple


_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^a-z0-9\s]")
_YEAR_SUFFIX_RE = re.compile(r"\s*\(((?:19|20)\d{2})\)\s*$")
_LEADING_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+")


def extract_query_year(raw_query: str) -> Tuple[str, Optional[int]]:
    """Extract an optional trailing '(YYYY)' release year from a title query."""
    if not raw_query:
        return "", None
    text = str(raw_query).strip()
    match = _YEAR_SUFFIX_RE.search(text)
    if not match:
        return text, None
    year = int(match.group(1))
    stripped = _YEAR_SUFFIX_RE.sub("", text).strip()
    return stripped, year


def normalize_title(title: str) -> str:
    """Lowercase, ASCII-fold, strip punctuation, and collapse whitespace."""
    if not title:
        return ""
    value = unicodedata.normalize("NFKD", str(title)).encode("ascii", "ignore").decode("ascii")
    value = value.lower()
    value = value.replace("&", " and ")
    value = _PUNCT_RE.sub(" ", value)
    value = _WHITESPACE_RE.sub(" ", value).strip()
    return value


def strip_leading_article(normalized_title: str) -> str:
    """Strip leading English articles ('the', 'a', 'an') for article-insensitive matching."""
    return _LEADING_ARTICLE_RE.sub("", normalized_title).strip()

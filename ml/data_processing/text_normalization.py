"""Text normalization helpers for Netflix metadata fields."""

from __future__ import annotations

import re
import unicodedata


_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")


def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace and strip leading/trailing spaces."""
    if text is None:
        return ""
    return _WHITESPACE_RE.sub(" ", str(text)).strip()


def normalize_text(text: str, lowercase: bool = True, remove_punct: bool = True) -> str:
    """Normalize a free-text or metadata string into clean ASCII-friendly text."""
    if text is None:
        return ""
    value = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    value = normalize_whitespace(value)
    if lowercase:
        value = value.lower()
    if remove_punct:
        value = _NON_ALNUM_RE.sub(" ", value)
        value = normalize_whitespace(value)
    return value


def to_token(value: str, prefix: str = "") -> str:
    """Convert a multi-word metadata label (e.g. a director or genre) into a single token.

    Example:
        to_token("Martin Scorsese", prefix="dir") -> "dir_martin_scorsese"
    """
    cleaned = normalize_text(value, lowercase=True, remove_punct=True)
    if not cleaned:
        return ""
    slug = cleaned.replace(" ", "_")
    return f"{prefix}_{slug}" if prefix else slug


def split_multivalue_field(value: str, sep: str = ",") -> list[str]:
    """Split a comma-separated metadata string into cleaned, unique-preserving items."""
    if not value:
        return []
    seen: set[str] = set()
    items: list[str] = []
    for part in str(value).split(sep):
        cleaned = normalize_whitespace(part)
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            items.append(cleaned)
    return items

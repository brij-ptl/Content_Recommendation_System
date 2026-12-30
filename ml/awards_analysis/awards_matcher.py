"""Production-specific award matching utilities."""

from __future__ import annotations

from typing import Any, Dict, List

from ml.title_matching.normalization import normalize_title


def match_awards_to_production(
    records: List[Dict[str, Any]],
    production_title: str,
) -> List[Dict[str, Any]]:
    """Retain only awards explicitly tied to `production_title` (never unrelated career awards)."""
    target = normalize_title(production_title)
    if not target:
        return []
    return [
        rec
        for rec in records
        if normalize_title(str(rec.get("production") or "")) == target
    ]

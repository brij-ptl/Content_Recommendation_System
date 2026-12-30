"""Strict verification rules for award records."""

from __future__ import annotations

from typing import Any, Dict, List

from ml.awards_analysis.awards_normalizer import VALID_OUTCOMES


def is_valid_award_record(record: Dict[str, Any], expected_production: str | None = None) -> bool:
    """Verify an award record has required fields, valid outcome, and matches production."""
    if not record or not record.get("award") or not record.get("source"):
        return False
    if record.get("outcome") not in VALID_OUTCOMES:
        return False
    if record.get("verification_status") not in {"verified", "unverified"}:
        return False
    if expected_production:
        prod = str(record.get("production") or "").strip().lower()
        if prod and prod != expected_production.strip().lower():
            return False
    return True


def filter_verified_awards(
    records: List[Dict[str, Any]],
    expected_production: str | None = None,
) -> List[Dict[str, Any]]:
    """Return deduplicated, valid, production-specific award records."""
    seen: set[tuple] = set()
    cleaned: List[Dict[str, Any]] = []
    for rec in records:
        if not is_valid_award_record(rec, expected_production=expected_production):
            continue
        key = (
            rec["award"].lower(),
            rec.get("year"),
            str(rec.get("category") or "").lower(),
            str(rec.get("recipient") or "").lower(),
            rec["outcome"],
        )
        if key not in seen:
            seen.add(key)
            cleaned.append(rec)
    return cleaned

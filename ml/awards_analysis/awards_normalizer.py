"""Normalization of award and nomination records."""

from __future__ import annotations

from typing import Any, Dict, Optional


VALID_OUTCOMES = frozenset({"Won", "Nominated", "Shortlisted", "Honorary"})


def normalize_outcome(raw_outcome: str) -> str:
    """Strictly distinguish Won vs Nominated vs Shortlisted vs Honorary."""
    text = str(raw_outcome or "").strip().lower()
    if text in {"won", "winner", "award received", "received"}:
        return "Won"
    if text in {"nominated", "nomination", "nominated for", "nominee"}:
        return "Nominated"
    if text in {"shortlisted", "shortlist"}:
        return "Shortlisted"
    if text in {"honorary", "honorary recognition", "special recognition"}:
        return "Honorary"
    return "Nominated"


def build_award_record(
    award: str,
    year: Optional[int],
    category: Optional[str],
    recipient: Optional[str],
    production: str,
    outcome: str,
    source: str,
    source_url: Optional[str] = None,
    verification_status: str = "verified",
) -> Dict[str, Any]:
    """Construct a standardized, auditable award record."""
    norm_outcome = normalize_outcome(outcome)
    return {
        "award": str(award).strip(),
        "year": int(year) if year is not None else None,
        "category": str(category).strip() if category else None,
        "recipient": str(recipient).strip() if recipient else production,
        "production": str(production).strip(),
        "outcome": norm_outcome,
        "source": str(source).strip(),
        "source_url": source_url,
        "verification_status": verification_status,
    }

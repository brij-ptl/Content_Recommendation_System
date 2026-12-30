"""Validation of external metadata matches using title + release year + content type together."""

from __future__ import annotations

from typing import Optional, Tuple

from ml.title_matching.fuzzy_matching import combined_string_similarity
from ml.title_matching.normalization import normalize_title


def validate_external_match(
    netflix_title: str,
    netflix_year: int,
    netflix_type: str,
    candidate_title: str,
    candidate_year: Optional[int],
    candidate_type: Optional[str] = None,
) -> Tuple[float, str]:
    """Compute `(match_confidence, verification_status)` for a candidate external match.

    Never assumes title equality alone verifies a match (guards against remakes/reboots).
    """
    title_sim = combined_string_similarity(
        normalize_title(netflix_title),
        normalize_title(candidate_title),
    )

    year_score = 0.0
    if candidate_year is not None and netflix_year > 0:
        diff = abs(int(candidate_year) - int(netflix_year))
        if diff == 0:
            year_score = 1.0
        elif diff == 1:
            year_score = 0.8
        elif diff == 2:
            year_score = 0.4
        else:
            year_score = 0.0

    type_score = 0.7
    if candidate_type and netflix_type:
        ct = candidate_type.strip().lower()
        nt = netflix_type.strip().lower()
        if (nt == "movie" and ct in {"movie", "film"}) or (
            nt == "tv show" and ct in {"tv show", "tv", "series", "television series"}
        ):
            type_score = 1.0
        else:
            type_score = 0.2

    confidence = round(0.55 * title_sim + 0.35 * year_score + 0.10 * type_score, 4)

    if confidence >= 0.85 and title_sim >= 0.80 and (candidate_year is None or abs(candidate_year - netflix_year) <= 1):
        status = "verified"
    elif confidence >= 0.65:
        status = "unverified"
    else:
        status = "rejected"

    return confidence, status

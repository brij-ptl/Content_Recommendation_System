"""Confidence scoring and resolution classification (exact / auto_corrected / ambiguous / not_found)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ml.config.ml_config import DEFAULT_TITLE_MATCHING_CONFIG, TitleMatchingConfig


def apply_metadata_boost(
    base_score: float,
    candidate_year: Optional[int],
    query_year: Optional[int],
    candidate_type: str = "",
    query_type: Optional[str] = None,
) -> float:
    """Adjust candidate confidence using release-year and content-type validation."""
    score = base_score
    if query_year is not None and candidate_year is not None:
        if candidate_year == query_year:
            score = min(1.0, score + 0.08)
        elif abs(candidate_year - query_year) <= 1:
            score = min(1.0, score + 0.03)
        else:
            score = max(0.0, score - 0.12)

    if query_type and candidate_type:
        if candidate_type.strip().lower() == query_type.strip().lower():
            score = min(1.0, score + 0.03)
        else:
            score = max(0.0, score - 0.04)

    return round(score, 4)


def classify_resolution(
    candidates: List[Dict[str, Any]],
    config: TitleMatchingConfig = DEFAULT_TITLE_MATCHING_CONFIG,
) -> str:
    """Classify candidate list into 'exact', 'auto_corrected', 'ambiguous', or 'not_found'."""
    if not candidates:
        return "not_found"

    top = candidates[0]
    top_score = float(top["confidence"])
    match_type = top.get("match_type", "")

    if top_score < config.suggestion_threshold:
        return "not_found"

    # Check for genuine ambiguity among top candidates (e.g. remakes / duplicate titles)
    if len(candidates) > 1:
        second = candidates[1]
        second_score = float(second["confidence"])
        if match_type == "exact" and second.get("match_type") == "exact":
            # Only treat exact-exact as ambiguous when scores remain tied (e.g. no year given)
            if (top_score - second_score) < config.ambiguous_margin:
                return "ambiguous"
        elif (
            second_score >= 0.72
            and (top_score - second_score) < config.ambiguous_margin
            and match_type != "exact"
        ):
            return "ambiguous"

    if match_type == "exact" or match_type == "alias":
        return "exact"

    if top_score >= config.auto_correct_threshold:
        return "auto_corrected"

    # Strong unique fuzzy match that clearly leads all other candidates (e.g. 'Dark knite' -> 'The Dark Knight')
    if top_score >= 0.75:
        second_score = float(candidates[1]["confidence"]) if len(candidates) > 1 else 0.0
        if (top_score - second_score) >= 0.18:
            return "auto_corrected"

    # Moderate match -> ask user to confirm / disambiguate instead of blindly auto-selecting
    return "ambiguous"

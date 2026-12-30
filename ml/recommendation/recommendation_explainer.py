"""Grounded, feature-based recommendation explainer with per-channel similarity breakdown.

Every explanation and numerical score is derived strictly from actual overlapping
attributes and independently computed per-channel cosine similarities — never fabricated.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ml.data_processing.text_normalization import split_multivalue_field
from ml.feature_engineering.category_features import extract_categories
from ml.feature_engineering.genre_features import (
    canonical_genre_display,
    extract_canonical_genres,
)


def _valid_items(value: str) -> List[str]:
    """Return split metadata values excluding 'Unknown' placeholders."""
    return [
        item
        for item in split_multivalue_field(value)
        if item.lower() not in {"unknown", "not given", "unrated", "uncategorized"}
    ]


def _format_era(era_str: str) -> str:
    """Format a release era slug cleanly (e.g. '2020s', 'Classic (pre-1980)')."""
    raw = str(era_str or "").strip()
    if not raw:
        return ""
    lower = raw.lower()
    if "classic" in lower:
        return "Classic (pre-1980)"
    cleaned = raw.replace("_", " ").strip()
    if cleaned.lower().endswith("s") and any(ch.isdigit() for ch in cleaned):
        parts = cleaned.split()
        parts[-1] = parts[-1][:-1] + "s"
        return " ".join(p.title() if not any(c.isdigit() for c in p) else p for p in parts)
    return cleaned.title()


def explain_recommendation(
    source_row: Dict[str, Any],
    candidate_row: Dict[str, Any],
    similarity_score: float,
    channel_similarities: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Generate a factual explanation, matching feature tags, and channel breakdown."""
    reasons: List[str] = []
    matching_features: List[str] = []
    shared_features: Dict[str, List[str]] = {}

    # 1. Exact listed_in category overlap
    src_cats = {c.lower(): c for c in extract_categories(str(source_row.get("listed_in", "")))}
    cand_cats = {c.lower(): c for c in extract_categories(str(candidate_row.get("listed_in", "")))}
    common_cats = [src_cats[k] for k in sorted(set(src_cats) & set(cand_cats))]
    if common_cats:
        shared_features["categories"] = common_cats
        matching_features.extend([f"Category: {c}" for c in common_cats])
        reasons.append(f"shares categories ({', '.join(common_cats[:3])})")

    # 2. Canonical genre overlap (crucial for Movie <-> TV Show cross-type matches)
    src_genres = set(extract_canonical_genres(str(source_row.get("listed_in", ""))))
    cand_genres = set(extract_canonical_genres(str(candidate_row.get("listed_in", ""))))
    common_genres = sorted(src_genres & cand_genres)
    if common_genres:
        display_genres = [canonical_genre_display(g) for g in common_genres]
        shared_features["genres"] = display_genres
        matching_features.extend([f"Genre: {g}" for g in display_genres])
        if not common_cats:
            reasons.append(f"shares genre themes ({', '.join(display_genres[:3])})")

    # 3. Director overlap
    src_dirs = {d.lower(): d for d in _valid_items(str(source_row.get("director", "")))}
    cand_dirs = {d.lower(): d for d in _valid_items(str(candidate_row.get("director", "")))}
    common_dirs = [src_dirs[k] for k in sorted(set(src_dirs) & set(cand_dirs))]
    if common_dirs:
        shared_features["directors"] = common_dirs
        matching_features.extend([f"Director: {d}" for d in common_dirs])
        reasons.append(f"same director ({', '.join(common_dirs[:2])})")

    # 4. Production country overlap
    src_ctry = {c.lower(): c for c in _valid_items(str(source_row.get("country", "")))}
    cand_ctry = {c.lower(): c for c in _valid_items(str(candidate_row.get("country", "")))}
    common_ctry = [src_ctry[k] for k in sorted(set(src_ctry) & set(cand_ctry))]
    if common_ctry:
        shared_features["countries"] = common_ctry
        matching_features.extend([f"Country: {c}" for c in common_ctry])
        reasons.append(f"same country ({', '.join(common_ctry[:2])})")

    # 5. Maturity rating
    src_rating = str(source_row.get("rating", "")).strip()
    cand_rating = str(candidate_row.get("rating", "")).strip()
    if (
        src_rating
        and cand_rating
        and src_rating.lower() not in {"unknown", "unrated"}
        and src_rating.upper() == cand_rating.upper()
    ):
        shared_features["rating"] = [cand_rating]
        matching_features.append(f"Rating: {cand_rating}")
        reasons.append(f"same rating ({cand_rating})")

    # 6. Release era
    src_era = str(source_row.get("release_era", "")).strip()
    cand_era = str(candidate_row.get("release_era", "")).strip()
    if src_era and cand_era and src_era.lower() == cand_era.lower():
        label = _format_era(src_era)
        shared_features["release_era"] = [label]
        matching_features.append(f"Era: {label}")
        reasons.append(f"same release era ({label})")

    # 7. Cross-type indicator
    src_type = str(source_row.get("type", "")).strip()
    cand_type = str(candidate_row.get("type", "")).strip()
    cross_type = bool(src_type and cand_type and src_type != cand_type)

    if reasons:
        explanation = "Recommended because it " + ", ".join(reasons[:4]) + "."
        if cross_type:
            explanation += f" Cross-format match ({src_type} → {cand_type})."
    else:
        explanation = (
            f"Recommended based on overall metadata vector similarity "
            f"(cosine score {similarity_score:.2f})."
        )

    return {
        "explanation": explanation,
        "shared_features": shared_features,
        "matching_features": matching_features,
        "channel_similarities": channel_similarities or {},
        "cross_type_match": cross_type,
    }

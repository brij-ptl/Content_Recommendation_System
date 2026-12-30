"""Structured metadata feature extraction (director, country, rating, era, duration, type)."""

from __future__ import annotations

from typing import List

from ml.data_processing.text_normalization import split_multivalue_field, to_token


_RATING_GROUP_MAP = {
    "TV-Y": "kids",
    "TV-Y7": "kids",
    "TV-Y7-FV": "kids",
    "G": "kids",
    "TV-G": "family",
    "PG": "family",
    "TV-PG": "family",
    "PG-13": "teen",
    "TV-14": "teen",
    "R": "adult",
    "TV-MA": "adult",
    "NC-17": "adult",
    "NR": "unrated",
    "UR": "unrated",
}


def extract_director_tokens(director: str) -> List[str]:
    """Extract director tokens, excluding unknown/missing placeholders."""
    if not director or director.strip().lower() in {"unknown", "not given"}:
        return []
    tokens: List[str] = []
    for name in split_multivalue_field(director):
        token = to_token(name, prefix="dir")
        if token:
            tokens.append(token)
    return tokens


def extract_country_tokens(country: str) -> List[str]:
    """Extract production country tokens, excluding unknown/missing placeholders."""
    if not country or country.strip().lower() in {"unknown", "not given"}:
        return []
    tokens: List[str] = []
    for item in split_multivalue_field(country):
        token = to_token(item, prefix="ctry")
        if token:
            tokens.append(token)
    return tokens


def extract_rating_tokens(rating: str) -> List[str]:
    """Extract normalized rating and audience maturity group tokens."""
    if not rating or rating.strip().lower() in {"unknown", "unrated"}:
        return []
    clean = rating.strip().upper()
    tokens = [to_token(clean, prefix="rating")]
    group = _RATING_GROUP_MAP.get(clean)
    if group and group != "unrated":
        tokens.append(f"aud_{group}")
    return [t for t in tokens if t]


def release_year_to_era(year: int | float | None) -> str:
    """Bucket a release year into a meaningful cinematic/TV era."""
    if year is None:
        return ""
    y = int(year)
    if y < 1980:
        return "classic_pre1980"
    if y < 1990:
        return "1980s"
    if y < 2000:
        return "1990s"
    if y < 2010:
        return "2000s"
    if y < 2015:
        return "early_2010s"
    if y < 2020:
        return "late_2010s"
    return "2020s"


def extract_era_tokens(release_year: int | float | None) -> List[str]:
    """Return release-era token for vectorization."""
    era = release_year_to_era(release_year)
    return [f"era_{era}"] if era else []


def extract_duration_tokens(duration_value: float | None, duration_unit: str) -> List[str]:
    """Bucket duration into comparable length categories for Movies and TV Shows."""
    if duration_value is None or duration_unit not in {"min", "season"}:
        return []
    val = float(duration_value)
    if duration_unit == "min":
        if val < 60:
            return ["dur_short_movie"]
        if val < 100:
            return ["dur_standard_movie"]
        if val < 130:
            return ["dur_feature_movie"]
        return ["dur_long_movie"]
    # TV Show seasons
    if val <= 1:
        return ["dur_limited_series"]
    if val <= 3:
        return ["dur_multi_season"]
    return ["dur_long_series"]


def extract_type_tokens(content_type: str) -> List[str]:
    """Return normalized content type token (Movie / TV Show)."""
    token = to_token(content_type, prefix="type")
    return [token] if token else []

"""Canonical genre theme extraction enabling cross-type (Movie <-> TV Show) matching.

In the Netflix dataset, `listed_in` uses type-specific labels such as 'Dramas' vs
'TV Dramas' or 'Comedies' vs 'TV Comedies'. Mapping these into shared canonical genre
themes lets the recommendation engine surface relevant cross-type titles when metadata
supports meaningful similarity.
"""

from __future__ import annotations

from typing import Dict, List, Set

from ml.data_processing.text_normalization import split_multivalue_field, to_token


# Mapping from lowercase exact Netflix listed_in categories to canonical theme(s).
CANONICAL_GENRE_MAP: Dict[str, List[str]] = {
    "action & adventure": ["action", "adventure"],
    "tv action & adventure": ["action", "adventure"],
    "anime features": ["anime", "animation"],
    "anime series": ["anime", "animation"],
    "british tv shows": ["british"],
    "children & family movies": ["family", "kids"],
    "kids' tv": ["family", "kids"],
    "classic & cult tv": ["classic", "cult"],
    "classic movies": ["classic"],
    "cult movies": ["cult"],
    "comedies": ["comedy"],
    "tv comedies": ["comedy"],
    "stand-up comedy": ["comedy", "standup"],
    "stand-up comedy & talk shows": ["comedy", "standup", "talk_show"],
    "crime tv shows": ["crime"],
    "documentaries": ["documentary"],
    "docuseries": ["documentary"],
    "science & nature tv": ["documentary", "science_nature"],
    "dramas": ["drama"],
    "tv dramas": ["drama"],
    "faith & spirituality": ["faith_spirituality"],
    "horror movies": ["horror"],
    "tv horror": ["horror"],
    "independent movies": ["independent"],
    "international movies": ["international"],
    "international tv shows": ["international"],
    "korean tv shows": ["korean", "international"],
    "spanish-language tv shows": ["spanish", "international"],
    "lgbtq movies": ["lgbtq"],
    "music & musicals": ["music"],
    "reality tv": ["reality"],
    "romantic movies": ["romance"],
    "romantic tv shows": ["romance"],
    "sci-fi & fantasy": ["scifi", "fantasy"],
    "tv sci-fi & fantasy": ["scifi", "fantasy"],
    "sports movies": ["sports"],
    "teen tv shows": ["teen"],
    "thrillers": ["thriller"],
    "tv thrillers": ["thriller"],
    "tv mysteries": ["mystery", "thriller"],
    "movies": ["general_movie"],
    "tv shows": ["general_tv"],
}


def extract_canonical_genres(listed_in: str) -> List[str]:
    """Extract sorted unique canonical genre names from a `listed_in` string."""
    categories = split_multivalue_field(listed_in)
    themes: Set[str] = set()
    for category in categories:
        key = category.lower()
        if key in CANONICAL_GENRE_MAP:
            themes.update(CANONICAL_GENRE_MAP[key])
        else:
            fallback = to_token(category)
            if fallback:
                themes.add(fallback)
    return sorted(themes)


def extract_genre_tokens(listed_in: str) -> List[str]:
    """Return prefixed canonical genre tokens suitable for vectorization."""
    return [f"genre_{g}" for g in extract_canonical_genres(listed_in)]


def canonical_genre_display(genre_key: str) -> str:
    """Format a canonical genre key for human-readable explanations."""
    return genre_key.replace("_", " ").title()

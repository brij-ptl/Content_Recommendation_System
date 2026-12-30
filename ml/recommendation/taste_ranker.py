"""Transparent user taste preference matching and configurable ranking helpers.

Separates:
- Content similarity score (cosine similarity from ML feature matrix)
- External audience rating / votes / popularity (only when verified external data exists)
- User taste match score (overlap with user-selected genres, moods, and theme hints)
- Final ranking score (transparent, documented formula per ranking strategy)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple


MOOD_GENRE_MAP: Dict[str, Set[str]] = {
    "deep and emotional": {"drama", "romance", "documentary"},
    "mind-bending": {"scifi", "mystery", "thriller", "fantasy"},
    "suspenseful": {"thriller", "crime", "mystery", "horror"},
    "dark and mysterious": {"horror", "mystery", "thriller", "crime"},
    "inspirational": {"documentary", "sports", "drama", "faith_spirituality"},
    "romantic": {"romance", "drama", "comedy"},
    "action-packed": {"action", "adventure", "scifi", "crime"},
    "light-hearted": {"comedy", "family", "kids", "music", "reality"},
    "realistic": {"documentary", "drama", "crime", "sports"},
    "philosophical": {"drama", "documentary", "scifi", "independent"},
}

THEME_GENRE_MAP: Dict[str, Set[str]] = {
    "time travel": {"scifi", "fantasy", "mystery"},
    "space exploration": {"scifi", "adventure", "documentary"},
    "psychological manipulation": {"thriller", "mystery", "crime", "drama"},
    "crime investigation": {"crime", "mystery", "thriller", "documentary"},
    "survival": {"adventure", "action", "thriller", "horror", "drama"},
    "family relationships": {"family", "drama", "comedy"},
    "revenge": {"action", "thriller", "crime", "drama"},
    "friendship": {"comedy", "drama", "family", "teen"},
    "artificial intelligence": {"scifi", "thriller", "documentary"},
    "historical events": {"documentary", "classic", "drama", "international"},
}


def compute_taste_match(
    candidate: Dict[str, Any],
    preferred_genres: Optional[List[str]] = None,
    moods: Optional[List[str]] = None,
    themes: Optional[List[str]] = None,
    custom_theme: Optional[str] = None,
    preferred_language: Optional[str] = None,
) -> Tuple[Optional[float], List[str]]:
    """Compute a transparent taste match score (0.0 to 1.0) and list of matched reasons.

    Returns `(None, [])` when the user did not supply any taste preferences.
    """
    pref_genres_clean = [g.strip().lower() for g in (preferred_genres or []) if g and g.strip()]
    moods_clean = [m.strip().lower() for m in (moods or []) if m and m.strip()]
    themes_clean = [t.strip().lower() for t in (themes or []) if t and t.strip()]
    custom_clean = (custom_theme or "").strip().lower()
    lang_clean = (preferred_language or "").strip().lower()

    has_any_pref = bool(
        pref_genres_clean or moods_clean or themes_clean or custom_clean or lang_clean
    )
    if not has_any_pref:
        return None, []

    cand_cats = {c.lower() for c in (candidate.get("genres") or [])}
    cand_canonical = {g.lower() for g in (candidate.get("canonical_genres") or [])}
    cand_listed = str(candidate.get("listed_in") or "").lower()
    cand_title = str(candidate.get("title") or "").lower()
    cand_countries = {c.lower() for c in (candidate.get("countries") or [])}

    score_parts: List[float] = []
    reasons: List[str] = []

    # 1. Explicit genre preferences
    if pref_genres_clean:
        hits = [
            g for g in pref_genres_clean
            if g in cand_cats or g in cand_listed or g in cand_canonical
        ]
        score_parts.append(len(hits) / len(pref_genres_clean))
        if hits:
            reasons.append(f"Matches preferred genre(s): {', '.join(h.title() for h in hits[:3])}")

    # 2. Mood preferences mapped via canonical genre affinity
    if moods_clean:
        matched_moods: List[str] = []
        for mood in moods_clean:
            mapped = MOOD_GENRE_MAP.get(mood, set())
            if mapped and (cand_canonical & mapped):
                matched_moods.append(mood.title())
        score_parts.append(len(matched_moods) / len(moods_clean))
        if matched_moods:
            reasons.append(f"Fits mood preference: {', '.join(matched_moods[:3])}")

    # 3. Story / theme preferences (honestly scoped to genre/category/title signals)
    if themes_clean or custom_clean:
        all_themes = list(themes_clean)
        if custom_clean:
            all_themes.append(custom_clean)
        matched_themes: List[str] = []
        for theme in all_themes:
            mapped = THEME_GENRE_MAP.get(theme, set())
            if (mapped and (cand_canonical & mapped)) or (
                theme in cand_title or theme in cand_listed
            ):
                matched_themes.append(theme.title())
        score_parts.append(len(matched_themes) / len(all_themes))
        if matched_themes:
            reasons.append(f"Aligns with theme hint: {', '.join(matched_themes[:3])}")

    # 4. Language hint (only when country/category explicitly supports it)
    if lang_clean:
        lang_hit = (
            lang_clean in cand_listed
            or (lang_clean == "korean" and "south korea" in cand_countries)
            or (lang_clean == "japanese" and "japan" in cand_countries)
            or (lang_clean == "hindi" and "india" in cand_countries)
            or (lang_clean == "spanish" and any(c in cand_countries for c in {"spain", "mexico", "argentina", "colombia"}))
            or (lang_clean == "french" and "france" in cand_countries)
            or (lang_clean == "english" and any(c in cand_countries for c in {"united states", "united kingdom", "canada", "australia"}))
        )
        score_parts.append(1.0 if lang_hit else 0.0)
        if lang_hit:
            reasons.append(f"Matches language preference: {lang_clean.title()}")

    if not score_parts:
        return None, []

    taste_score = round(sum(score_parts) / len(score_parts), 4)
    return taste_score, reasons


def rank_recommendations(
    recommendations: List[Dict[str, Any]],
    strategy: str = "best_overall",
) -> List[Dict[str, Any]]:
    """Apply a transparent, documented ranking strategy while keeping raw scores separate."""
    mode = str(strategy or "best_overall").strip().lower()

    for rec in recommendations:
        sim = float(rec.get("similarity_score") or 0.0)
        taste = rec.get("taste_match_score")
        taste_val = float(taste) if taste is not None else sim

        ext_rating = rec.get("audience_rating")
        rating_norm = (float(ext_rating) / 10.0) if ext_rating is not None else None
        popularity = rec.get("popularity")
        pop_norm = min(1.0, float(popularity) / 100.0) if popularity is not None else None

        if mode == "highest_rated":
            score = (0.70 * rating_norm + 0.30 * sim) if rating_norm is not None else sim
        elif mode == "most_popular":
            score = (0.65 * pop_norm + 0.35 * sim) if pop_norm is not None else sim
        elif mode == "best_taste_match":
            score = 0.55 * taste_val + 0.45 * sim
        elif mode == "balanced":
            components = [(0.50, sim), (0.25, taste_val)]
            if rating_norm is not None:
                components.append((0.15, rating_norm))
            if pop_norm is not None:
                components.append((0.10, pop_norm))
            w_sum = sum(w for w, _ in components)
            score = sum(w * v for w, v in components) / w_sum
        else:  # best_overall
            score = 0.80 * sim + 0.20 * taste_val if taste is not None else sim

        rec["ranking_score"] = round(float(score), 4)
        rec["ranking_strategy"] = mode

    return sorted(
        recommendations,
        key=lambda r: (
            -float(r.get("ranking_score") or 0.0),
            -float(r.get("similarity_score") or 0.0),
            str(r.get("title") or "").lower(),
        ),
    )


def build_manual_channel_tokens(
    preferred_genres: Optional[List[str]] = None,
    moods: Optional[List[str]] = None,
    themes: Optional[List[str]] = None,
    preferred_language: Optional[str] = None,
    countries: Optional[List[str]] = None,
    content_type: Optional[str] = None,
) -> Dict[str, str]:
    """Build atomic token strings per channel for Manual Taste Mode vectorization."""
    from ml.data_processing.text_normalization import to_token
    from ml.feature_engineering.genre_features import extract_canonical_genres

    genre_tokens: Set[str] = set()
    cat_tokens: Set[str] = set()
    ctry_tokens: Set[str] = set()
    type_tokens: Set[str] = set()

    for g in preferred_genres or []:
        if not g or not g.strip():
            continue
        cat_tok = to_token(g, prefix="cat")
        if cat_tok:
            cat_tokens.add(cat_tok)
        for canon in extract_canonical_genres(g):
            genre_tokens.add(f"genre_{canon}")

    for mood in moods or []:
        key = str(mood or "").strip().lower()
        for canon in MOOD_GENRE_MAP.get(key, set()):
            genre_tokens.add(f"genre_{canon}")

    for theme in themes or []:
        key = str(theme or "").strip().lower()
        for canon in THEME_GENRE_MAP.get(key, set()):
            genre_tokens.add(f"genre_{canon}")

    for c in countries or []:
        tok = to_token(c, prefix="ctry")
        if tok:
            ctry_tokens.add(tok)

    lang_to_countries = {
        "korean": ["south korea"],
        "japanese": ["japan"],
        "hindi": ["india"],
        "spanish": ["spain", "mexico"],
        "french": ["france"],
        "english": ["united states", "united kingdom"],
    }
    lang_key = str(preferred_language or "").strip().lower()
    for c in lang_to_countries.get(lang_key, []):
        tok = to_token(c, prefix="ctry")
        if tok:
            ctry_tokens.add(tok)

    if content_type and content_type.strip().lower() in {"movie", "tv show"}:
        tok = to_token(content_type, prefix="type")
        if tok:
            type_tokens.add(tok)

    return {
        "genre": " ".join(sorted(genre_tokens)),
        "category": " ".join(sorted(cat_tokens)),
        "country": " ".join(sorted(ctry_tokens)),
        "content_type": " ".join(sorted(type_tokens)),
    }

"""Normalizer converting provider-specific payloads into a unified CRS 2.0 metadata schema."""

from __future__ import annotations

from typing import Any, Dict, List


def empty_metadata_record(
    show_id: str,
    title: str,
    release_year: int,
    content_type: str,
    reason: str = "unavailable",
) -> Dict[str, Any]:
    """Return an honest, empty enrichment record when external metadata cannot be verified."""
    return {
        "netflix_show_id": show_id,
        "netflix_title": title,
        "official_title": title,
        "release_year": int(release_year),
        "content_type": content_type,
        "original_language": None,
        "overview": None,
        "external_id": None,
        "imdb_id": None,
        "aliases": [],
        "directors": [],
        "principal_cast": [],
        "lead_actors": [],
        "lead_actresses": [],
        "screenwriters": [],
        "music_composers": [],
        "cinematographers": [],
        "producers": [],
        "editors": [],
        "creators": [],
        "source": None,
        "source_url": None,
        "match_confidence": 0.0,
        "verification_status": reason,
    }


def normalize_tmdb_record(
    show_id: str,
    netflix_title: str,
    netflix_year: int,
    content_type: str,
    details: Dict[str, Any],
    match_confidence: float,
    verification_status: str,
) -> Dict[str, Any]:
    """Normalize a TMDB movie/TV details + credits payload.

    Lead actor/actress lists are populated strictly from TMDB's explicit `gender`
    field (2 = male, 1 = female) and top billing — never guessed from names!
    """
    is_tv = content_type.strip().lower() == "tv show"
    official_title = details.get("name" if is_tv else "title") or netflix_title
    release_date = details.get("first_air_date" if is_tv else "release_date") or ""
    year = int(release_date[:4]) if len(release_date) >= 4 and release_date[:4].isdigit() else netflix_year

    credits = details.get("credits") or {}
    cast_raw = credits.get("cast") or []
    crew_raw = credits.get("crew") or []

    principal_cast: List[Dict[str, Any]] = []
    lead_actors: List[str] = []
    lead_actresses: List[str] = []

    for member in cast_raw[:10]:
        name = str(member.get("name") or "").strip()
        if not name:
            continue
        gender_code = member.get("gender")
        entry = {
            "name": name,
            "character": member.get("character") or None,
            "order": member.get("order"),
        }
        principal_cast.append(entry)
        # Only populate lead_actors / lead_actresses from explicit provider gender metadata & top 4 billing
        order = member.get("order")
        if order is not None and order < 4:
            if gender_code == 2 and name not in lead_actors:
                lead_actors.append(name)
            elif gender_code == 1 and name not in lead_actresses:
                lead_actresses.append(name)

    def _crew_by_jobs(jobs: set[str]) -> List[str]:
        seen: List[str] = []
        for person in crew_raw:
            job = str(person.get("job") or "").strip().lower()
            name = str(person.get("name") or "").strip()
            if job in jobs and name and name not in seen:
                seen.append(name)
        return seen

    creators = [
        str(c.get("name") or "").strip()
        for c in (details.get("created_by") or [])
        if c.get("name")
    ]
    ext_id = details.get("id")
    kind_path = "tv" if is_tv else "movie"

    return {
        "netflix_show_id": show_id,
        "netflix_title": netflix_title,
        "official_title": official_title,
        "release_year": year,
        "content_type": content_type,
        "original_language": details.get("original_language"),
        "overview": details.get("overview") or None,
        "external_id": f"tmdb:{kind_path}:{ext_id}" if ext_id else None,
        "imdb_id": details.get("imdb_id") or (details.get("external_ids") or {}).get("imdb_id"),
        "aliases": [],
        "directors": _crew_by_jobs({"director"}) if not is_tv else [],
        "creators": creators if is_tv else [],
        "principal_cast": principal_cast,
        "lead_actors": lead_actors,
        "lead_actresses": lead_actresses,
        "screenwriters": _crew_by_jobs({"screenplay", "writer", "story"}),
        "music_composers": _crew_by_jobs({"original music composer", "music", "composer"}),
        "cinematographers": _crew_by_jobs({"director of photography", "cinematography"}),
        "producers": _crew_by_jobs({"producer", "executive producer"})[:5],
        "editors": _crew_by_jobs({"editor"}),
        "source": "TMDB API",
        "source_url": f"https://www.themoviedb.org/{kind_path}/{ext_id}" if ext_id else None,
        "match_confidence": match_confidence,
        "verification_status": verification_status,
    }

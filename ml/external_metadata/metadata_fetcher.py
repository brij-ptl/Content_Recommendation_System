"""External provider fetchers: TMDB API (optional key) and Wikidata SPARQL (no key needed)."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from ml.config.ml_config import DEFAULT_EXTERNAL_METADATA_CONFIG, ExternalMetadataConfig
from ml.external_metadata.metadata_client import MetadataHttpClient
from ml.external_metadata.metadata_normalizer import normalize_tmdb_record
from ml.external_metadata.metadata_validator import validate_external_match


logger = logging.getLogger(__name__)

TMDB_BASE_URL = "https://api.themoviedb.org/3"
WIKIDATA_SPARQL_URL = "https://query.wikidata.org/sparql"


class TmdbMetadataFetcher:
    """Optional TMDB API provider (activated only when `TMDB_API_KEY` env var is set)."""

    def __init__(
        self,
        config: ExternalMetadataConfig = DEFAULT_EXTERNAL_METADATA_CONFIG,
        client: Optional[MetadataHttpClient] = None,
    ) -> None:
        self.api_key = config.tmdb_api_key
        self.client = client or MetadataHttpClient(timeout=config.request_timeout_seconds)

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def fetch(
        self,
        show_id: str,
        title: str,
        release_year: int,
        content_type: str,
    ) -> Optional[Dict[str, Any]]:
        if not self.is_configured:
            return None
        is_tv = content_type.strip().lower() == "tv show"
        search_endpoint = f"{TMDB_BASE_URL}/search/{'tv' if is_tv else 'movie'}"
        params: Dict[str, Any] = {"api_key": self.api_key, "query": title}
        if release_year > 0:
            params["first_air_date_year" if is_tv else "year"] = int(release_year)

        search_data = self.client.get_json(search_endpoint, params=params)
        if not search_data or not search_data.get("results"):
            return None

        best_item = None
        best_conf = 0.0
        best_status = "rejected"
        for item in search_data["results"][:5]:
            cand_title = item.get("name" if is_tv else "title") or ""
            date_str = item.get("first_air_date" if is_tv else "release_date") or ""
            cand_year = int(date_str[:4]) if len(date_str) >= 4 and date_str[:4].isdigit() else None
            conf, status = validate_external_match(
                netflix_title=title,
                netflix_year=release_year,
                netflix_type=content_type,
                candidate_title=cand_title,
                candidate_year=cand_year,
                candidate_type="tv show" if is_tv else "movie",
            )
            if conf > best_conf:
                best_conf, best_status, best_item = conf, status, item

        if not best_item or best_status == "rejected":
            return None

        tmdb_id = best_item.get("id")
        detail_endpoint = f"{TMDB_BASE_URL}/{'tv' if is_tv else 'movie'}/{tmdb_id}"
        details = self.client.get_json(
            detail_endpoint,
            params={"api_key": self.api_key, "append_to_response": "credits,external_ids"},
        )
        if not details:
            return None

        return normalize_tmdb_record(
            show_id=show_id,
            netflix_title=title,
            netflix_year=release_year,
            content_type=content_type,
            details=details,
            match_confidence=best_conf,
            verification_status=best_status,
        )


class WikidataMetadataFetcher:
    """Zero-key Wikidata SPARQL provider for verified film/series metadata."""

    def __init__(self, client: Optional[MetadataHttpClient] = None) -> None:
        self.client = client or MetadataHttpClient(timeout=6.0)

    def fetch(
        self,
        show_id: str,
        title: str,
        release_year: int,
        content_type: str,
    ) -> Optional[Dict[str, Any]]:
        escaped = title.replace("\\", "\\\\").replace('"', '\\"')
        is_tv = content_type.strip().lower() == "tv show"
        instance_clause = "wdt:P31/wdt:P279* wd:Q5398426" if is_tv else "wdt:P31/wdt:P279* wd:Q11424"
        query = f"""
        SELECT ?item ?itemLabel ?pubDate ?imdbId ?dirLabel ?composerLabel ?writerLabel WHERE {{
          ?item {instance_clause} .
          ?item rdfs:label "{escaped}"@en .
          OPTIONAL {{ ?item wdt:P577 ?pubDate . }}
          OPTIONAL {{ ?item wdt:P345 ?imdbId . }}
          OPTIONAL {{ ?item wdt:P57 ?dir . }}
          OPTIONAL {{ ?item wdt:P86 ?composer . }}
          OPTIONAL {{ ?item wdt:P58 ?writer . }}
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
        }} LIMIT 10
        """
        data = self.client.get_json(WIKIDATA_SPARQL_URL, params={"query": query, "format": "json"})
        bindings = ((data or {}).get("results") or {}).get("bindings") or []
        if not bindings:
            return None

        best_uri = None
        best_label = title
        best_year = None
        best_conf = 0.0
        best_status = "rejected"
        grouped: Dict[str, Dict[str, Any]] = {}

        for row in bindings:
            uri = (row.get("item") or {}).get("value")
            if not uri:
                continue
            label = (row.get("itemLabel") or {}).get("value", title)
            pub = (row.get("pubDate") or {}).get("value", "")
            cand_year = int(pub[:4]) if len(pub) >= 4 and pub[:4].isdigit() else None
            bucket = grouped.setdefault(
                uri,
                {
                    "label": label,
                    "year": cand_year,
                    "imdb_id": (row.get("imdbId") or {}).get("value"),
                    "directors": set(),
                    "composers": set(),
                    "writers": set(),
                },
            )
            if (row.get("dirLabel") or {}).get("value"):
                bucket["directors"].add(row["dirLabel"]["value"])
            if (row.get("composerLabel") or {}).get("value"):
                bucket["composers"].add(row["composerLabel"]["value"])
            if (row.get("writerLabel") or {}).get("value"):
                bucket["writers"].add(row["writerLabel"]["value"])

        for uri, info in grouped.items():
            conf, status = validate_external_match(
                netflix_title=title,
                netflix_year=release_year,
                netflix_type=content_type,
                candidate_title=info["label"],
                candidate_year=info["year"],
                candidate_type=content_type,
            )
            if conf > best_conf:
                best_conf, best_status, best_uri, best_label, best_year = (
                    conf,
                    status,
                    uri,
                    info["label"],
                    info["year"],
                )

        if not best_uri or best_status == "rejected":
            return None

        chosen = grouped[best_uri]
        qid = best_uri.rsplit("/", 1)[-1]

        return {
            "netflix_show_id": show_id,
            "netflix_title": title,
            "official_title": best_label,
            "release_year": best_year or release_year,
            "content_type": content_type,
            "original_language": None,
            "overview": None,
            "external_id": f"wikidata:{qid}",
            "imdb_id": chosen["imdb_id"],
            "aliases": [],
            "directors": sorted(chosen["directors"]),
            "creators": [],
            "principal_cast": [],
            "lead_actors": [],
            "lead_actresses": [],
            "screenwriters": sorted(chosen["writers"]),
            "music_composers": sorted(chosen["composers"]),
            "cinematographers": [],
            "producers": [],
            "editors": [],
            "source": "Wikidata SPARQL",
            "source_url": best_uri,
            "match_confidence": best_conf,
            "verification_status": best_status,
        }

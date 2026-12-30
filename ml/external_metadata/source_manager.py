"""Provider orchestrator managing cache -> TMDB (optional) -> Wikidata -> graceful fallback."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from ml.config.ml_config import DEFAULT_EXTERNAL_METADATA_CONFIG, ExternalMetadataConfig
from ml.external_metadata.metadata_cache import MetadataCache
from ml.external_metadata.metadata_fetcher import TmdbMetadataFetcher, WikidataMetadataFetcher
from ml.external_metadata.metadata_normalizer import empty_metadata_record


logger = logging.getLogger(__name__)


class MetadataSourceManager:
    """Fetches, validates, and caches external metadata without risking core availability."""

    def __init__(
        self,
        config: ExternalMetadataConfig = DEFAULT_EXTERNAL_METADATA_CONFIG,
        cache: Optional[MetadataCache] = None,
        tmdb_fetcher: Optional[TmdbMetadataFetcher] = None,
        wikidata_fetcher: Optional[WikidataMetadataFetcher] = None,
    ) -> None:
        self.config = config
        self.cache = cache or MetadataCache(ttl_days=config.cache_ttl_days)
        self.tmdb_fetcher = tmdb_fetcher or TmdbMetadataFetcher(config=config)
        self.wikidata_fetcher = wikidata_fetcher or WikidataMetadataFetcher()

    def get_metadata(
        self,
        show_id: str,
        title: str,
        release_year: int,
        content_type: str,
        allow_live_fetch: bool = False,
    ) -> Dict[str, Any]:
        """Return cached metadata, optionally querying live providers if missing."""
        cached = self.cache.get(show_id)
        if cached is not None:
            return cached

        if not allow_live_fetch or not self.config.enable_live_fetch:
            return empty_metadata_record(
                show_id=show_id,
                title=title,
                release_year=release_year,
                content_type=content_type,
                reason="unavailable",
            )

        # 1. Try TMDB if API key is configured
        if self.tmdb_fetcher.is_configured:
            try:
                tmdb_record = self.tmdb_fetcher.fetch(show_id, title, release_year, content_type)
                if tmdb_record is not None:
                    self.cache.set(show_id, tmdb_record)
                    return tmdb_record
            except Exception as exc:
                logger.warning("TMDB lookup failed for '%s': %s", title, exc)

        # 2. Fallback to Wikidata SPARQL (no API key required)
        try:
            wiki_record = self.wikidata_fetcher.fetch(show_id, title, release_year, content_type)
            if wiki_record is not None:
                self.cache.set(show_id, wiki_record)
                return wiki_record
        except Exception as exc:
            logger.warning("Wikidata lookup failed for '%s': %s", title, exc)

        # 3. Graceful honest fallback (cache negative result briefly so we don't hammer APIs)
        fallback = empty_metadata_record(
            show_id=show_id,
            title=title,
            release_year=release_year,
            content_type=content_type,
            reason="unavailable",
        )
        return fallback

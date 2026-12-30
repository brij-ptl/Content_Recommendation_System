"""Verified awards and nominations fetcher backed by Wikidata SPARQL + local JSON cache."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from ml.awards_analysis.awards_normalizer import build_award_record
from ml.awards_analysis.awards_validator import filter_verified_awards
from ml.config.ml_config import AWARDS_CACHE_DIR
from ml.external_metadata.metadata_cache import MetadataCache
from ml.external_metadata.metadata_client import MetadataHttpClient


logger = logging.getLogger(__name__)

WIKIDATA_SPARQL_URL = "https://query.wikidata.org/sparql"


class AwardsFetcher:
    """Fetches production-specific awards (P166) and nominations (P1411) from Wikidata."""

    def __init__(
        self,
        cache: Optional[MetadataCache] = None,
        client: Optional[MetadataHttpClient] = None,
    ) -> None:
        self.cache = cache or MetadataCache(cache_dir=AWARDS_CACHE_DIR, ttl_days=30)
        self.client = client or MetadataHttpClient(timeout=6.0)

    def fetch_for_title(
        self,
        show_id: str,
        title: str,
        wikidata_qid: Optional[str] = None,
        allow_live_fetch: bool = False,
    ) -> List[Dict[str, Any]]:
        """Return cached awards, or optionally query Wikidata if `wikidata_qid` is known."""
        cached = self.cache.get(show_id)
        if cached is not None and isinstance(cached.get("awards"), list):
            return cached["awards"]

        if not allow_live_fetch or not wikidata_qid:
            return []

        qid = str(wikidata_qid).replace("wikidata:", "").strip()
        if not qid.startswith("Q") or not qid[1:].isdigit():
            return []

        query = f"""
        SELECT ?awardLabel ?year ?forWorkLabel ?type WHERE {{
          {{
            wd:{qid} p:P166 ?stmt .
            ?stmt ps:P166 ?award .
            BIND("Won" AS ?type)
          }} UNION {{
            wd:{qid} p:P1411 ?stmt .
            ?stmt ps:P1411 ?award .
            BIND("Nominated" AS ?type)
          }}
          OPTIONAL {{ ?stmt pq:P585 ?pointInTime . BIND(YEAR(?pointInTime) AS ?year) }}
          OPTIONAL {{ ?stmt pq:P1686 ?forWork . }}
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
        }} LIMIT 50
        """
        try:
            data = self.client.get_json(
                WIKIDATA_SPARQL_URL,
                params={"query": query, "format": "json"},
            )
            bindings = ((data or {}).get("results") or {}).get("bindings") or []
            raw_records: List[Dict[str, Any]] = []
            for row in bindings:
                award_name = (row.get("awardLabel") or {}).get("value")
                if not award_name:
                    continue
                year_val = (row.get("year") or {}).get("value")
                year_int = int(year_val) if year_val and str(year_val).isdigit() else None
                outcome = (row.get("type") or {}).get("value", "Nominated")
                raw_records.append(
                    build_award_record(
                        award=award_name,
                        year=year_int,
                        category=None,
                        recipient=title,
                        production=title,
                        outcome=outcome,
                        source="Wikidata SPARQL",
                        source_url=f"https://www.wikidata.org/wiki/{qid}",
                        verification_status="verified",
                    )
                )
            verified = filter_verified_awards(raw_records, expected_production=title)
            self.cache.set(show_id, {"awards": verified})
            return verified
        except Exception as exc:
            logger.warning("Wikidata awards lookup failed for '%s' (%s): %s", title, qid, exc)
            return []

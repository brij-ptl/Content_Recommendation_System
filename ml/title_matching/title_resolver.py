"""Multi-stage intelligent title resolver supporting exact, alias, fuzzy, and year-validated matching."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from ml.config.ml_config import DEFAULT_TITLE_MATCHING_CONFIG, TitleMatchingConfig
from ml.title_matching.alias_matching import AliasRegistry
from ml.title_matching.fuzzy_matching import (
    combined_string_similarity,
    retrieve_fuzzy_candidates,
)
from ml.title_matching.matching_confidence import apply_metadata_boost, classify_resolution
from ml.title_matching.normalization import (
    extract_query_year,
    normalize_title,
    strip_leading_article,
)


class TitleResolver:
    """Resolves imperfect user queries to Netflix catalog titles with disambiguation."""

    def __init__(
        self,
        df: pd.DataFrame,
        alias_registry: Optional[AliasRegistry] = None,
        config: TitleMatchingConfig = DEFAULT_TITLE_MATCHING_CONFIG,
    ) -> None:
        self.df = df
        self.config = config
        self.alias_registry = alias_registry or AliasRegistry()

        self.show_ids: List[str] = df["show_id"].astype(str).tolist()
        self.titles: List[str] = df["title"].astype(str).tolist()
        self.types: List[str] = df["type"].astype(str).tolist()
        self.years: List[int] = [int(y) if pd.notna(y) else 0 for y in df["release_year"].tolist()]
        self.norm_titles: List[str] = [normalize_title(t) for t in self.titles]
        self.article_stripped: List[str] = [strip_leading_article(nt) for nt in self.norm_titles]

        self._id_to_idx: Dict[str, int] = {
            sid.lower(): i for i, sid in enumerate(self.show_ids)
        }
        self._norm_to_indices: Dict[str, List[int]] = {}
        self._stripped_to_indices: Dict[str, List[int]] = {}
        for idx, (nt, st) in enumerate(zip(self.norm_titles, self.article_stripped)):
            self._norm_to_indices.setdefault(nt, []).append(idx)
            if st and st != nt:
                self._stripped_to_indices.setdefault(st, []).append(idx)

    def _candidate_payload(
        self,
        idx: int,
        confidence: float,
        match_type: str,
    ) -> Dict[str, Any]:
        return {
            "index": idx,
            "show_id": self.show_ids[idx],
            "title": self.titles[idx],
            "type": self.types[idx],
            "release_year": self.years[idx],
            "confidence": round(float(confidence), 4),
            "match_type": match_type,
        }

    def resolve(
        self,
        raw_query: str,
        release_year: Optional[int] = None,
        content_type: Optional[str] = None,
        max_candidates: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Resolve a user title query into exact, auto_corrected, ambiguous, or not_found."""
        query = str(raw_query or "").strip()
        if not query:
            return {
                "query": raw_query,
                "status": "not_found",
                "resolved": None,
                "candidates": [],
                "corrected": False,
                "message": "Please enter a title to search.",
            }

        # 0. Direct show_id lookup
        if query.lower() in self._id_to_idx:
            idx = self._id_to_idx[query.lower()]
            cand = self._candidate_payload(idx, 1.0, "exact")
            return {
                "query": query,
                "status": "exact",
                "resolved": cand,
                "candidates": [cand],
                "corrected": False,
                "message": None,
            }

        clean_query, suffix_year = extract_query_year(query)
        target_year = release_year if release_year is not None else suffix_year
        q_norm = normalize_title(clean_query)
        q_stripped = strip_leading_article(q_norm)
        limit = max_candidates or self.config.max_candidates

        candidates_map: Dict[int, Dict[str, Any]] = {}

        # 1. Exact normalized match
        exact_indices = list(self._norm_to_indices.get(q_norm, []))
        if not exact_indices and q_stripped:
            exact_indices = list(self._stripped_to_indices.get(q_stripped, []))
        if not exact_indices and q_stripped:
            exact_indices = list(self._norm_to_indices.get(q_stripped, []))

        for idx in exact_indices:
            conf = apply_metadata_boost(
                1.0, self.years[idx], target_year, self.types[idx], content_type
            )
            candidates_map[idx] = self._candidate_payload(idx, conf, "exact")

        # 2. Alias match (verified external aliases only)
        if self.alias_registry:
            for sid in self.alias_registry.lookup(clean_query):
                idx = self._id_to_idx.get(sid.lower())
                if idx is not None and idx not in candidates_map:
                    conf = apply_metadata_boost(
                        0.96, self.years[idx], target_year, self.types[idx], content_type
                    )
                    candidates_map[idx] = self._candidate_payload(idx, conf, "alias")

        # 3. Fuzzy matching (always retrieve candidates if no unique exact match)
        if len(exact_indices) != 1 or target_year is not None:
            fuzzy_hits = retrieve_fuzzy_candidates(
                q_norm, self.norm_titles, limit=30, score_cutoff=45.0
            )
            # Also try article-stripped fuzzy search for typos like "Dark knite"
            if q_stripped and q_stripped != q_norm:
                fuzzy_hits += retrieve_fuzzy_candidates(
                    q_stripped, self.article_stripped, limit=15, score_cutoff=45.0
                )

            seen_fuzzy: set[int] = set()
            for idx, _ in fuzzy_hits:
                if idx in candidates_map or idx in seen_fuzzy:
                    continue
                seen_fuzzy.add(idx)
                s_full = combined_string_similarity(q_norm, self.norm_titles[idx])
                s_strip = (
                    combined_string_similarity(q_stripped, self.article_stripped[idx])
                    if q_stripped and self.article_stripped[idx]
                    else 0.0
                )
                base_sim = max(s_full, s_strip)
                conf = apply_metadata_boost(
                    base_sim, self.years[idx], target_year, self.types[idx], content_type
                )
                if conf >= self.config.suggestion_threshold:
                    candidates_map[idx] = self._candidate_payload(idx, conf, "fuzzy")

        candidates = sorted(
            candidates_map.values(),
            key=lambda c: (-c["confidence"], -c["release_year"], c["title"].lower()),
        )[:limit]

        status = classify_resolution(candidates, self.config)
        resolved = candidates[0] if status in {"exact", "auto_corrected"} else None
        corrected = False
        message: Optional[str] = None

        if status == "auto_corrected" and resolved is not None:
            corrected = resolved["title"].strip().lower() != query.strip().lower()
            message = (
                f"You searched for: {query}. "
                f"Showing results for: {resolved['title']} ({resolved['release_year']})."
            )
        elif status == "ambiguous":
            message = (
                f"Multiple possible matches found for '{query}'. "
                "Please select the intended title below."
            )
        elif status == "not_found":
            message = (
                f"No reliable match for '{query}' was found in the Netflix catalog."
            )

        return {
            "query": query,
            "status": status,
            "resolved": resolved,
            "candidates": candidates,
            "corrected": corrected,
            "message": message,
        }

"""Alias dictionary matching for alternative, international, or localized titles."""

from __future__ import annotations

from typing import Dict, List

from ml.title_matching.normalization import normalize_title


class AliasRegistry:
    """Maps normalized alternative/international titles to Netflix `show_id`s.

    Aliases are registered strictly from verified external metadata or explicit
    configuration — never fabricated.
    """

    def __init__(self) -> None:
        self._alias_to_ids: Dict[str, List[str]] = {}

    def register(self, show_id: str, alias: str) -> None:
        key = normalize_title(alias)
        if not key or not show_id:
            return
        ids = self._alias_to_ids.setdefault(key, [])
        if show_id not in ids:
            ids.append(show_id)

    def lookup(self, query: str) -> List[str]:
        key = normalize_title(query)
        return list(self._alias_to_ids.get(key, []))

    def load_mapping(self, mapping: Dict[str, List[str]]) -> None:
        """Load `{show_id: [alias1, alias2, ...]}` into the registry."""
        for show_id, aliases in mapping.items():
            for alias in aliases:
                self.register(show_id, alias)

    def __len__(self) -> int:
        return len(self._alias_to_ids)

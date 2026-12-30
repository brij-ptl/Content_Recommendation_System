"""Disk-backed JSON cache with TTL freshness tracking for external metadata."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

from ml.config.ml_config import EXTERNAL_METADATA_CACHE_DIR


class MetadataCache:
    """Thread-safe-enough local JSON cache keyed by Netflix `show_id` or custom key."""

    def __init__(
        self,
        cache_dir: Path = EXTERNAL_METADATA_CACHE_DIR,
        ttl_days: int = 30,
    ) -> None:
        self.cache_dir = cache_dir
        self.ttl_seconds = max(1, int(ttl_days)) * 86400
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, key: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(key).lower())
        return self.cache_dir / f"{safe}.json"

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        path = self._path_for(key)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        fetched_at = float(payload.get("_cached_at", 0))
        if fetched_at <= 0 or (time.time() - fetched_at) > self.ttl_seconds:
            return None
        return payload.get("data")

    def set(self, key: str, data: Dict[str, Any]) -> None:
        path = self._path_for(key)
        envelope = {
            "_cached_at": time.time(),
            "key": key,
            "data": data,
        }
        try:
            path.write_text(json.dumps(envelope, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

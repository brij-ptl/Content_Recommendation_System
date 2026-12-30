"""Rate-limited, retrying HTTP client for legitimate external metadata APIs."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

import requests

from ml.config.ml_config import DEFAULT_EXTERNAL_METADATA_CONFIG


logger = logging.getLogger(__name__)


class MetadataHttpClient:
    """Thin HTTP wrapper enforcing timeouts, user-agent, throttling, and safe retries."""

    def __init__(
        self,
        timeout: float = DEFAULT_EXTERNAL_METADATA_CONFIG.request_timeout_seconds,
        min_interval_seconds: float = 0.25,
        max_retries: int = 2,
        user_agent: str = DEFAULT_EXTERNAL_METADATA_CONFIG.user_agent,
    ) -> None:
        self.timeout = timeout
        self.min_interval = min_interval_seconds
        self.max_retries = max_retries
        self.headers = {"User-Agent": user_agent, "Accept": "application/json"}
        self._last_request_ts = 0.0

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_request_ts = time.monotonic()

    def get_json(
        self,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Perform a GET request returning parsed JSON, or None on failure."""
        req_headers = dict(self.headers)
        if headers:
            req_headers.update(headers)

        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                resp = requests.get(
                    url,
                    params=params,
                    headers=req_headers,
                    timeout=self.timeout,
                )
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code in {429, 502, 503, 504} and attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                logger.warning("Metadata request to %s returned HTTP %s", url, resp.status_code)
                return None
            except requests.RequestException as exc:
                if attempt < self.max_retries:
                    time.sleep(0.4 * (attempt + 1))
                    continue
                logger.warning("Metadata request to %s failed: %s", url, exc)
                return None
        return None

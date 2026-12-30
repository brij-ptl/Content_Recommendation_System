"""Country-aware index filtering (same_country, selected_countries, cross_country, all)."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from ml.country_analysis.country_analyzer import extract_countries_list


def filter_indices_by_country_mode(
    df: pd.DataFrame,
    source_index: int,
    country_mode: str = "all",
    selected_countries: Optional[List[str]] = None,
) -> np.ndarray:
    """Return allowed row indices matching a country mode constraint.

    Modes:
        - 'all': no country restriction.
        - 'same_country': shares at least one production country with the source title.
        - 'selected_countries': associated with at least one country in `selected_countries`.
        - 'cross_country': shares NO production country with the source title (excludes Unknown).
    """
    mode = str(country_mode or "all").strip().lower()
    if mode == "all" and not selected_countries:
        return np.arange(len(df), dtype=np.int64)

    # Explicit country list overrides mode 'all'
    if selected_countries and mode == "all":
        mode = "selected_countries"

    source_countries = {
        c.lower() for c in extract_countries_list(str(df.iloc[source_index].get("country", "")))
    }
    target_set = {
        c.strip().lower() for c in (selected_countries or []) if c and c.strip()
    }

    allowed: List[int] = []
    for idx, val in enumerate(df["country"].astype(str).tolist()):
        cand_countries = {c.lower() for c in extract_countries_list(val)}
        if mode == "same_country":
            if source_countries and (cand_countries & source_countries):
                allowed.append(idx)
        elif mode == "selected_countries":
            if target_set and (cand_countries & target_set):
                allowed.append(idx)
        elif mode == "cross_country":
            if cand_countries and not (cand_countries & source_countries):
                allowed.append(idx)
        else:
            allowed.append(idx)

    return np.array(allowed, dtype=np.int64)

"""Multi-signal fuzzy matching using RapidFuzz (with stdlib difflib fallback)."""

from __future__ import annotations

from typing import List, Set, Tuple

try:
    from rapidfuzz import fuzz, process
    HAS_RAPIDFUZZ = True
except ImportError:  # pragma: no cover
    import difflib
    HAS_RAPIDFUZZ = False


def char_ngram_jaccard(a: str, b: str, n: int = 3) -> float:
    """Compute character n-gram Jaccard similarity between two normalized strings."""
    if not a or not b:
        return 0.0
    if len(a) < n or len(b) < n:
        return 1.0 if a == b else 0.0
    set_a: Set[str] = {a[i : i + n] for i in range(len(a) - n + 1)}
    set_b: Set[str] = {b[i : i + n] for i in range(len(b) - n + 1)}
    union = len(set_a | set_b)
    return (len(set_a & set_b) / union) if union else 0.0


def combined_string_similarity(query_norm: str, candidate_norm: str) -> float:
    """Compute blended similarity (0.0 to 1.0) combining edit, token, and n-gram signals."""
    if not query_norm or not candidate_norm:
        return 0.0
    if query_norm == candidate_norm:
        return 1.0

    ngram_sim = char_ngram_jaccard(query_norm, candidate_norm, n=3)

    if HAS_RAPIDFUZZ:
        ratio = fuzz.ratio(query_norm, candidate_norm) / 100.0
        token_sort = fuzz.token_sort_ratio(query_norm, candidate_norm) / 100.0
        wratio = fuzz.WRatio(query_norm, candidate_norm) / 100.0
        # Slight penalty for very different lengths to avoid over-scoring substrings
        len_ratio = min(len(query_norm), len(candidate_norm)) / max(len(query_norm), len(candidate_norm))
        blended = (
            0.35 * ratio
            + 0.25 * token_sort
            + 0.20 * wratio
            + 0.20 * ngram_sim
        )
        # Keep genuine prefix/short-typo matches strong while damping unrelated long titles
        return round(min(1.0, blended * (0.85 + 0.15 * len_ratio)), 4)

    seq_sim = difflib.SequenceMatcher(None, query_norm, candidate_norm).ratio()
    return round(0.75 * seq_sim + 0.25 * ngram_sim, 4)


def retrieve_fuzzy_candidates(
    query_norm: str,
    normalized_titles: List[str],
    limit: int = 25,
    score_cutoff: float = 45.0,
) -> List[Tuple[int, float]]:
    """Fast pre-retrieval of candidate indices before full multi-signal scoring."""
    if not query_norm or not normalized_titles:
        return []

    if HAS_RAPIDFUZZ:
        matches = process.extract(
            query_norm,
            normalized_titles,
            scorer=fuzz.WRatio,
            limit=limit,
            score_cutoff=score_cutoff,
        )
        return [(int(idx), float(score) / 100.0) for _, score, idx in matches]

    scored = [
        (idx, combined_string_similarity(query_norm, cand))
        for idx, cand in enumerate(normalized_titles)
    ]
    scored = [pair for pair in scored if pair[1] >= score_cutoff / 100.0]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:limit]

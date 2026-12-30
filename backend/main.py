"""FastAPI backend for the Content Recommendation System (CRS).

Serves the modular ML engine, fuzzy title resolution, country-wise catalogue
explorer, taste-aware ranking, side-by-side title comparison, and optional
cached external metadata / awards enrichment.
Run on port 4001:
    uvicorn backend.main:app --host 127.0.0.1 --port 4001
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from ml.awards_analysis.awards_analyzer import summarize_awards
from ml.awards_analysis.awards_fetcher import AwardsFetcher
from ml.config.ml_config import DEFAULT_RECOMMENDATION_CONFIG
from ml.external_metadata.source_manager import MetadataSourceManager
from ml.recommendation.content_recommender import ContentRecommender


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("backend.main")


class TasteProfileRequest(BaseModel):
    reference_title_ids: List[str] = Field(
        ...,
        min_length=1,
        max_length=25,
        description="List of Netflix show_ids or titles to aggregate into a taste profile.",
    )
    reference_weights: Optional[Dict[str, float]] = Field(
        default=None,
        description="Optional per-show_id importance weights.",
    )


class RecommendRequest(BaseModel):
    # Multi-title & mode fields (preferred)
    reference_title_ids: Optional[List[str]] = Field(
        default=None,
        max_length=25,
        description="All selected reference Netflix show_ids or titles.",
    )
    reference_weights: Optional[Dict[str, float]] = Field(
        default=None,
        description="Optional per-show_id importance weights (defaults to equal weighting).",
    )
    preference_mode: str = Field(
        default="title_based",
        description="Either 'title_based' or 'manual'.",
    )
    # Backward-compatible single-title fields
    title: Optional[str] = Field(default=None, description="Single title name (backward compat).")
    title_id: Optional[str] = Field(default=None, description="Single Netflix show_id (backward compat).")
    top_k: int = Field(
        default=DEFAULT_RECOMMENDATION_CONFIG.default_top_k,
        ge=DEFAULT_RECOMMENDATION_CONFIG.min_top_k,
        le=DEFAULT_RECOMMENDATION_CONFIG.max_top_k,
    )
    genre_filter: Optional[str] = Field(default=None)
    preferred_genres: Optional[List[str]] = Field(default=None)
    moods: Optional[List[str]] = Field(default=None)
    themes: Optional[List[str]] = Field(default=None)
    custom_theme: Optional[str] = Field(default=None)
    preferred_language: Optional[str] = Field(default=None)
    country_mode: str = Field(
        default="all",
        description="One of: all, same_country, selected_countries, cross_country",
    )
    countries: Optional[List[str]] = Field(default=None)
    content_type: Optional[str] = Field(default=None, description="Movie or TV Show")
    release_year_min: Optional[int] = Field(default=None, ge=1900, le=2030)
    release_year_max: Optional[int] = Field(default=None, ge=1900, le=2030)
    rating_filter: Optional[str] = Field(default=None)
    min_similarity: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    min_rating: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    ranking_strategy: str = Field(
        default="best_overall",
        description="One of: best_overall, highest_rated, most_popular, best_taste_match, balanced",
    )
    auto_correct: bool = Field(default=True)


class ResolveTitleRequest(BaseModel):
    query: str = Field(..., min_length=1)
    release_year: Optional[int] = Field(default=None, ge=1900, le=2030)
    content_type: Optional[str] = Field(default=None)
    max_candidates: int = Field(default=8, ge=1, le=20)


class CompareRequest(BaseModel):
    title_a: str = Field(..., min_length=1)
    title_b: str = Field(..., min_length=1)


recommender: Optional[ContentRecommender] = None
metadata_manager: Optional[MetadataSourceManager] = None
awards_fetcher: Optional[AwardsFetcher] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load precomputed ML artifacts once at startup."""
    global recommender, metadata_manager, awards_fetcher
    metadata_manager = MetadataSourceManager()
    awards_fetcher = AwardsFetcher()
    try:
        recommender = ContentRecommender.load_artifacts()
        logger.info("CRS ML engine loaded successfully.")
    except Exception as exc:
        logger.error("Failed to load ML artifacts: %s", exc)
        recommender = None
    yield
    recommender = None


app = FastAPI(
    title="Content Recommendation System (CRS) API",
    description=(
        "Content-based recommendation API with fuzzy title resolution, taste-aware "
        "ranking, country-wise catalogue exploration, explainability, and optional "
        "cached external metadata and awards enrichment."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4000", "http://127.0.0.1:4000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_engine() -> ContentRecommender:
    if recommender is None or not recommender.is_ready:
        raise HTTPException(
            status_code=503,
            detail=(
                "ML recommendation engine is unavailable. "
                "Build artifacts with `python -m ml.recommendation.content_recommender`."
            ),
        )
    return recommender


def _attach_cached_enrichment(rec: Dict[str, Any]) -> None:
    """Attach strictly cached external metadata (synopsis/cast/rating) without network calls."""
    if metadata_manager is None:
        return
    cached = metadata_manager.cache.get(rec["show_id"])
    if not cached:
        return
    if cached.get("verification_status") in {"verified", "unverified"}:
        rec["official_title"] = cached.get("official_title") or rec["title"]
        rec["synopsis"] = cached.get("overview") or None
        rec["lead_actors"] = cached.get("lead_actors") or []
        rec["lead_actresses"] = cached.get("lead_actresses") or []
        rec["music_composers"] = cached.get("music_composers") or []
        rec["external_source"] = cached.get("source")
        rec["verification_status"] = cached.get("verification_status")


@app.get("/")
def root() -> Dict[str, Any]:
    ready = recommender is not None and recommender.is_ready
    return {
        "project": "Content Recommendation System (CRS)",
        "approach": "Content-Based Filtering",
        "status": "ready" if ready else "artifacts_missing",
        "endpoints": [
            "/api/health",
            "/api/titles",
            "/api/search",
            "/api/title/suggestions",
            "/api/title/resolve",
            "/api/title/{title_id}",
            "/api/title/{title_id}/metadata",
            "/api/title/{title_id}/awards",
            "/api/taste-profile",
            "/api/recommend",
            "/api/compare",
            "/api/genres",
            "/api/countries",
            "/api/countries/stats",
            "/api/countries/titles",
            "/api/model/info",
            "/api/model/features",
        ],
    }


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    ready = recommender is not None and recommender.is_ready
    return {
        "status": "ok" if ready else "degraded",
        "ml_engine_ready": ready,
        "catalog_size": int(len(recommender.df)) if ready and recommender.df is not None else 0,
        "method": recommender.metadata.get("method") if ready else None,
        "total_features": (
            recommender.metadata.get("feature_summary", {}).get("total_features")
            if ready
            else 0
        ),
        "external_providers": {
            "tmdb_configured": bool(metadata_manager and metadata_manager.tmdb_fetcher.is_configured),
            "wikidata_available": True,
        },
    }


@app.get("/api/titles")
@app.get("/api/countries/titles")
def get_titles(
    search: Optional[str] = Query(default=None),
    type: Optional[str] = Query(default=None),
    country: Optional[str] = Query(default=None),
    genre: Optional[str] = Query(default=None),
    release_year: Optional[int] = Query(default=None, ge=1900, le=2030),
    sort: str = Query(default="title_asc", description="title_asc, title_desc, year_desc, year_asc"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
) -> Dict[str, Any]:
    engine = _get_engine()
    return engine.list_titles(
        search=search,
        content_type=type,
        country=country,
        genre=genre,
        release_year=release_year,
        sort=sort,
        page=page,
        page_size=page_size,
    )


@app.get("/api/search")
@app.get("/api/title/suggestions")
def search_titles(
    q: str = Query(..., min_length=1),
    limit: int = Query(default=15, ge=1, le=50),
    type: Optional[str] = Query(default=None),
) -> List[Dict[str, Any]]:
    engine = _get_engine()
    return engine.search(query=q, limit=limit, content_type=type)


@app.get("/api/title/resolve")
def resolve_title_get(
    q: str = Query(..., min_length=1),
    release_year: Optional[int] = Query(default=None, ge=1900, le=2030),
    content_type: Optional[str] = Query(default=None),
    max_candidates: int = Query(default=8, ge=1, le=20),
) -> Dict[str, Any]:
    engine = _get_engine()
    return engine.resolve_title(
        query=q,
        release_year=release_year,
        content_type=content_type,
        max_candidates=max_candidates,
    )


@app.post("/api/title/resolve")
def resolve_title(payload: ResolveTitleRequest) -> Dict[str, Any]:
    engine = _get_engine()
    return engine.resolve_title(
        query=payload.query,
        release_year=payload.release_year,
        content_type=payload.content_type,
        max_candidates=payload.max_candidates,
    )


@app.get("/api/title/{title_id}")
def get_title_detail(title_id: str) -> Dict[str, Any]:
    engine = _get_engine()
    record = engine.get_title_details(title_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Title '{title_id}' was not found.")
    return record


@app.get("/api/title/{title_id}/metadata")
def get_title_metadata(
    title_id: str,
    live: bool = Query(default=False, description="Allow live external API fetch if not cached."),
) -> Dict[str, Any]:
    engine = _get_engine()
    record = engine.get_title_details(title_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Title '{title_id}' was not found.")
    assert metadata_manager is not None
    return metadata_manager.get_metadata(
        show_id=record["show_id"],
        title=record["title"],
        release_year=record["release_year"],
        content_type=record["type"],
        allow_live_fetch=live,
    )


@app.get("/api/title/{title_id}/awards")
def get_title_awards(
    title_id: str,
    live: bool = Query(default=False, description="Allow live Wikidata awards fetch if not cached."),
) -> Dict[str, Any]:
    engine = _get_engine()
    record = engine.get_title_details(title_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Title '{title_id}' was not found.")
    assert metadata_manager is not None and awards_fetcher is not None

    ext_meta = metadata_manager.get_metadata(
        show_id=record["show_id"],
        title=record["title"],
        release_year=record["release_year"],
        content_type=record["type"],
        allow_live_fetch=live,
    )
    ext_id = ext_meta.get("external_id") or ""
    qid = ext_id if ext_id.startswith("wikidata:") else None

    awards = awards_fetcher.fetch_for_title(
        show_id=record["show_id"],
        title=record["title"],
        wikidata_qid=qid,
        allow_live_fetch=live,
    )
    summary = summarize_awards(awards)
    summary["show_id"] = record["show_id"]
    summary["title"] = record["title"]
    summary["metadata_source"] = ext_meta.get("source")
    return summary


@app.post("/api/taste-profile")
def build_taste_profile(payload: TasteProfileRequest) -> Dict[str, Any]:
    """Aggregate multiple reference titles into a session-based content taste profile."""
    engine = _get_engine()
    try:
        return engine.build_taste_profile(
            reference_queries=payload.reference_title_ids,
            reference_weights=payload.reference_weights,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/recommend")
def generate_recommendations(payload: RecommendRequest) -> Dict[str, Any]:
    engine = _get_engine()
    mode = (payload.preference_mode or "title_based").strip().lower()

    if mode not in {"title_based", "manual"}:
        raise HTTPException(
            status_code=400,
            detail="preference_mode must be 'title_based' or 'manual'.",
        )

    # Combine explicit reference_title_ids or backward-compatible single title/title_id
    refs: List[str] = [r.strip() for r in (payload.reference_title_ids or []) if r and r.strip()]
    if not refs and mode == "title_based":
        single = (payload.title_id or payload.title or "").strip()
        if single:
            refs = [single]

    if mode == "title_based" and not refs:
        raise HTTPException(
            status_code=400,
            detail="Please provide at least one reference title in title_based mode.",
        )

    try:
        result = engine.recommend_from_profile(
            reference_title_ids=refs if mode == "title_based" else None,
            reference_weights=payload.reference_weights,
            preference_mode=mode,
            top_k=payload.top_k,
            genre_filter=payload.genre_filter,
            preferred_genres=payload.preferred_genres,
            moods=payload.moods,
            themes=payload.themes,
            custom_theme=payload.custom_theme,
            preferred_language=payload.preferred_language,
            country_mode=payload.country_mode,
            countries=payload.countries,
            content_type=payload.content_type,
            release_year_min=payload.release_year_min,
            release_year_max=payload.release_year_max,
            rating_filter=payload.rating_filter,
            min_similarity=payload.min_similarity,
            min_rating=payload.min_rating,
            ranking_strategy=payload.ranking_strategy,
        )
        for rec in result.get("recommendations", []):
            _attach_cached_enrichment(rec)
        return result
    except ValueError as exc:
        detail = str(exc)
        status_code = 409 if "ambiguous" in detail.lower() else 400
        raise HTTPException(status_code=status_code, detail=detail) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Error generating recommendations (mode='%s')", mode)
        raise HTTPException(status_code=500, detail="Unexpected error generating recommendations.") from exc


@app.post("/api/compare")
def compare_titles(payload: CompareRequest) -> Dict[str, Any]:
    engine = _get_engine()
    try:
        return engine.compare_titles(payload.title_a, payload.title_b)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/genres")
def get_genres() -> List[Dict[str, object]]:
    return _get_engine().get_genres()


@app.get("/api/countries")
def get_countries() -> List[Dict[str, Any]]:
    return _get_engine().get_countries()


@app.get("/api/countries/stats")
def get_country_stats(
    country: Optional[str] = Query(default=None),
    top_n: int = Query(default=15, ge=1, le=100),
) -> Dict[str, Any]:
    return _get_engine().get_country_stats(country=country, top_n=top_n)


@app.get("/api/model/info")
def get_model_info() -> Dict[str, Any]:
    engine = _get_engine()
    meta_cache_count = 0
    awards_cache_count = 0
    tmdb_configured = False
    if metadata_manager is not None:
        tmdb_configured = bool(metadata_manager.tmdb_fetcher.is_configured)
        meta_cache_count = len(list(metadata_manager.cache.cache_dir.glob("*.json")))
    if awards_fetcher is not None:
        awards_cache_count = len(list(awards_fetcher.cache.cache_dir.glob("*.json")))

    external_status = {
        "providers": [
            {
                "name": "TMDB API",
                "status": "API key configured (on-demand)" if tmdb_configured else "Not configured (optional env key)",
            },
            {
                "name": "Wikidata SPARQL",
                "status": "Integration available (on-demand, no key required)",
            },
        ],
        "cached_metadata_count": meta_cache_count,
        "cached_awards_count": awards_cache_count,
        "matching_policy": "Title, release year, and content type are validated together before marking a match verified.",
        "awards_policy": "Won, Nominated, Shortlisted, and Honorary outcomes are strictly distinguished and tied to the specific production.",
    }
    return engine.get_model_info(external_status=external_status)


@app.get("/api/model/features")
def get_model_features() -> Dict[str, Any]:
    return _get_engine().get_feature_config()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=4001, reload=False)

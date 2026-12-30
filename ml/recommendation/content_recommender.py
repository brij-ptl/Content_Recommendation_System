"""CRS 2.0 Content-Based Recommendation Engine for the Netflix catalog.

Handles:
- Fitting weighted multi-channel feature representations from preprocessed data.
- Saving/loading versioned artifacts strictly inside the requested `artifacts_dir`.
- Fuzzy title resolution, typo correction, and disambiguation (`TitleResolver`).
- Multi-facet filtering (country mode/list, genre, content type, release year, rating).
- Strict zero-similarity exclusion and deterministic ranking.
- Genuine per-channel cosine similarity breakdowns & side-by-side title comparison.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.sparse import csr_matrix, load_npz, save_npz

from ml.config.ml_config import (
    ARTIFACTS_BUNDLE_FILENAME,
    ARTIFACTS_DIR,
    DEFAULT_FEATURE_WEIGHTS,
    DEFAULT_RECOMMENDATION_CONFIG,
    DEFAULT_SIMILARITY_CONFIG,
    DEFAULT_VECTORIZER_CONFIG,
    FEATURE_MATRIX_FILENAME,
    FeatureWeightConfig,
    MODEL_VERSION,
    RecommendationConfig,
    SimilarityConfig,
    TITLE_INDEX_FILENAME,
    VectorizerConfig,
)
from ml.country_analysis.country_analyzer import (
    collect_available_countries,
    compute_country_stats,
    extract_countries_list,
)
from ml.country_analysis.country_recommender import filter_indices_by_country_mode
from ml.feature_engineering.category_features import extract_categories
from ml.feature_engineering.genre_features import extract_canonical_genres
from ml.preprocessing import run_preprocessing
from ml.recommendation.genre_recommender import (
    collect_available_genres,
    filter_indices_by_genre,
    recommend_by_genre,
)
from ml.recommendation.recommendation_explainer import explain_recommendation
from ml.recommendation.taste_ranker import (
    build_manual_channel_tokens,
    compute_taste_match,
    rank_recommendations,
)
from ml.recommendation.title_recommender import (
    build_title_indices,
    rank_similar_titles,
    resolve_title_index,
    search_titles,
)
from ml.similarity.cosine_similarity import compute_channel_similarities, compute_item_similarities
from ml.title_matching.title_resolver import TitleResolver
from ml.vectorization.feature_encoder import VectorizerType, WeightedFeatureEncoder


logger = logging.getLogger(__name__)


def _serialize_record(row: pd.Series) -> Dict[str, Any]:
    """Convert a cleaned DataFrame row into a clean, JSON-serializable dict."""
    listed_in = str(row.get("listed_in", ""))
    country_raw = str(row.get("country", "Unknown"))
    director_raw = str(row.get("director", "Unknown"))
    directors_list = (
        []
        if director_raw.strip().lower() in {"unknown", "not given", ""}
        else [d.strip() for d in director_raw.split(",") if d.strip()]
    )
    era_raw = str(row.get("release_era", "")).strip()
    era_display = (
        "Classic (pre-1980)"
        if "classic" in era_raw.lower()
        else era_raw.replace("_", " ").replace("S", "s")
    )
    return {
        "show_id": str(row.get("show_id", "")),
        "netflix_id": str(row.get("show_id", "")),
        "title": str(row.get("title", "")),
        "official_title": str(row.get("title", "")),
        "type": str(row.get("type", "")),
        "director": director_raw,
        "directors": directors_list,
        "country": country_raw,
        "countries": extract_countries_list(country_raw),
        "date_added": str(row.get("date_added", "")),
        "release_year": int(row.get("release_year", 0)),
        "release_era": era_display,
        "rating": str(row.get("rating", "Unrated")),
        "duration": str(row.get("duration", "Unknown")),
        "listed_in": listed_in,
        "genres": extract_categories(listed_in),
        "canonical_genres": extract_canonical_genres(listed_in),
    }


class ContentRecommender:
    """Modular, artifact-backed CRS 2.0 content-based recommendation engine."""

    def __init__(
        self,
        weights: FeatureWeightConfig | Dict[str, float] = DEFAULT_FEATURE_WEIGHTS,
        vectorizer_type: VectorizerType = "tfidf",
        vectorizer_config: VectorizerConfig = DEFAULT_VECTORIZER_CONFIG,
        rec_config: RecommendationConfig = DEFAULT_RECOMMENDATION_CONFIG,
        sim_config: SimilarityConfig = DEFAULT_SIMILARITY_CONFIG,
    ) -> None:
        self.weights = weights
        self.vectorizer_type = vectorizer_type
        self.vectorizer_config = vectorizer_config
        self.rec_config = rec_config
        self.sim_config = sim_config

        self.df: Optional[pd.DataFrame] = None
        self.feature_matrix: Optional[csr_matrix] = None
        self.encoder: Optional[WeightedFeatureEncoder] = None
        self.title_resolver: Optional[TitleResolver] = None
        self.id_to_index: Dict[str, int] = {}
        self.title_to_indices: Dict[str, List[int]] = {}
        self.genres_cache: List[Dict[str, object]] = []
        self.countries_cache: List[Dict[str, Any]] = []
        self.channel_slices: Dict[str, Tuple[int, int]] = {}
        self.metadata: Dict[str, Any] = {}

    @property
    def is_ready(self) -> bool:
        return self.df is not None and self.feature_matrix is not None

    def fit(
        self,
        df: Optional[pd.DataFrame] = None,
        save_preprocessing: bool = True,
    ) -> "ContentRecommender":
        """Preprocess (if needed) and fit the weighted content feature representation."""
        start = time.perf_counter()
        if df is None:
            df, prep_report = run_preprocessing(save_outputs=save_preprocessing)
        else:
            prep_report = {"cleaned_record_count": int(len(df))}

        self.df = df.reset_index(drop=True)
        self.encoder = WeightedFeatureEncoder(
            weights=self.weights,
            vectorizer_type=self.vectorizer_type,
            vectorizer_config=self.vectorizer_config,
        )
        self.feature_matrix = self.encoder.fit_transform(self.df)
        self.channel_slices = dict(self.encoder.channel_slices)
        self.id_to_index, self.title_to_indices = build_title_indices(self.df)
        self.title_resolver = TitleResolver(self.df)
        self.genres_cache = collect_available_genres(self.df)
        self.countries_cache = collect_available_countries(self.df)

        elapsed = round(time.perf_counter() - start, 4)
        self.metadata = {
            "model_version": MODEL_VERSION,
            "sklearn_version": sklearn.__version__,
            "method": f"Weighted Multi-Channel {self.vectorizer_type.upper()} + Cosine Similarity",
            "vectorizer_type": self.vectorizer_type,
            "catalog_size": int(len(self.df)),
            "unique_countries": len(self.countries_cache),
            "unique_genres": len(self.genres_cache),
            "min_similarity_threshold": self.sim_config.min_similarity,
            "feature_summary": self.encoder.get_feature_summary(),
            "fit_time_seconds": elapsed,
            "preprocessing_summary": {
                "cleaned_record_count": prep_report.get("cleaned_record_count", len(self.df)),
            },
        }
        logger.info(
            "Fitted CRS %s ContentRecommender on %d titles (%d features) in %.3fs",
            MODEL_VERSION,
            len(self.df),
            self.feature_matrix.shape[1],
            elapsed,
        )
        return self

    def save_artifacts(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        """Persist fitted artifacts strictly inside `artifacts_dir`."""
        if not self.is_ready or self.encoder is None or self.df is None or self.feature_matrix is None:
            raise RuntimeError("Cannot save artifacts before fitting the recommender.")

        target_dir = Path(artifacts_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        matrix_path = target_dir / FEATURE_MATRIX_FILENAME
        index_path = target_dir / TITLE_INDEX_FILENAME
        bundle_path = target_dir / ARTIFACTS_BUNDLE_FILENAME

        save_npz(matrix_path, self.feature_matrix)
        joblib.dump(
            {
                "id_to_index": self.id_to_index,
                "title_to_indices": self.title_to_indices,
            },
            index_path,
        )

        keep_cols = [
            "show_id",
            "type",
            "title",
            "director",
            "country",
            "date_added",
            "release_year",
            "release_era",
            "rating",
            "duration",
            "listed_in",
        ]
        serving_df = self.df[[c for c in keep_cols if c in self.df.columns]].copy()

        joblib.dump(
            {
                "serving_df": serving_df,
                "encoder": self.encoder,
                "channel_slices": self.channel_slices,
                "genres_cache": self.genres_cache,
                "countries_cache": self.countries_cache,
                "metadata": self.metadata,
                "id_to_index": self.id_to_index,
                "title_to_indices": self.title_to_indices,
            },
            bundle_path,
            compress=3,
        )
        logger.info("Saved CRS %s recommender artifacts to %s", MODEL_VERSION, target_dir)

    @classmethod
    def load_artifacts(
        cls,
        artifacts_dir: Path = ARTIFACTS_DIR,
    ) -> "ContentRecommender":
        """Load and validate precomputed artifacts from `artifacts_dir` without retraining."""
        target_dir = Path(artifacts_dir)
        bundle_path = target_dir / ARTIFACTS_BUNDLE_FILENAME
        matrix_path = target_dir / FEATURE_MATRIX_FILENAME
        if not bundle_path.is_file() or not matrix_path.is_file():
            raise FileNotFoundError(
                f"ML artifacts not found in {target_dir}. "
                "Run `python -m ml.recommendation.content_recommender` to build artifacts first."
            )

        bundle = joblib.load(bundle_path)
        matrix = load_npz(matrix_path).tocsr()

        metadata = bundle.get("metadata", {})
        saved_sk = metadata.get("sklearn_version")
        if saved_sk and saved_sk != sklearn.__version__:
            logger.warning(
                "Artifact sklearn version (%s) differs from runtime (%s). "
                "Consider rebuilding artifacts for full compatibility.",
                saved_sk,
                sklearn.__version__,
            )

        serving_df = bundle["serving_df"]
        if matrix.shape[0] != len(serving_df):
            raise ValueError(
                f"Artifact mismatch: feature matrix has {matrix.shape[0]} rows "
                f"but serving dataframe has {len(serving_df)} rows."
            )

        instance = cls(vectorizer_type=metadata.get("vectorizer_type", "tfidf"))
        instance.df = serving_df
        instance.encoder = bundle["encoder"]
        instance.channel_slices = bundle.get("channel_slices") or getattr(instance.encoder, "channel_slices", {})
        instance.genres_cache = bundle.get("genres_cache") or collect_available_genres(serving_df)
        instance.countries_cache = bundle.get("countries_cache") or collect_available_countries(serving_df)
        instance.metadata = metadata
        instance.id_to_index = bundle["id_to_index"]
        instance.title_to_indices = bundle["title_to_indices"]
        instance.feature_matrix = matrix
        instance.title_resolver = TitleResolver(serving_df)
        logger.info(
            "Loaded CRS %s ContentRecommender (%d titles, %d features)",
            metadata.get("model_version", "1.0"),
            len(instance.df),
            matrix.shape[1],
        )
        return instance

    def _require_ready(self) -> tuple[pd.DataFrame, csr_matrix]:
        if self.df is None or self.feature_matrix is None:
            raise RuntimeError("Recommender is not initialized. Fit or load artifacts first.")
        return self.df, self.feature_matrix

    def get_genres(self) -> List[Dict[str, object]]:
        self._require_ready()
        return self.genres_cache

    def get_countries(self) -> List[Dict[str, Any]]:
        self._require_ready()
        return self.countries_cache

    def get_country_stats(self, country: Optional[str] = None, top_n: int = 15) -> Dict[str, Any]:
        df, _ = self._require_ready()
        return compute_country_stats(df, country=country, top_n=top_n)

    def get_model_info(
        self,
        external_status: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Return one complete, consolidated technical model payload (no secrets/paths)."""
        import json
        from ml.config.ml_config import (
            EVALUATION_REPORTS_DIR,
            PREPROCESSING_REPORT_PATH,
            DEFAULT_VECTORIZER_CONFIG,
        )
        from ml.feature_engineering.content_features import FEATURE_CHANNELS

        df, _ = self._require_ready()
        summary = self.metadata.get("feature_summary", {})
        weights = summary.get("weights", {})
        dims = summary.get("channel_dimensions", {})

        channel_purposes = {
            "genre": "Canonical cross-type genre themes extracted from listed_in (enables Movie ↔ TV Show matching).",
            "category": "Exact Netflix listed_in category tokens.",
            "director": "Tokenized director identities (excluding 'Not Given' / 'Unknown').",
            "country": "Normalized production countries (multi-country split; excluding unknown placeholders).",
            "rating": "Maturity rating plus audience tier (kids, family, teen, adult).",
            "release_era": "Release decade / era bucket (classic pre-1980 through 2020s).",
            "duration": "Comparable length buckets (movie minutes / TV seasons).",
            "content_type": "Content format indicator (Movie vs TV Show; low weight preserves cross-type discovery).",
        }

        feature_channels = [
            {
                "name": ch,
                "purpose": channel_purposes.get(ch, ""),
                "weight": float(weights.get(ch, 0.0)),
                "dimensions": int(dims.get(ch, 0)),
                "status": "Active" if float(weights.get(ch, 0.0)) > 0 else "Inactive",
            }
            for ch in FEATURE_CHANNELS
        ]

        # Read preprocessing report if available
        prep_report: Dict[str, Any] = {}
        if PREPROCESSING_REPORT_PATH.is_file():
            try:
                prep_report = json.loads(PREPROCESSING_REPORT_PATH.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                prep_report = {}

        # Read saved evaluation & ablation reports if available
        experiments: List[Dict[str, Any]] = []
        exp_path = EVALUATION_REPORTS_DIR / "crs2_experiments.json"
        if exp_path.is_file():
            try:
                experiments = json.loads(exp_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                experiments = []

        ablation: List[Dict[str, Any]] = []
        abl_path = EVALUATION_REPORTS_DIR / "feature_ablation.json"
        if abl_path.is_file():
            try:
                ablation = json.loads(abl_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                ablation = []

        # Compute actual catalog stats
        movies_count = int((df["type"].astype(str).str.lower() == "movie").sum())
        tv_count = int((df["type"].astype(str).str.lower() == "tv show").sum())
        valid_directors = int(
            df["director"]
            .astype(str)
            .str.strip()
            .str.lower()
            .loc[lambda s: ~s.isin({"unknown", "not given", ""})]
            .nunique()
        )
        year_min = int(df["release_year"].min()) if len(df) else 0
        year_max = int(df["release_year"].max()) if len(df) else 0

        vec_cfg = DEFAULT_VECTORIZER_CONFIG
        return {
            "identity": {
                "project_name": "Netflix Content Recommendation System",
                "model_name": "Weighted Multi-Channel Content-Based Recommender",
                "model_version": self.metadata.get("model_version", MODEL_VERSION),
                "paradigm": "Content-Based Filtering",
                "algorithm": self.metadata.get("method"),
                "vectorization": str(summary.get("vectorizer_type", self.vectorizer_type)).upper(),
                "similarity_metric": "Cosine Similarity",
                "artifact_status": "Loaded",
                "dataset_source": "Local Netflix Catalog CSV (Dataset.csv)",
                "sklearn_version": self.metadata.get("sklearn_version"),
            },
            # Top-level convenience fields kept for backward compatibility
            "model_version": self.metadata.get("model_version", MODEL_VERSION),
            "method": self.metadata.get("method"),
            "vectorizer_type": self.metadata.get("vectorizer_type"),
            "catalog_size": int(len(df)),
            "unique_genres": len(self.genres_cache),
            "unique_countries": len(self.countries_cache),
            "min_similarity_threshold": self.sim_config.min_similarity,
            "total_features": int(summary.get("total_features", 0)),
            "dataset": {
                "original_record_count": prep_report.get("original_record_count"),
                "processed_record_count": int(len(df)),
                "duplicates_removed": prep_report.get("total_duplicates_removed"),
                "movies_count": movies_count,
                "tv_shows_count": tv_count,
                "unique_countries": len(self.countries_cache),
                "unique_genres": len(self.genres_cache),
                "unique_directors": valid_directors,
                "release_year_range": {"min": year_min, "max": year_max},
                "total_feature_dimensions": int(summary.get("total_features", 0)),
                "columns_used": prep_report.get(
                    "columns_used_for_recommendation",
                    ["type", "listed_in", "director", "country", "rating", "release_year", "duration"],
                ),
                "columns_not_in_dataset": prep_report.get(
                    "columns_not_present_in_dataset",
                    ["cast", "description"],
                ),
                "missing_values_before": prep_report.get("missing_values_before", {}),
                "missing_values_after": prep_report.get("missing_values_after", {}),
            },
            "preprocessing": [
                "Whitespace cleaning and ASCII-friendly text normalization across metadata columns.",
                "Missing value handling detecting both true nulls and placeholder strings (e.g. 'Not Given') while preserving real titles such as 'Unknown' (s1468).",
                "Duplicate detection removing exact and content-duplicate records differing only by show_id.",
                "Multi-country splitting and normalization so co-productions are discoverable under every associated country.",
                "Exact category extraction plus canonical cross-type genre mapping (e.g. 'TV Dramas' and 'Dramas' → 'drama').",
                "Release-year validation and bucketing into cinematic/TV eras (classic pre-1980 through 2020s).",
                "Duration parsing into numeric value and unit ('min' / 'season') mapped into comparable buckets.",
            ],
            "feature_channels": feature_channels,
            "vectorization": {
                "vectorizer_type": str(summary.get("vectorizer_type", self.vectorizer_type)).upper(),
                "channel_ngram_range": list(vec_cfg.channel_ngram_range),
                "channel_min_df": vec_cfg.channel_min_df,
                "channel_max_df_high_cardinality": vec_cfg.channel_max_df_high_card,
                "channel_max_df_low_cardinality": vec_cfg.channel_max_df_low_card,
                "channel_stop_words": vec_cfg.channel_stop_words or "None (structured atomic tokens)",
                "tfidf_sublinear_tf": vec_cfg.tfidf_sublinear_tf,
                "tfidf_max_features": vec_cfg.tfidf_max_features,
                "sparse_matrix_format": "CSR (float32), independently L2-normalized per channel then globally L2-normalized",
                "total_features": int(summary.get("total_features", 0)),
            },
            "similarity": {
                "algorithm": "Cosine Similarity (sparse per-query matrix multiplication)",
                "min_similarity_threshold": self.sim_config.min_similarity,
                "zero_similarity_exclusion": True,
                "self_exclusion": True,
                "duplicate_prevention": True,
                "tie_breaking": "Deterministic descending score, ascending catalog index (numpy.lexsort).",
                "interpretation": (
                    "Cosine similarity ranges from 0.0 (no shared feature overlap) to 1.0 (identical feature vector). "
                    "It measures metadata alignment, NOT a probability of user preference."
                ),
            },
            "methodology": {
                "paradigm": "Content-Based Filtering",
                "pipeline_steps": [
                    "Netflix Dataset",
                    "Preprocessing",
                    "Feature Engineering",
                    "Vectorization",
                    "Weighted Feature Representation",
                    "Cosine Similarity",
                    "Candidate Filtering",
                    "Recommendation Ranking",
                    "Final Recommendations",
                ],
                "supported_filters": [
                    "Country mode (all / same country / selected country / cross-country)",
                    "Genre / category",
                    "Content type (Movie / TV Show)",
                    "Release year range",
                    "Maturity rating",
                ],
                "title_matching": "Normalized exact match → optional alias match → multi-signal RapidFuzz + character n-gram fuzzy matching with year validation and ambiguity detection.",
            },
            "evaluation": {
                "disclaimer": (
                    "Precision@K, Recall@K, and F1@K are metadata-based PROXY metrics "
                    "(canonical genre Jaccard ≥ 0.50 or shared director). They measure retrieval "
                    "coherence, NOT actual user satisfaction."
                ),
                "experiments": [
                    {
                        "experiment": r.get("experiment"),
                        "precision_at_k": r.get("precision_at_k"),
                        "recall_at_k": r.get("recall_at_k"),
                        "f1_at_k": r.get("f1_at_k"),
                        "intra_list_similarity": r.get("intra_list_similarity"),
                        "diversity": r.get("diversity"),
                        "catalog_coverage": r.get("catalog_coverage"),
                        "cross_type_rec_rate": r.get("cross_type_rec_rate"),
                        "avg_similarity": r.get("avg_recommendation_similarity"),
                        "eval_time_seconds": r.get("evaluation_time_seconds"),
                    }
                    for r in experiments
                ],
                "ablation": [
                    {
                        "experiment": r.get("experiment"),
                        "num_features": r.get("num_features"),
                        "precision_at_k": r.get("precision_at_k"),
                        "diversity": r.get("diversity"),
                        "catalog_coverage": r.get("catalog_coverage"),
                        "cross_type_rec_rate": r.get("cross_type_rec_rate"),
                    }
                    for r in ablation
                ],
            },
            "external_metadata": external_status or {
                "providers": [
                    {"name": "TMDB API", "status": "Not configured (optional env key)"},
                    {"name": "Wikidata SPARQL", "status": "Available on demand (no key required)"},
                ],
                "cached_metadata_count": 0,
                "cached_awards_count": 0,
                "matching_policy": "Title, release year, and content type are validated together before marking a match verified.",
                "awards_policy": "Won vs Nominated vs Shortlisted vs Honorary are strictly distinguished and tied to the specific production.",
            },
            "limitations": [
                "Original Netflix dataset lacks 'cast' and 'description' columns; core recommendations rely on structured metadata.",
                "External cast, crew, and awards enrichment depends on provider availability and caching.",
                "No user watch history, clicks, or ratings exist in the dataset (no collaborative filtering).",
                "Cosine similarity reflects metadata similarity and does not guarantee personal preference.",
                "External award coverage may be incomplete for regional or older titles.",
            ],
        }

    def get_feature_config(self) -> Dict[str, Any]:
        """Return active feature channels, dimensions, and weights."""
        self._require_ready()
        summary = self.metadata.get("feature_summary", {})
        return {
            "model_version": self.metadata.get("model_version", MODEL_VERSION),
            "vectorizer_type": summary.get("vectorizer_type", self.vectorizer_type),
            "weights": summary.get("weights", {}),
            "channel_dimensions": summary.get("channel_dimensions", {}),
            "total_features": summary.get("total_features", 0),
        }

    def resolve_title(
        self,
        query: str,
        release_year: Optional[int] = None,
        content_type: Optional[str] = None,
        max_candidates: int = 8,
    ) -> Dict[str, Any]:
        """Resolve an exact, misspelled, or ambiguous title against the Netflix catalog."""
        df, _ = self._require_ready()
        if self.title_resolver is None:
            self.title_resolver = TitleResolver(df)
        return self.title_resolver.resolve(
            raw_query=query,
            release_year=release_year,
            content_type=content_type,
            max_candidates=max_candidates,
        )

    def list_titles(
        self,
        search: Optional[str] = None,
        content_type: Optional[str] = None,
        country: Optional[str] = None,
        genre: Optional[str] = None,
        release_year: Optional[int] = None,
        sort: str = "title_asc",
        page: int = 1,
        page_size: int = 20,
    ) -> Dict[str, Any]:
        df, _ = self._require_ready()
        subset = df
        if content_type and content_type.strip().lower() in {"movie", "tv show"}:
            subset = subset[subset["type"].str.lower() == content_type.strip().lower()]
        if country and country.strip():
            target = country.strip().lower()
            mask = subset["country"].astype(str).apply(
                lambda v: any(c.lower() == target for c in extract_countries_list(v))
            )
            subset = subset[mask]
        if genre and genre.strip():
            g_target = genre.strip().lower()
            subset = subset[
                subset["listed_in"].astype(str).str.lower().str.contains(g_target, regex=False, na=False)
            ]
        if release_year is not None:
            subset = subset[subset["release_year"].astype(int) == int(release_year)]

        if search and search.strip():
            matched_idx = search_titles(search, subset, limit=len(subset))
            subset = df.iloc[matched_idx]

        sort_key = str(sort or "title_asc").strip().lower()
        if sort_key == "title_desc":
            subset = subset.sort_values(by="title", key=lambda s: s.str.lower(), ascending=False)
        elif sort_key == "year_desc":
            subset = subset.sort_values(by=["release_year", "title"], ascending=[False, True])
        elif sort_key == "year_asc":
            subset = subset.sort_values(by=["release_year", "title"], ascending=[True, True])
        elif not (search and search.strip()):
            subset = subset.sort_values(by="title", key=lambda s: s.str.lower(), ascending=True)

        total = int(len(subset))
        start = max(0, (page - 1) * page_size)
        end = start + page_size
        page_df = subset.iloc[start:end]

        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": max(1, (total + page_size - 1) // page_size),
            "items": [_serialize_record(row) for _, row in page_df.iterrows()],
        }

    def search(
        self,
        query: str,
        limit: int = 20,
        content_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        df, _ = self._require_ready()
        indices = search_titles(query, df, limit=limit, content_type=content_type)
        if len(indices) < min(limit, 5) and self.title_resolver is not None:
            resolved = self.title_resolver.resolve(query, content_type=content_type, max_candidates=limit)
            seen = set(indices)
            for cand in resolved["candidates"]:
                if cand["index"] not in seen:
                    indices.append(cand["index"])
                    seen.add(cand["index"])
                if len(indices) >= limit:
                    break
        return [_serialize_record(df.iloc[i]) for i in indices]

    def get_title_details(self, identifier: str) -> Optional[Dict[str, Any]]:
        df, _ = self._require_ready()
        idx = resolve_title_index(identifier, df, self.id_to_index, self.title_to_indices)
        if idx is None:
            return None
        return _serialize_record(df.iloc[idx])

    def _build_allowed_indices(
        self,
        df: pd.DataFrame,
        source_idx: int,
        genre_filter: Optional[str] = None,
        country_mode: str = "all",
        countries: Optional[List[str]] = None,
        content_type: Optional[str] = None,
        release_year_min: Optional[int] = None,
        release_year_max: Optional[int] = None,
        rating_filter: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """Intersect all active filter constraints into a single allowed index array."""
        mask = np.ones(len(df), dtype=bool)
        any_filter = False

        if genre_filter and genre_filter.strip():
            any_filter = True
            g_idx = filter_indices_by_genre(df, genre_filter)
            g_mask = np.zeros(len(df), dtype=bool)
            g_mask[g_idx] = True
            mask &= g_mask

        if (country_mode and country_mode.lower() != "all") or countries:
            any_filter = True
            c_idx = filter_indices_by_country_mode(
                df,
                source_index=source_idx,
                country_mode=country_mode,
                selected_countries=countries,
            )
            c_mask = np.zeros(len(df), dtype=bool)
            c_mask[c_idx] = True
            mask &= c_mask

        if content_type and content_type.strip().lower() in {"movie", "tv show"}:
            any_filter = True
            t_target = content_type.strip().lower()
            mask &= (df["type"].astype(str).str.lower() == t_target).to_numpy()

        if release_year_min is not None:
            any_filter = True
            mask &= (df["release_year"].astype(int) >= int(release_year_min)).to_numpy()

        if release_year_max is not None:
            any_filter = True
            mask &= (df["release_year"].astype(int) <= int(release_year_max)).to_numpy()

        if rating_filter and rating_filter.strip():
            any_filter = True
            r_target = rating_filter.strip().lower()
            mask &= (df["rating"].astype(str).str.lower() == r_target).to_numpy()

        if not any_filter:
            return None
        return np.flatnonzero(mask).astype(np.int64)

    def _resolve_reference_indices(
        self,
        reference_queries: List[str],
    ) -> List[int]:
        """Resolve and deduplicate a list of show_ids or titles into unique row indices."""
        df, _ = self._require_ready()
        resolved: List[int] = []
        seen: set[int] = set()
        for raw in reference_queries:
            q = str(raw or "").strip()
            if not q:
                continue
            idx = resolve_title_index(q, df, self.id_to_index, self.title_to_indices)
            if idx is None:
                res = self.resolve_title(q)
                if res["status"] in {"exact", "auto_corrected"} and res["resolved"] is not None:
                    idx = int(res["resolved"]["index"])
                elif res["status"] == "ambiguous":
                    raise ValueError(f"Ambiguous title '{q}'. Please select a specific title.")
            if idx is None:
                raise LookupError(f"Title or show_id '{q}' was not found in the Netflix catalog.")
            if idx not in seen:
                seen.add(idx)
                resolved.append(idx)
        return resolved

    def _aggregate_preference_vector(
        self,
        reference_indices: List[int],
        reference_weights: Optional[Dict[str, float]] = None,
    ) -> csr_matrix:
        """Combine multiple normalized title vectors into one L2-normalized preference vector."""
        from sklearn.preprocessing import normalize as sk_normalize

        df, matrix = self._require_ready()
        if not reference_indices:
            raise ValueError("At least one valid reference title is required.")

        weights: List[float] = []
        for idx in reference_indices:
            sid = str(df.iloc[idx]["show_id"])
            w = 1.0
            if reference_weights and sid in reference_weights:
                w = max(0.05, float(reference_weights[sid]))
            weights.append(w)

        total_w = float(sum(weights))
        if total_w <= 0.0:
            weights = [1.0] * len(reference_indices)
            total_w = float(len(reference_indices))

        agg = None
        for idx, w in zip(reference_indices, weights):
            vec = matrix[idx].multiply(w / total_w)
            agg = vec if agg is None else (agg + vec)

        assert agg is not None
        return sk_normalize(agg.tocsr(), norm="l2", axis=1).astype(np.float32)

    def _encode_manual_preference_vector(
        self,
        preferred_genres: Optional[List[str]] = None,
        moods: Optional[List[str]] = None,
        themes: Optional[List[str]] = None,
        preferred_language: Optional[str] = None,
        countries: Optional[List[str]] = None,
        content_type: Optional[str] = None,
    ) -> csr_matrix:
        """Encode manual user preferences into the same sparse vector space as the catalog."""
        from scipy.sparse import hstack as sp_hstack
        from sklearn.preprocessing import normalize as sk_normalize
        from ml.feature_engineering.content_features import FEATURE_CHANNELS

        if self.encoder is None:
            raise RuntimeError("Feature encoder is not available.")

        channel_docs = build_manual_channel_tokens(
            preferred_genres=preferred_genres,
            moods=moods,
            themes=themes,
            preferred_language=preferred_language,
            countries=countries,
            content_type=content_type,
        )

        blocks: List[csr_matrix] = []
        any_signal = False
        for ch in FEATURE_CHANNELS:
            vec = self.encoder.vectorizers.get(ch)
            width = self.encoder.channel_dims.get(ch, 0)
            if vec is None or width <= 0:
                continue
            doc = channel_docs.get(ch, "")
            if doc.strip():
                mat = vec.transform([doc])
                mat = sk_normalize(mat, norm="l2", axis=1, copy=False)
                if mat.nnz > 0:
                    any_signal = True
                w = float(self.encoder.weights.get(ch, 1.0))
                if w != 1.0:
                    mat = mat.multiply(w)
                blocks.append(mat.tocsr())
            else:
                blocks.append(csr_matrix((1, width), dtype=np.float32))

        if not any_signal or not blocks:
            raise ValueError(
                "Please select at least one genre, mood, theme, language, or country preference."
            )

        combined = sp_hstack(blocks, format="csr").astype(np.float32)
        return sk_normalize(combined, norm="l2", axis=1, copy=False).tocsr()

    def build_taste_profile(
        self,
        reference_queries: List[str],
        reference_weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Build a transparent, aggregated taste profile across ALL provided reference titles."""
        from collections import Counter

        df, _ = self._require_ready()
        indices = self._resolve_reference_indices(reference_queries)
        if not indices:
            raise ValueError("Please add at least one valid reference title.")

        genre_counts: Counter[str] = Counter()
        category_counts: Counter[str] = Counter()
        country_counts: Counter[str] = Counter()
        director_counts: Counter[str] = Counter()
        type_counts: Counter[str] = Counter()
        era_counts: Counter[str] = Counter()
        titles_info: List[Dict[str, Any]] = []

        for idx in indices:
            rec = _serialize_record(df.iloc[idx])
            titles_info.append(rec)
            for g in rec["canonical_genres"]:
                genre_counts[g.replace("_", " ").title()] += 1
            for cat in rec["genres"]:
                category_counts[cat] += 1
            for c in rec["countries"]:
                country_counts[c] += 1
            for d in rec["directors"]:
                director_counts[d] += 1
            type_counts[rec["type"]] += 1
            if rec["release_era"]:
                era_counts[rec["release_era"]] += 1

        # Infer recurring mood tags strictly from recurring canonical genres
        from ml.recommendation.taste_ranker import MOOD_GENRE_MAP
        canon_set = {g.lower().replace(" ", "_") for g in genre_counts.keys()}
        inferred_moods = [
            mood.title()
            for mood, mapped in MOOD_GENRE_MAP.items()
            if len(canon_set & mapped) >= 2
        ][:5]

        return {
            "reference_count": len(titles_info),
            "reference_titles": titles_info,
            "top_genres": [{"name": k, "count": v} for k, v in genre_counts.most_common(6)],
            "top_categories": [{"name": k, "count": v} for k, v in category_counts.most_common(6)],
            "top_countries": [{"name": k, "count": v} for k, v in country_counts.most_common(4)],
            "top_directors": [{"name": k, "count": v} for k, v in director_counts.most_common(4)],
            "content_types": dict(type_counts),
            "common_eras": [{"name": k, "count": v} for k, v in era_counts.most_common(3)],
            "inferred_moods": inferred_moods,
            "note": (
                "This is a session-based content preference profile aggregated across your "
                "selected reference titles — not a long-term behavioural model."
            ),
        }

    def _compute_vector_channel_similarities(
        self,
        query_vector: csr_matrix,
        candidate_index: int,
    ) -> Dict[str, float]:
        """Compute independent cosine similarity per channel between any query vector and candidate."""
        _, matrix = self._require_ready()
        breakdown: Dict[str, float] = {}
        for channel, (start, end) in self.channel_slices.items():
            if end <= start:
                continue
            va = query_vector[0, start:end]
            vb = matrix[candidate_index, start:end]
            na = float(np.sqrt(va.multiply(va).sum()))
            nb = float(np.sqrt(vb.multiply(vb).sum()))
            if na == 0.0 or nb == 0.0:
                breakdown[channel] = 0.0
            else:
                dot = float(va.multiply(vb).sum())
                breakdown[channel] = round(max(0.0, min(1.0, dot / (na * nb))), 4)
        return breakdown

    def _build_profile_explanation(
        self,
        profile: Optional[Dict[str, Any]],
        candidate: Dict[str, Any],
        similarity_score: float,
        channel_sims: Dict[str, float],
        preference_mode: str,
    ) -> str:
        """Generate a factual explanation tied to the combined profile or manual preferences."""
        reasons: List[str] = []
        if profile is not None:
            prof_genres = {g["name"].lower() for g in profile.get("top_genres", [])}
            cand_genres = {g.replace("_", " ").lower() for g in candidate.get("canonical_genres", [])}
            shared_g = sorted(prof_genres & cand_genres)
            if shared_g:
                reasons.append(f"shares genres ({', '.join(g.title() for g in shared_g[:3])})")

            prof_cats = {c["name"].lower(): c["name"] for c in profile.get("top_categories", [])}
            cand_cats = {c.lower(): c for c in candidate.get("genres", [])}
            shared_c = [prof_cats[k] for k in sorted(set(prof_cats) & set(cand_cats))]
            if shared_c and not shared_g:
                reasons.append(f"shares categories ({', '.join(shared_c[:3])})")

            prof_dirs = {d["name"].lower(): d["name"] for d in profile.get("top_directors", [])}
            cand_dirs = {d.lower(): d for d in candidate.get("directors", [])}
            shared_d = [prof_dirs[k] for k in sorted(set(prof_dirs) & set(cand_dirs))]
            if shared_d:
                reasons.append(f"matches director ({', '.join(shared_d[:2])})")

            prof_ctry = {c["name"].lower(): c["name"] for c in profile.get("top_countries", [])}
            cand_ctry = {c.lower(): c for c in candidate.get("countries", [])}
            shared_ctry = [prof_ctry[k] for k in sorted(set(prof_ctry) & set(cand_ctry))]
            if shared_ctry:
                reasons.append(f"shares production country ({', '.join(shared_ctry[:2])})")

            count = profile.get("reference_count", 1)
            subject = f"your {count} selected titles" if count > 1 else "your selected title"
            if reasons:
                return f"Recommended because {subject} " + ", ".join(reasons[:3]) + " with this title."
            return f"Recommended based on overall similarity ({similarity_score:.2f}) to {subject}."

        # Manual mode explanation
        high_channels = [
            ch.replace("_", " ") for ch, val in channel_sims.items() if val >= 0.4
        ]
        if high_channels:
            return (
                "Recommended because this title matches your manual preferences in "
                + ", ".join(high_channels[:3])
                + "."
            )
        return f"Recommended based on alignment ({similarity_score:.2f}) with your manual preferences."

    def recommend_from_profile(
        self,
        reference_title_ids: Optional[List[str]] = None,
        reference_weights: Optional[Dict[str, float]] = None,
        preference_mode: str = "title_based",
        top_k: int = DEFAULT_RECOMMENDATION_CONFIG.default_top_k,
        genre_filter: Optional[str] = None,
        preferred_genres: Optional[List[str]] = None,
        moods: Optional[List[str]] = None,
        themes: Optional[List[str]] = None,
        custom_theme: Optional[str] = None,
        preferred_language: Optional[str] = None,
        country_mode: str = "all",
        countries: Optional[List[str]] = None,
        content_type: Optional[str] = None,
        release_year_min: Optional[int] = None,
        release_year_max: Optional[int] = None,
        rating_filter: Optional[str] = None,
        min_similarity: Optional[float] = None,
        min_rating: Optional[float] = None,
        ranking_strategy: str = "best_overall",
    ) -> Dict[str, Any]:
        """Generate recommendations from either a multi-title profile OR manual preferences."""
        from sklearn.metrics.pairwise import cosine_similarity as sk_cosine_similarity

        df, matrix = self._require_ready()
        t0 = time.perf_counter()
        mode = str(preference_mode or "title_based").strip().lower()
        if mode not in {"title_based", "manual"}:
            raise ValueError("preference_mode must be 'title_based' or 'manual'.")

        ref_indices: List[int] = []
        taste_profile: Optional[Dict[str, Any]] = None

        if mode == "title_based":
            queries = [q for q in (reference_title_ids or []) if q and str(q).strip()]
            if not queries:
                raise ValueError("Please add at least one movie or TV show reference title.")
            ref_indices = self._resolve_reference_indices(queries)
            if not ref_indices:
                raise ValueError("No valid reference titles could be resolved.")
            query_vector = self._aggregate_preference_vector(ref_indices, reference_weights)
            taste_profile = self.build_taste_profile(queries, reference_weights)
        else:
            query_vector = self._encode_manual_preference_vector(
                preferred_genres=preferred_genres,
                moods=moods,
                themes=themes,
                preferred_language=preferred_language,
                countries=countries,
                content_type=content_type,
            )

        scores = sk_cosine_similarity(query_vector, matrix, dense_output=True).ravel().astype(np.float32)

        # Strictly exclude ALL supplied reference titles!
        ref_set = set(ref_indices)
        for ridx in ref_set:
            scores[ridx] = -1.0

        # Build intersection of all filter constraints
        mask = np.ones(len(df), dtype=bool)
        if genre_filter and genre_filter.strip():
            g_idx = filter_indices_by_genre(df, genre_filter)
            g_mask = np.zeros(len(df), dtype=bool)
            g_mask[g_idx] = True
            mask &= g_mask

        if (country_mode and country_mode.lower() != "all") or countries:
            c_mode = country_mode.lower()
            if c_mode == "same_country" and ref_indices:
                ref_countries = {
                    c.lower()
                    for ridx in ref_indices
                    for c in extract_countries_list(str(df.iloc[ridx].get("country", "")))
                }
                c_mask = df["country"].astype(str).apply(
                    lambda v: bool(ref_countries & {c.lower() for c in extract_countries_list(v)})
                ).to_numpy()
                mask &= c_mask
            elif c_mode == "cross_country" and ref_indices:
                ref_countries = {
                    c.lower()
                    for ridx in ref_indices
                    for c in extract_countries_list(str(df.iloc[ridx].get("country", "")))
                }
                c_mask = df["country"].astype(str).apply(
                    lambda v: (
                        bool(extract_countries_list(v))
                        and not bool(ref_countries & {c.lower() for c in extract_countries_list(v)})
                    )
                ).to_numpy()
                mask &= c_mask
            elif countries:
                target_set = {c.strip().lower() for c in countries if c and c.strip()}
                c_mask = df["country"].astype(str).apply(
                    lambda v: bool(target_set & {c.lower() for c in extract_countries_list(v)})
                ).to_numpy()
                mask &= c_mask

        if content_type and content_type.strip().lower() in {"movie", "tv show"}:
            t_target = content_type.strip().lower()
            mask &= (df["type"].astype(str).str.lower() == t_target).to_numpy()

        if release_year_min is not None:
            mask &= (df["release_year"].astype(int) >= int(release_year_min)).to_numpy()

        if release_year_max is not None:
            mask &= (df["release_year"].astype(int) <= int(release_year_max)).to_numpy()

        if rating_filter and rating_filter.strip():
            r_target = rating_filter.strip().lower()
            mask &= (df["rating"].astype(str).str.lower() == r_target).to_numpy()

        scores[~mask] = -1.0

        k = max(self.rec_config.min_top_k, min(int(top_k), self.rec_config.max_top_k))
        effective_min_sim = max(
            self.sim_config.min_similarity,
            float(min_similarity) if min_similarity is not None else self.sim_config.min_similarity,
        )

        valid_idx = np.flatnonzero(scores >= effective_min_sim)
        pool_k = min(valid_idx.size, max(k * 4, 80)) if valid_idx.size else 0

        recommendations: List[Dict[str, Any]] = []
        if pool_k > 0:
            order = np.lexsort((valid_idx, -scores[valid_idx]))
            candidate_indices = valid_idx[order[:pool_k]]

            for idx in candidate_indices.tolist():
                if idx in ref_set:
                    continue
                sim_score = float(scores[idx])
                cand_dict = _serialize_record(df.iloc[idx])
                ch_sims = self._compute_vector_channel_similarities(query_vector, idx)
                explanation = self._build_profile_explanation(
                    profile=taste_profile,
                    candidate=cand_dict,
                    similarity_score=sim_score,
                    channel_sims=ch_sims,
                    preference_mode=mode,
                )
                taste_score, taste_reasons = compute_taste_match(
                    candidate=cand_dict,
                    preferred_genres=preferred_genres,
                    moods=moods,
                    themes=themes,
                    custom_theme=custom_theme,
                    preferred_language=preferred_language,
                )

                cand_dict["similarity_score"] = round(sim_score, 4)
                cand_dict["taste_match_score"] = taste_score
                cand_dict["taste_reasons"] = taste_reasons
                cand_dict["explanation"] = explanation
                cand_dict["channel_similarities"] = ch_sims
                cand_dict["audience_rating"] = None
                cand_dict["vote_count"] = None
                cand_dict["popularity"] = None
                cand_dict["synopsis"] = None
                cand_dict["rating_source"] = None
                recommendations.append(cand_dict)

            recommendations = rank_recommendations(recommendations, strategy=ranking_strategy)[:k]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        avg_sim = (
            round(float(np.mean([r["similarity_score"] for r in recommendations])), 4)
            if recommendations
            else 0.0
        )

        return {
            "preference_mode": mode,
            "reference_count": len(ref_indices),
            "selected_title": taste_profile["reference_titles"][0] if taste_profile else None,
            "taste_profile": taste_profile,
            "recommendations": recommendations,
            "method": self.metadata.get("method", "Weighted Multi-Channel TF-IDF + Cosine Similarity"),
            "similarity_metric": "Cosine Similarity",
            "ranking_strategy": ranking_strategy,
            "min_similarity_applied": effective_min_sim,
            "requested_count": k,
            "returned_count": len(recommendations),
            "average_similarity": avg_sim,
            "inference_time_ms": elapsed_ms,
        }

    def recommend(
        self,
        query: str,
        top_k: int = DEFAULT_RECOMMENDATION_CONFIG.default_top_k,
        genre_filter: Optional[str] = None,
        preferred_genres: Optional[List[str]] = None,
        moods: Optional[List[str]] = None,
        themes: Optional[List[str]] = None,
        custom_theme: Optional[str] = None,
        preferred_language: Optional[str] = None,
        country_mode: str = "all",
        countries: Optional[List[str]] = None,
        content_type: Optional[str] = None,
        release_year_min: Optional[int] = None,
        release_year_max: Optional[int] = None,
        rating_filter: Optional[str] = None,
        min_similarity: Optional[float] = None,
        min_rating: Optional[float] = None,
        ranking_strategy: str = "best_overall",
        auto_correct: bool = True,
    ) -> Dict[str, Any]:
        """Generate top-K explained recommendations with taste matching & transparent ranking."""
        df, matrix = self._require_ready()
        t0 = time.perf_counter()

        correction_info: Optional[Dict[str, Any]] = None
        source_idx = resolve_title_index(query, df, self.id_to_index, self.title_to_indices)

        if source_idx is None and auto_correct:
            res = self.resolve_title(query)
            if res["status"] in {"exact", "auto_corrected"} and res["resolved"] is not None:
                source_idx = int(res["resolved"]["index"])
                correction_info = {
                    "original_query": query,
                    "resolved_title": res["resolved"]["title"],
                    "resolved_year": res["resolved"]["release_year"],
                    "confidence": res["resolved"]["confidence"],
                    "message": res["message"],
                    "corrected": res["corrected"],
                }
            elif res["status"] == "ambiguous":
                raise ValueError(
                    f"Ambiguous title '{query}'. Please choose from matching candidates."
                )

        if source_idx is None:
            raise LookupError(f"Title or show_id '{query}' was not found in the Netflix catalog.")

        k = max(self.rec_config.min_top_k, min(int(top_k), self.rec_config.max_top_k))
        effective_min_sim = max(
            self.sim_config.min_similarity,
            float(min_similarity) if min_similarity is not None else self.sim_config.min_similarity,
        )

        # Hard genre_filter restricts pool when explicitly set; preferred_genres influence taste match & ranking
        allowed_indices = self._build_allowed_indices(
            df=df,
            source_idx=source_idx,
            genre_filter=genre_filter,
            country_mode=country_mode,
            countries=countries,
            content_type=content_type,
            release_year_min=release_year_min,
            release_year_max=release_year_max,
            rating_filter=rating_filter,
        )

        # Retrieve a slightly wider candidate pool when re-ranking by taste/rating/popularity
        pool_k = min(len(df) - 1, max(k * 4, 80)) if (
            preferred_genres or moods or themes or custom_theme or preferred_language or ranking_strategy != "best_overall"
        ) else k

        top_indices, top_scores = rank_similar_titles(
            feature_matrix=matrix,
            source_index=source_idx,
            top_k=pool_k,
            allowed_indices=allowed_indices,
            min_similarity=effective_min_sim,
        )

        source_dict = _serialize_record(df.iloc[source_idx])
        recommendations: List[Dict[str, Any]] = []
        for idx, score in zip(top_indices.tolist(), top_scores.tolist()):
            cand_dict = _serialize_record(df.iloc[idx])
            ch_sims = compute_channel_similarities(
                matrix, self.channel_slices, source_idx, idx
            )
            exp = explain_recommendation(source_dict, cand_dict, float(score), ch_sims)
            taste_score, taste_reasons = compute_taste_match(
                candidate=cand_dict,
                preferred_genres=preferred_genres,
                moods=moods,
                themes=themes,
                custom_theme=custom_theme,
                preferred_language=preferred_language,
            )

            cand_dict["similarity_score"] = round(float(score), 4)
            cand_dict["taste_match_score"] = taste_score
            cand_dict["taste_reasons"] = taste_reasons
            cand_dict["explanation"] = exp["explanation"]
            cand_dict["shared_features"] = exp["shared_features"]
            cand_dict["matching_features"] = exp["matching_features"]
            cand_dict["channel_similarities"] = exp["channel_similarities"]
            cand_dict["cross_type_match"] = exp["cross_type_match"]
            cand_dict["audience_rating"] = None
            cand_dict["vote_count"] = None
            cand_dict["popularity"] = None
            cand_dict["synopsis"] = None
            cand_dict["rating_source"] = None
            recommendations.append(cand_dict)

        recommendations = rank_recommendations(recommendations, strategy=ranking_strategy)[:k]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        avg_sim = (
            round(float(np.mean([r["similarity_score"] for r in recommendations])), 4)
            if recommendations
            else 0.0
        )

        return {
            "selected_title": source_dict,
            "correction": correction_info,
            "recommendations": recommendations,
            "method": self.metadata.get("method", "Weighted Multi-Channel TF-IDF + Cosine Similarity"),
            "similarity_metric": "Cosine Similarity",
            "ranking_strategy": ranking_strategy,
            "min_similarity_applied": effective_min_sim,
            "genre_filter": genre_filter.strip() if genre_filter and genre_filter.strip() else None,
            "country_mode": country_mode,
            "countries_filter": countries or [],
            "content_type_filter": content_type,
            "requested_count": k,
            "returned_count": len(recommendations),
            "average_similarity": avg_sim,
            "inference_time_ms": elapsed_ms,
        }

    def compare_titles(self, first_query: str, second_query: str) -> Dict[str, Any]:
        """Compare two catalog titles side-by-side with per-channel cosine similarities."""
        df, matrix = self._require_ready()

        def _find(q: str) -> int:
            idx = resolve_title_index(q, df, self.id_to_index, self.title_to_indices)
            if idx is None:
                res = self.resolve_title(q)
                if res["status"] in {"exact", "auto_corrected"} and res["resolved"]:
                    return int(res["resolved"]["index"])
                raise LookupError(f"Title '{q}' was not found in the Netflix catalog.")
            return idx

        idx_a = _find(first_query)
        idx_b = _find(second_query)

        row_a = _serialize_record(df.iloc[idx_a])
        row_b = _serialize_record(df.iloc[idx_b])

        overall_sim = float(compute_item_similarities(matrix, idx_a)[idx_b])
        ch_sims = compute_channel_similarities(matrix, self.channel_slices, idx_a, idx_b)
        exp = explain_recommendation(row_a, row_b, overall_sim, ch_sims)

        differences: List[str] = []
        if row_a["type"] != row_b["type"]:
            differences.append(f"Type: {row_a['type']} vs {row_b['type']}")
        if row_a["release_year"] != row_b["release_year"]:
            differences.append(f"Release Year: {row_a['release_year']} vs {row_b['release_year']}")
        if row_a["rating"] != row_b["rating"]:
            differences.append(f"Rating: {row_a['rating']} vs {row_b['rating']}")
        if set(row_a["countries"]) != set(row_b["countries"]):
            differences.append(
                f"Countries: {', '.join(row_a['countries']) or 'Unknown'} vs "
                f"{', '.join(row_b['countries']) or 'Unknown'}"
            )
        if set(row_a["genres"]) != set(row_b["genres"]):
            diff_a = sorted(set(row_a["genres"]) - set(row_b["genres"]))
            diff_b = sorted(set(row_b["genres"]) - set(row_a["genres"]))
            if diff_a or diff_b:
                differences.append(
                    f"Unique genres — {row_a['title']}: {', '.join(diff_a) or 'None'} | "
                    f"{row_b['title']}: {', '.join(diff_b) or 'None'}"
                )

        return {
            "title_a": row_a,
            "title_b": row_b,
            "overall_similarity": round(overall_sim, 4),
            "channel_similarities": ch_sims,
            "shared_features": exp["shared_features"],
            "matching_features": exp["matching_features"],
            "differences": differences,
            "summary": exp["explanation"],
        }

    def recommend_for_genre(self, genre: str, top_k: int = 10) -> List[Dict[str, Any]]:
        df, _ = self._require_ready()
        indices = recommend_by_genre(df, genre, top_k=top_k)
        return [_serialize_record(df.iloc[i]) for i in indices]


def build_and_save_default_artifacts() -> ContentRecommender:
    recommender = ContentRecommender(
        weights=DEFAULT_FEATURE_WEIGHTS,
        vectorizer_type="tfidf",
        vectorizer_config=DEFAULT_VECTORIZER_CONFIG,
    )
    recommender.fit(save_preprocessing=True)
    recommender.save_artifacts()
    return recommender


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    rec = build_and_save_default_artifacts()
    print("\nTypo check 'Strangr thing':", rec.resolve_title("Strangr thing")["message"])
    print("Typo check '3 idiot':", rec.resolve_title("3 idiot")["message"])
    sample = rec.recommend("Midnight Mass", top_k=3)
    print(f"\nTop 3 for '{sample['selected_title']['title']}':")
    for item in sample["recommendations"]:
        print(f"  - {item['title']} | sim={item['similarity_score']} | channels={item['channel_similarities']}")

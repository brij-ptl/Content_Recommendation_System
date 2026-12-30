"""Automated test suite for CRS 2.0 (ML, fuzzy matching, country, metadata, awards, API)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from ml.awards_analysis.awards_analyzer import summarize_awards
from ml.awards_analysis.awards_matcher import match_awards_to_production
from ml.awards_analysis.awards_normalizer import build_award_record
from ml.awards_analysis.awards_validator import filter_verified_awards
from ml.country_analysis.country_analyzer import extract_countries_list
from ml.external_metadata.metadata_validator import validate_external_match
from ml.external_metadata.source_manager import MetadataSourceManager
from ml.preprocessing import run_preprocessing
from ml.recommendation.content_recommender import ContentRecommender
from ml.similarity.cosine_similarity import compute_top_k_indices
from ml.title_matching.title_resolver import TitleResolver


@pytest.fixture(scope="module")
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"show_id": "t1", "type": "Movie", "title": "Interstellar", "release_year": 2014},
            {"show_id": "t2", "type": "Movie", "title": "The Dark Knight", "release_year": 2008},
            {"show_id": "t3", "type": "TV Show", "title": "Stranger Things", "release_year": 2016},
            {"show_id": "t4", "type": "TV Show", "title": "Breaking Bad", "release_year": 2013},
            {"show_id": "t5", "type": "Movie", "title": "3 Idiots", "release_year": 2009},
            {"show_id": "t6", "type": "Movie", "title": "Dune", "release_year": 1984},
            {"show_id": "t7", "type": "Movie", "title": "Dune", "release_year": 2021},
            {"show_id": "t8", "type": "Movie", "title": "Dune: Part Two", "release_year": 2024},
        ]
    )


def test_fuzzy_title_matching_corrections(sample_df: pd.DataFrame) -> None:
    resolver = TitleResolver(sample_df)

    res1 = resolver.resolve("Interstelar")
    assert res1["resolved"] is not None
    assert res1["resolved"]["title"] == "Interstellar"
    assert res1["corrected"] is True

    res2 = resolver.resolve("Dark knite")
    assert res2["resolved"] is not None
    assert res2["resolved"]["title"] == "The Dark Knight"

    res3 = resolver.resolve("Stranger thing")
    assert res3["resolved"] is not None
    assert res3["resolved"]["title"] == "Stranger Things"

    res4 = resolver.resolve("3 idiots")
    assert res4["status"] == "exact"
    assert res4["resolved"]["title"] == "3 Idiots"


def test_ambiguous_remakes_not_blindly_auto_selected(sample_df: pd.DataFrame) -> None:
    resolver = TitleResolver(sample_df)
    res = resolver.resolve("Dune")
    assert res["status"] == "ambiguous"
    assert res["resolved"] is None
    assert len(res["candidates"]) >= 2

    # Adding release year resolves disambiguation cleanly
    res_2021 = resolver.resolve("Dune (2021)")
    assert res_2021["resolved"] is not None
    assert res_2021["resolved"]["release_year"] == 2021


def test_zero_similarity_items_are_excluded() -> None:
    scores = np.array([1.0, 0.75, 0.0, 0.0, 0.12], dtype=np.float32)
    idx, vals = compute_top_k_indices(scores, exclude_index=0, top_k=5, min_similarity=0.0001)
    assert idx.tolist() == [1, 4]
    assert all(v > 0.0 for v in vals)


def test_multi_country_splitting() -> None:
    assert extract_countries_list("India, United Kingdom, Unknown") == ["India", "United Kingdom"]
    assert extract_countries_list("Not Given") == []


def test_external_metadata_validation_guards_remakes() -> None:
    conf_ok, status_ok = validate_external_match("Dune", 2021, "Movie", "Dune", 2021, "Movie")
    assert status_ok == "verified" and conf_ok >= 0.9

    conf_bad, status_bad = validate_external_match("Dune", 2021, "Movie", "Dune", 1984, "Movie")
    assert status_bad != "verified" and conf_bad < conf_ok


def test_metadata_manager_offline_fallback(tmp_path: Path) -> None:
    from ml.external_metadata.metadata_cache import MetadataCache

    mock_tmdb = MagicMock()
    mock_tmdb.is_configured = False
    mock_wiki = MagicMock()
    mock_wiki.fetch.return_value = None

    mgr = MetadataSourceManager(
        cache=MetadataCache(cache_dir=tmp_path, ttl_days=1),
        tmdb_fetcher=mock_tmdb,
        wikidata_fetcher=mock_wiki,
    )
    rec = mgr.get_metadata("s999", "Nonexistent Film", 2020, "Movie", allow_live_fetch=True)
    assert rec["verification_status"] == "unavailable"
    assert rec["lead_actors"] == []


def test_awards_validation_distinguishes_won_vs_nominated() -> None:
    won = build_award_record("Academy Award", 2020, "Best Picture", "Film A", "Film A", "Won", "AMPAS")
    nom = build_award_record("Golden Globe", 2020, "Best Score", "Composer", "Film A", "Nominated", "HFPA")
    other_film = build_award_record("BAFTA", 2018, "Best Actor", "Actor", "Other Film", "Won", "BAFTA")

    matched = match_awards_to_production([won, nom, other_film], "Film A")
    verified = filter_verified_awards(matched, expected_production="Film A")
    summary = summarize_awards(verified)

    assert summary["wins_count"] == 1
    assert summary["nominations_count"] == 1
    assert summary["total_records"] == 2

    empty_summary = summarize_awards([])
    assert empty_summary["has_verified_awards"] is False
    assert "No verified award information available" in empty_summary["message"]


def test_preprocessing_preserves_unknown_movie_title() -> None:
    df, report = run_preprocessing(save_outputs=False)
    assert report["cleaned_record_count"] == 8786
    row = df[df["show_id"] == "s1468"]
    assert len(row) == 1
    assert row.iloc[0]["title"] == "Unknown"


def test_save_and_load_artifacts_custom_dir(tmp_path: Path) -> None:
    df, _ = run_preprocessing(save_outputs=False)
    small_df = df.head(40).copy()
    rec = ContentRecommender()
    rec.fit(df=small_df, save_preprocessing=False)
    rec.save_artifacts(artifacts_dir=tmp_path)

    loaded = ContentRecommender.load_artifacts(artifacts_dir=tmp_path)
    assert loaded.is_ready
    assert len(loaded.df) == 40


def test_api_endpoints_end_to_end() -> None:
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/model/info").json()["model_version"] == "2.0.0"
        assert "genre" in client.get("/api/model/features").json()["weights"]
        assert len(client.get("/api/countries").json()) > 50
        assert client.get("/api/countries/stats?country=India").json()["selected_country"] == "India"

        # Fuzzy resolve
        res = client.post("/api/title/resolve", json={"query": "3 idiot"})
        assert res.status_code == 200
        assert res.json()["resolved"]["title"] == "3 Idiots"

        # Recommend with country filter + channel breakdown
        rec = client.post(
            "/api/recommend",
            json={"title": "3 Idiots", "top_k": 5, "country_mode": "same_country"},
        )
        assert rec.status_code == 200
        payload = rec.json()
        assert payload["returned_count"] == 5
        assert "genre" in payload["recommendations"][0]["channel_similarities"]
        assert all("India" in r["countries"] for r in payload["recommendations"])

        # Compare two titles
        cmp_res = client.post(
            "/api/compare",
            json={"title_a": "Midnight Mass", "title_b": "The Haunting of Hill House"},
        )
        assert cmp_res.status_code == 200
        assert cmp_res.json()["overall_similarity"] > 0.7

        # Metadata & awards graceful fallback
        meta = client.get("/api/title/s6/metadata")
        assert meta.status_code == 200
        awards = client.get("/api/title/s6/awards")
        assert awards.status_code == 200
        assert "has_verified_awards" in awards.json()

        # CORS check
        cors = client.get("/api/health", headers={"Origin": "http://localhost:4000"})
        assert cors.headers.get("access-control-allow-origin") == "http://localhost:4000"

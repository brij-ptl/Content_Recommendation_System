"""Automated tests for multi-title taste profiling, aggregation, and manual mode."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import app


def test_frontend_has_no_version_branding_or_top_nav_on_home() -> None:
    for fname in ("frontend/index.html", "frontend/style.css", "frontend/app.js"):
        text = Path(fname).read_text(encoding="utf-8")
        for forbidden in ("CRS 2.", "CRS 3.", "2.0.0", "2.1.0"):
            assert forbidden not in text, f"Found '{forbidden}' in {fname}"

    html = Path("frontend/index.html").read_text(encoding="utf-8")
    assert "Explore CRS" in html
    assert "Which movies or TV shows do you enjoy watching?" in html
    assert "Your Taste Profile" in html
    assert "Don't want to enter titles? Set your preferences manually." in html
    assert 'id="view-explore"' in html


def test_multi_title_profile_and_aggregation_exclude_all_refs() -> None:
    with TestClient(app) as client:
        # 1. Mixed Movies & TV Shows (5 reference titles, 10 requested recs)
        refs = ["s6", "s341", "s1115", "s3686", "s5941"]  # Midnight Mass, Inception, 3 Idiots, Stranger Things, Breaking Bad
        prof_res = client.post("/api/taste-profile", json={"reference_title_ids": refs})
        assert prof_res.status_code == 200
        prof = prof_res.json()
        assert prof["reference_count"] == 5
        assert len(prof["top_genres"]) > 0
        assert "Movie" in prof["content_types"] and "TV Show" in prof["content_types"]

        rec_res = client.post(
            "/api/recommend",
            json={
                "preference_mode": "title_based",
                "reference_title_ids": refs,
                "top_k": 10,
            },
        )
        assert rec_res.status_code == 200
        data = rec_res.json()
        assert data["reference_count"] == 5
        assert data["returned_count"] == 10
        returned_ids = {r["show_id"] for r in data["recommendations"]}
        # Every supplied reference title must be strictly excluded
        assert not (returned_ids & set(refs))
        # No duplicate recommendations
        assert len(returned_ids) == 10
        assert "your 5 selected titles" in data["recommendations"][0]["explanation"]


def test_repeated_reference_titles_deduplicated_and_do_not_skew_profile() -> None:
    with TestClient(app) as client:
        single = client.post("/api/taste-profile", json={"reference_title_ids": ["s6", "s1115"]}).json()
        dup = client.post("/api/taste-profile", json={"reference_title_ids": ["s6", "s6", "s6", "s1115"]}).json()
        assert dup["reference_count"] == single["reference_count"] == 2
        assert dup["top_genres"] == single["top_genres"]


def test_adding_reference_title_updates_profile() -> None:
    with TestClient(app) as client:
        p1 = client.post("/api/taste-profile", json={"reference_title_ids": ["s6"]}).json()
        p2 = client.post("/api/taste-profile", json={"reference_title_ids": ["s6", "s1115"]}).json()
        assert p2["reference_count"] == p1["reference_count"] + 1
        countries_p2 = {c["name"] for c in p2["top_countries"]}
        assert "India" in countries_p2 and "United States" in countries_p2


def test_ten_reference_titles_independent_of_top_k() -> None:
    with TestClient(app) as client:
        refs = ["s1", "s3", "s6", "s8", "s14", "s341", "s1115", "s3686", "s5941", "s5201"]
        rec_res = client.post(
            "/api/recommend",
            json={
                "preference_mode": "title_based",
                "reference_title_ids": refs,
                "top_k": 5,
            },
        )
        assert rec_res.status_code == 200
        data = rec_res.json()
        assert data["reference_count"] == 10
        assert data["returned_count"] == 5
        assert not ({r["show_id"] for r in data["recommendations"]} & set(refs))


def test_invalid_and_empty_reference_titles_return_errors() -> None:
    with TestClient(app) as client:
        empty = client.post(
            "/api/recommend",
            json={"preference_mode": "title_based", "reference_title_ids": [], "top_k": 5},
        )
        assert empty.status_code == 400

        invalid = client.post(
            "/api/recommend",
            json={"preference_mode": "title_based", "reference_title_ids": ["no-such-id-999"], "top_k": 5},
        )
        assert invalid.status_code == 404


def test_manual_mode_works_without_reference_titles() -> None:
    with TestClient(app) as client:
        res = client.post(
            "/api/recommend",
            json={
                "preference_mode": "manual",
                "preferred_genres": ["Dramas", "Thrillers"],
                "moods": ["Dark and mysterious", "Suspenseful"],
                "themes": ["Crime investigation"],
                "preferred_language": "Korean",
                "content_type": "TV Show",
                "top_k": 5,
                "ranking_strategy": "best_taste_match",
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["preference_mode"] == "manual"
        assert data["reference_count"] == 0
        assert data["returned_count"] == 5
        assert all(r["type"] == "TV Show" for r in data["recommendations"])
        assert all(r["taste_match_score"] is not None for r in data["recommendations"])

        # Empty manual preferences should fail cleanly with 400
        bad = client.post("/api/recommend", json={"preference_mode": "manual", "top_k": 5})
        assert bad.status_code == 400

# CRS 2.0 Project Audit Report

## 1. Existing Functionality (CRS 1.0)
- Complete modular ML pipeline under `ml/` (`config/`, `data_processing/`, `feature_engineering/`, `vectorization/`, `similarity/`, `recommendation/`, `experiments/`).
- Preserved raw `Dataset.csv` (8,790 rows × 10 columns; 8,786 unique titles after deduplication).
- FastAPI backend (`backend/main.py`, port `4001`) loading saved artifacts once at startup via lifespan.
- Minimal HTML/CSS/JS frontend (`frontend/index.html`, `style.css`, `app.js`, port `4000`).
- 5 evaluation experiments with JSON/CSV reports and comparison chart in `ml/evaluation_reports/`.

## 2. Identified Problems & Weaknesses to Fix in CRS 2.0
1. **Vectorizer config override issue:** `WeightedFeatureEncoder._create_vectorizer()` hardcoded `ngram_range=(1, 1)`, `min_df=1`, and `max_df` values instead of reading centralized per-channel settings from `ml/config/ml_config.py`.
2. **Zero-similarity candidates:** `compute_top_k_indices()` allowed `score >= 0.0` (including exact `0.0` scores) to enter top-K results when strict filters reduced the candidate pool.
3. **Inconsistent artifact directory handling:** `ContentRecommender.save_artifacts()` accepted `artifacts_dir: Path` as a parameter but saved files to global module constants (`FEATURE_MATRIX_PATH`, `ARTIFACTS_BUNDLE_PATH`, `TITLE_INDEX_PATH`) instead of respecting the passed directory.
4. **No fuzzy title matching / disambiguation:** Exact `show_id` or lowercase title match was required; typos like `"Strangr thing"` or `"Incepton"` returned `404`.
5. **No country-wise filtering, browsing, or analytics:** Multi-country entries (e.g., `"India, United Kingdom"`) were not indexed for country-specific filtering (`same_country`, `selected_country`, `cross_country`, `all`) or catalog statistics.
6. **Limited explainability:** Explanations listed overlapping tags but did not compute independent per-channel cosine similarities (`genre`, `category`, `director`, `country`, `rating`, `release_era`, `duration`, `content_type`).
7. **No title comparison endpoint or UI:** Users could not compare two catalog titles side-by-side.
8. **No external metadata / awards enrichment layer:** Original dataset lacks `cast`, `description`, `composer`, and `awards`.
9. **No automated test suite (`ml/tests/`):** Verification previously relied on an ad-hoc inline script.
10. **No artifact metadata validation / version tracking:** Missing `model_version` and `scikit-learn` version check on load.

## 3. Files Requiring Modification
- `ml/config/ml_config.py` — centralize vectorizer settings, min similarity threshold, model version, external metadata/matching configs.
- `ml/vectorization/feature_encoder.py` — respect centralized config; support per-channel matrix inspection & ablation.
- `ml/similarity/cosine_similarity.py` — enforce strict `min_similarity > 0.0` filtering; stable deterministic ranking.
- `ml/recommendation/recommendation_explainer.py` — compute genuine per-channel cosine similarity breakdown.
- `ml/recommendation/content_recommender.py` — fix `artifacts_dir` handling, add artifact version validation, multi-facet filters (country/year/type/genre/rating), title comparison, and `model_info`/`feature_config` helpers.
- `ml/evaluation.py` & `ml/experiments/` — add Novelty, Country-filtered quality, Feature Ablation (Exp E), Country-aware (Exp F), Cross-type (Exp G), and Vectorizer comparison (Exp H).
- `backend/main.py` & `backend/requirements.txt` — add CRS 2.0 endpoints, rate limiting helper, caching, pinned compatible dependencies.
- `frontend/index.html`, `style.css`, `app.js` — add fuzzy matching & disambiguation, multi-facet filters, expandable card sections, Country Explorer, Title Comparison, and Model Info views while keeping the minimal white / Times New Roman design.
- `README.md` — full CRS 2.0 documentation.

## 4. Newly Introduced Modules
- `ml/title_matching/`: `normalization.py`, `fuzzy_matching.py`, `alias_matching.py`, `title_resolver.py`, `matching_confidence.py`.
- `ml/external_metadata/`: `metadata_client.py`, `metadata_fetcher.py`, `metadata_normalizer.py`, `metadata_validator.py`, `metadata_cache.py`, `source_manager.py`.
- `ml/awards_analysis/`: `awards_fetcher.py`, `awards_normalizer.py`, `awards_matcher.py`, `awards_analyzer.py`, `awards_validator.py`.
- `ml/country_analysis/`: `country_analyzer.py`, `country_recommender.py`.
- `ml/tests/`: automated unit & API integration tests (external APIs mocked).
- `.gitignore` and `.env.example`.

## 5. Compatibility & Dataset Note
- `Dataset.csv` does **not** contain `Interstellar`, `The Dark Knight`, or `Dune` (it contains `Breaking Bad`, `Stranger Things`, `3 Idiots`, `Inception`, `Midnight Mass`, etc.). The title resolver accurately reports out-of-catalog titles with nearest catalog suggestions instead of fabricating matches.
- `Dataset.csv` is never modified or overwritten.

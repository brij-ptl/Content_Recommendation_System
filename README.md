# Netflix Content Recommendation System (CRS 2.0)

A modular, explainable, **content-based** machine learning recommendation system and metadata intelligence platform built on the existing Netflix catalog dataset, served via FastAPI (`:4001`) and a minimal vanilla HTML/CSS/JavaScript frontend (`:4000`).

> **Approach:** Content-based filtering (no user ratings or watch logs exist in the dataset). Core recommendation ranking is **100% independent** of external metadata availability.

---

## 1. System Architecture

```mermaid
flowchart TD
    A["Raw Dataset (Dataset.csv - Untouched)"] --> B["Preprocessing (ml/data_processing/)"]
    B --> C["Feature Engineering (ml/feature_engineering/)"]
    C --> D["Centralized Weighted Vectorization (ml/vectorization/)"]
    D --> E["Versioned Sparse Artifacts (ml/artifacts/)"]
    E --> F["Similarity & Channel Breakdown (ml/similarity/)"]
    U["User Input (incl. Typos)"] --> T["Fuzzy Title Resolver (ml/title_matching/)"]
    T --> G["Recommendation Engine & Country Filters (ml/recommendation/, ml/country_analysis/)"]
    F --> G
    G --> H["FastAPI Backend (:4001)"]
    M["External Metadata & Awards (Optional Cached: TMDB / Wikidata)"] --> H
    H --> I["Minimal HTML/CSS/JS Frontend (:4000)"]
```

## 2. What's New in CRS 2.0

1. **Bug fixes from repository audit** (see [project_audit_report.md](ml/evaluation_reports/project_audit_report.md)):
   - Centralized per-channel vectorizer config in `ml/config/ml_config.py` (removed hidden overrides in `WeightedFeatureEncoder`).
   - Enforced strict `min_similarity = 0.0001` filtering so zero-similarity items never pad recommendations.
   - Fixed `ContentRecommender.save_artifacts(artifacts_dir)` to honor custom directories.
   - Added `model_version` (`2.0.0`) and `scikit-learn` compatibility validation on artifact load.
2. **Intelligent Fuzzy Title Matching (`ml/title_matching/`):**
   - Multi-signal RapidFuzz + character n-gram Jaccard matching with optional `(YYYY)` year validation.
   - Auto-corrects confident typos (e.g., `"Interstelar"` → `"Interstellar"`, `"3 idiot"` → `"3 Idiots (2009)"`).
   - Surfaces disambiguation candidates for remakes/ambiguities (e.g., `"Dune"` 1984 vs 2021, `"Strangr thing"`).
   - Accurately reports out-of-catalog queries instead of fabricating matches.
3. **Country-Wise Recommendations & Analytics (`ml/country_analysis/`):**
   - Properly splits multi-country strings (e.g., `"India, United Kingdom"`).
   - Supports `all`, `same_country`, `selected_countries`, and `cross_country` modes plus country stats.
4. **Per-Channel Explainability & Title Comparison:**
   - Computes true, independent per-channel cosine similarities (`genre`, `category`, `director`, `country`, `rating`, `release_era`, `duration`, `content_type`).
   - Side-by-side comparison endpoint (`POST /api/compare`) and UI tab.
5. **External Metadata & Awards Intelligence (`ml/external_metadata/`, `ml/awards_analysis/`):**
   - Provider-agnostic architecture: disk JSON cache with TTL → optional `TMDB_API_KEY` → zero-key Wikidata SPARQL → honest offline fallback.
   - Validates matches on **title + year + type** together (never marks remakes or unverified records as verified).
   - Lead actor/actress lists populated strictly from explicit provider gender & top billing.
   - Awards strictly distinguish **Won** vs **Nominated** vs **Shortlisted** vs **Honorary** and are tied to the specific production.
6. **Automated Tests (`ml/tests/test_crs2.py`):** Full pytest coverage with mocked external APIs.

## 3. Dataset Description & Limitations

- **Source:** `Dataset.csv` (preserved untouched at project root).
- **Records:** 8,790 raw → **8,786 unique titles** (6,123 Movies, 2,663 TV Shows; 42 categories).
- **Columns:** `show_id`, `type`, `title`, `director`, `country`, `date_added`, `release_year`, `rating`, `duration`, `listed_in`.
- **Missing schema columns:** `cast` and `description` are absent from the raw CSV.
- **Hidden missing values:** 2,588 `"Not Given"` directors and 287 `"Not Given"` countries are excluded from similarity tokens.
- **Note:** `"Interstellar"`, `"The Dark Knight"`, and `"Dune"` are **not** in this Netflix CSV snapshot (`"Breaking Bad"`, `"Stranger Things"`, `"3 Idiots"`, `"Inception"`, `"Midnight Mass"` are included). The real movie titled `"Unknown"` (`s1468`) is preserved.

## 4. Evaluation Results (`K=10`, reproducible sample `n=200`)

> **Disclaimer:** `Precision@10`, `Recall@10`, and `F1@10` are metadata-based **proxy metrics** (canonical genre Jaccard ≥ 0.50 or shared director), not actual user satisfaction scores.

| Experiment | P@10 (Proxy) | Diversity (1-ILS) | Coverage | Cross-Type Rate |
|---|---:|---:|---:|---:|
| Exp 1: Baseline TF-IDF (Plain Text) | 0.8665 | 0.3298 | 0.1691 | 1.90% |
| Exp 2: Genre & Category Only | 1.0000 | 0.0119 | 0.1109 | 0.00% |
| Exp 3: Combined Unweighted Features | 0.9195 | 0.2113 | 0.1962 | 0.00% |
| **Exp 4: Weighted Features (TF-IDF)** | **0.9985** | **0.1578** | **0.1860** | **0.00%** |
| Exp F: Country-Aware (`country=3.0`) | 0.9805 | 0.1728 | 0.1925 | 0.70% |
| Exp G: Cross-Type (`type=0, genre=4`) | 0.9990 | 0.1310 | 0.1763 | 16.35% |
| Exp H: Weighted CountVectorizer | 1.0000 | 0.1589 | 0.1860 | 0.00% |

**Feature Ablation Insight (`ml/evaluation_reports/feature_ablation.csv`):**
- Dropping **`director`** shrinks features from `5,180` → `195` and drops diversity from `0.1578` → `0.0580`.
- Dropping **`category`** (leaving canonical `genre`) raises cross-type recommendations from `0.0%` → **`22.8%`** while preserving `P@10 = 0.9955`.

## 5. API Endpoints (`http://127.0.0.1:4001`)

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Backend, ML engine & external provider readiness |
| `GET` | `/api/titles` | Paginated titles (`search`, `type`, `country`) |
| `GET` | `/api/search` | Substring + fuzzy-assisted title search |
| `POST` | `/api/title/resolve` | Exact, fuzzy, and disambiguation resolver |
| `GET` | `/api/title/{title_id}` | Netflix catalog metadata |
| `GET` | `/api/title/{title_id}/metadata` | Cached (or `?live=true`) external cast/crew |
| `GET` | `/api/title/{title_id}/awards` | Verified production-specific awards & nominations |
| `POST` | `/api/recommend` | Top-K recommendations with multi-facet filters & channel breakdown |
| `POST` | `/api/compare` | Side-by-side comparison of two titles |
| `GET` | `/api/genres` | Dynamic genre/category list with counts |
| `GET` | `/api/countries` | Dynamic country list (multi-country split) |
| `GET` | `/api/countries/stats` | Country catalog stats (`?country=India`) |
| `GET` | `/api/model/info` | Model version, size, thresholds |
| `GET` | `/api/model/features` | Active feature channels, weights & dimensions |

## 6. Installation & Execution

```powershell
# Install pinned dependencies
pip install -r backend/requirements.txt

# Copy optional env template (leave TMDB_API_KEY blank for Wikidata/offline mode)
copy .env.example .env

# Build versioned ML artifacts
python -m ml.recommendation.content_recommender

# Run CRS 2.0 experiments & feature ablation
python -m ml.experiments.algorithm_comparison

# Run automated test suite
pytest ml/tests/test_crs2.py -v

# Start Backend (port 4001)
uvicorn backend.main:app --host 127.0.0.1 --port 4001

# Start Frontend (port 4000)
python -m http.server 4000 --directory frontend
```

Open **http://localhost:4000** in your browser.

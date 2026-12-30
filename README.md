# Content Recommendation System

An intelligent, content-based movie and TV show recommendation platform that analyses multiple reference titles, understands content preferences, and generates personalised recommendations using machine learning.

The system combines weighted feature engineering, cosine similarity, fuzzy title resolution, taste profiling, explainable recommendations, and country-wise content exploration in a modular architecture.

**Repository:** [brij-ptl/Content_Recommendation_System](https://github.com/brij-ptl/Content_Recommendation_System)

---

## Overview

The Content Recommendation System (CRS 2.0) is designed to identify similarities between movies and TV shows based on their available metadata.

Unlike a conventional single-title recommendation approach, CRS supports multiple reference titles. It aggregates information from all selected titles to construct a unified taste profile and recommends content based on the resulting preferences.

Users can also generate recommendations without providing reference titles by manually selecting their preferred genres, moods, themes, and language.

### Key Features

- **Multi-Title Recommendations:** Analyse multiple movies and TV shows simultaneously to understand a user's content preferences.
- **Taste Profile Generation:** Aggregate features from reference titles into a unified preference profile.
- **Content-Based Filtering:** Generate recommendations using weighted feature representations and cosine similarity.
- **Intelligent Title Matching:** Handle spelling mistakes, alternative title formats, ambiguous titles, and release-year disambiguation.
- **Manual Recommendation Mode:** Generate recommendations using manually selected genres, moods, themes, and language.
- **Explainable Recommendations:** Examine individual feature-channel contributions to recommendation similarity.
- **Country Explorer:** Explore catalogue statistics, content availability, and titles by production country.
- **Flexible Ranking:** Rank recommendations using overall relevance, taste match, balanced ranking, highest rating, or popularity.
- **Title Comparison:** Compare two titles using their metadata and feature-level similarity.
- **External Metadata Enrichment:** Retrieve optional cast, crew, and production information through TMDB and Wikidata integrations.
- **Awards Intelligence:** Retrieve and validate production-specific awards, nominations, and recognition.
- **Automated Testing:** Validate recommendation logic, title matching, metadata handling, and API functionality.

---

## System Architecture

```mermaid
flowchart TD
    A[Netflix Dataset] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Weighted Feature Encoding]
    D --> E[TF-IDF / Count Vectorization]
    E --> F[Feature Matrix]

    G[Multiple Reference Titles] --> H[Title Resolution]
    H --> I[Taste Profile Generation]
    I --> J[Recommendation Engine]

    K[Manual Preferences] --> J
    F --> J

    J --> L[Cosine Similarity]
    L --> M[Filtering and Ranking]
    M --> N[Recommendation Explanations]

    O[TMDB / Wikidata] --> P[Metadata Enrichment]
    Q[Awards Sources] --> R[Awards Validation]

    N --> S[FastAPI Backend]
    P --> S
    R --> S

    S --> T[Web Frontend]
```

---

## Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python, JavaScript |
| Machine Learning | Scikit-learn, NumPy, SciPy |
| Data Processing | Pandas |
| Vectorization | TF-IDF, CountVectorizer |
| Similarity | Cosine Similarity |
| Title Matching | RapidFuzz, Character N-gram Jaccard |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML5, CSS3, Vanilla JavaScript |
| API Validation | Pydantic |
| External Data | TMDB API, Wikidata SPARQL |
| Model Persistence | Joblib, SciPy Sparse Matrices |
| Testing | Pytest |

---

## Recommendation Methodology

### 1. Data Preprocessing

The raw catalogue is processed to handle missing values, normalize text, standardize metadata, and prepare structured information for feature extraction.

### 2. Feature Engineering

The system extracts multiple independent feature channels:

| Feature Channel | Purpose |
|---|---|
| Genre | Identifies shared content themes |
| Category | Captures Netflix catalogue categories |
| Director | Identifies common directors |
| Country | Captures production-country similarities |
| Rating | Represents content maturity classifications |
| Release Era | Groups content by release period |
| Duration | Represents movie duration or TV seasons |
| Content Type | Distinguishes movies from TV shows |

### 3. Weighted Feature Representation

Each feature channel is assigned a configurable importance weight before vectorization.

This allows the recommendation engine to prioritize meaningful content characteristics instead of treating every metadata field equally.

### 4. Similarity Calculation

The generated feature representations are compared using cosine similarity.

The recommendation engine ranks eligible titles based on their similarity to the user's taste profile and applies the requested filters and ranking strategy.

Zero-similarity recommendations are excluded.

### 5. Recommendation Explanation

The system provides feature-level similarity information to help explain why a particular title was recommended.

---

## Recommendation Modes

### Title-Based Mode

Users enter multiple movies or TV shows they enjoy.

The system:

1. Resolves all entered titles against the catalogue.
2. Identifies spelling corrections and ambiguous matches.
3. Extracts features from every selected title.
4. Aggregates the reference titles into a taste profile.
5. Generates and ranks recommendations.
6. Excludes the reference titles from the recommendation results.

### Manual Preference Mode

Users can generate recommendations without entering reference titles.

Available preference inputs include:

- Preferred genres
- Moods
- Story themes
- Custom themes and keywords
- Preferred language

The recommendation engine converts these selections into a preference representation and ranks matching catalogue titles.

---

## Dataset

The project uses a Netflix catalogue dataset containing movie and TV show metadata.

**Dataset statistics:**

| Metric | Value |
|---|---:|
| Original records | 8,790 |
| Unique titles after preprocessing | 8,786 |
| Movies | 6,123 |
| TV Shows | 2,663 |
| Catalogue categories | 42 |

**Available columns:**

`show_id`, `type`, `title`, `director`, `country`, `date_added`, `release_year`, `rating`, `duration`, `listed_in`.

**Dataset limitations:**

- The original dataset does not contain cast or description columns.
- Missing director and country values are excluded from corresponding similarity features.
- External metadata enrichment is kept separate from the core recommendation calculations.
- Recommendations are restricted to the available catalogue snapshot.

---

## Model Evaluation

The recommendation engine was evaluated using multiple feature representation and weighting experiments.

The following results represent the weighted TF-IDF configuration:

| Metric | Result |
|---|---:|
| Precision@10 (proxy) | 0.9985 |
| Diversity (1 - ILS) | 0.1578 |
| Catalogue Coverage | 0.1860 |
| Cross-Type Recommendation Rate | 0.00% |

**Evaluation note:** Precision, Recall and F1 measurements use metadata-based relevance proxies, including genre overlap and shared directors. They do not represent actual user satisfaction or real-world recommendation accuracy.

Additional experiments and feature ablation results are available in:

`ml/evaluation_reports/`

---

## Project Structure

```text
Content_Recommendation_System/
│
├── backend/
│   ├── main.py
│   └── requirements.txt
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
│
├── ml/
│   ├── artifacts/
│   ├── awards_analysis/
│   ├── config/
│   ├── country_analysis/
│   ├── data_processing/
│   ├── evaluation_reports/
│   ├── experiments/
│   ├── external_metadata/
│   ├── feature_engineering/
│   ├── recommendation/
│   ├── similarity/
│   ├── tests/
│   ├── title_matching/
│   ├── vectorization/
│   ├── evaluation.py
│   └── preprocessing.py
│
├── .env.example
├── .gitignore
├── Dataset.csv
├── LICENSE
└── README.md
```

---

## Installation and Setup

### Prerequisites

- Python 3.10 or higher
- pip
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/brij-ptl/Content_Recommendation_System.git

cd Content_Recommendation_System
```

### 2. Create a Virtual Environment

**Windows PowerShell:**

```powershell
python -m venv venv

.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r backend/requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file using the provided example:

```powershell
Copy-Item .env.example .env
```

External API credentials are optional.

- TMDB API key: Optional
- OMDb API key: Optional
- Wikidata integration: Available without an API key

The core recommendation engine does not require external API credentials.

### 5. Start the Backend

Open the first terminal:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 4001
```

Backend URL:

`http://127.0.0.1:4001`

API documentation:

`http://127.0.0.1:4001/docs`

### 6. Start the Frontend

Open a second terminal in the project root and activate the same virtual environment if necessary.

```bash
python -m http.server 4000 --directory frontend
```

Open the application:

`http://localhost:4000`

The backend and frontend must both be running for the complete application to function.

---

## Model Artifacts

Precomputed recommendation artifacts are stored in:

`ml/artifacts/`

These include:

- `recommender_artifacts.joblib`
- `feature_matrix.npz`
- `title_index.joblib`
- `cleaned_dataset.csv`

The recommendation engine loads these artifacts to avoid rebuilding the feature representation every time the application starts.

To regenerate the artifacts:

```bash
python -m ml.recommendation.content_recommender
```

---

## API Endpoints

The FastAPI backend exposes the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Check backend and model health |
| GET | `/api/titles` | Retrieve catalogue titles |
| GET | `/api/search` | Search titles |
| POST | `/api/title/resolve` | Resolve and validate title queries |
| GET | `/api/title/{title_id}` | Retrieve title details |
| GET | `/api/title/{title_id}/metadata` | Retrieve external metadata |
| GET | `/api/title/{title_id}/awards` | Retrieve awards information |
| POST | `/api/taste-profile` | Generate a multi-title taste profile |
| POST | `/api/recommend` | Generate recommendations |
| POST | `/api/compare` | Compare two titles |
| GET | `/api/genres` | Retrieve available genres |
| GET | `/api/countries` | Retrieve available countries |
| GET | `/api/countries/stats` | Retrieve country statistics |
| GET | `/api/model/info` | Retrieve model information |
| GET | `/api/model/features` | Retrieve feature configuration |

---

## Testing

Run the automated test suite from the project root:

```bash
pytest ml/tests/ -v
```

The tests cover:

- Fuzzy title matching and typo correction
- Ambiguous title resolution
- Zero-similarity filtering
- Multi-country processing
- External metadata validation
- Awards validation
- Artifact saving and loading
- API endpoint functionality
- Multi-title taste profile aggregation
- Manual recommendation mode

---

## Future Scope

Potential areas for further development include:

- Hybrid recommendation using collaborative and content-based filtering.
- User feedback and interaction-based preference learning.
- Improved semantic understanding of movie plots and descriptions.
- Personalised recommendation history and long-term user profiles.
- Expanded metadata sources and richer content attributes.
- Advanced recommendation evaluation using real user interactions.

---

## License

This project is distributed under the license available in the repository's `LICENSE` file.

---

**Content Recommendation System — CRS 2.0**

*Turning content preferences into intelligent recommendations.*
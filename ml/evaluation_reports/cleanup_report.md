# CRS Repository Cleanup Report

## 1. Deleted Files
| File | Reason |
|---|---|
| `ml/evaluation_reports/evaluation_summary.csv` | Superseded by expanded experiment report `crs2_experiments.csv` (Experiments A–H). |
| `ml/evaluation_reports/evaluation_summary.json` | Superseded by `crs2_experiments.json`. |
| `ml/evaluation_reports/experiment_comparison.png` | Superseded by `crs2_experiment_comparison.png`. |

## 2. Deleted Folders
None — all existing package directories serve an active modular responsibility.

## 3. Retained Important Files
- `Dataset.csv` (original raw dataset, untouched)
- `ml/artifacts/` (`cleaned_dataset.csv`, `feature_matrix.npz`, `recommender_artifacts.joblib`, `title_index.joblib`)
- `ml/config/ml_config.py`
- `ml/data_processing/`, `ml/feature_engineering/`, `ml/vectorization/`, `ml/similarity/`, `ml/recommendation/` (incl. `taste_ranker.py`)
- `ml/title_matching/`, `ml/external_metadata/`, `ml/awards_analysis/`, `ml/country_analysis/`
- `ml/experiments/` (reproducibility entry points)
- `ml/evaluation_reports/` (`crs2_experiments.*`, `feature_ablation.*`, `preprocessing_report.json`, `project_audit_report.md`)
- `ml/tests/test_crs2.py`
- `backend/main.py`, `backend/requirements.txt`
- `frontend/index.html`, `frontend/style.css`, `frontend/app.js`
- `README.md`, `.gitignore`, `.env.example`, `run.txt`

## 4. Dependencies Removed
None — all pinned packages in `backend/requirements.txt` are actively used by FastAPI, the ML pipeline, RapidFuzz title matching, optional external metadata HTTP requests, plotting, or automated tests.

## 5. Manual Review Notes
- `run.txt` was retained untouched since it may contain personal local launch notes.

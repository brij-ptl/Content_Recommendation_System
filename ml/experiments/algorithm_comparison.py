"""CRS 2.0 Experiment Suite (Experiments A through H) + Feature Ablation Study."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ml.config.ml_config import DEFAULT_FEATURE_WEIGHTS, EVALUATION_REPORTS_DIR
from ml.evaluation import evaluate_representation, save_evaluation_report
from ml.experiments.baseline_experiment import (
    run_baseline_tfidf_experiment,
    run_genre_only_experiment,
)
from ml.experiments.weighted_features import (
    run_combined_unweighted_experiment,
    run_weighted_features_experiment,
)
from ml.preprocessing import run_preprocessing
from ml.vectorization.feature_encoder import WeightedFeatureEncoder


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _run_weighted_variant(
    name: str,
    df: pd.DataFrame,
    weights: Dict[str, float],
    vectorizer_type: str = "tfidf",
    k: int = 10,
    sample_size: int = 200,
    config_note: str = "",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    encoder = WeightedFeatureEncoder(weights=weights, vectorizer_type=vectorizer_type)
    matrix = encoder.fit_transform(df)
    fit_time = round(time.perf_counter() - t0, 4)

    result = evaluate_representation(
        name=name,
        df=df,
        feature_matrix=matrix,
        k=k,
        sample_size=sample_size,
    )
    result["fit_time_seconds"] = fit_time
    result["configuration"] = config_note or str(weights)
    result["weights"] = weights
    return result


def run_ablation_study(
    df: pd.DataFrame,
    k: int = 10,
    sample_size: int = 200,
) -> List[Dict[str, Any]]:
    """Experiment E: Drop one feature channel at a time from the weighted model."""
    base_weights = DEFAULT_FEATURE_WEIGHTS.as_dict()
    results: List[Dict[str, Any]] = []
    for drop_channel in ("genre", "category", "director", "country", "rating", "release_era", "duration", "content_type"):
        ablated = dict(base_weights)
        ablated[drop_channel] = 0.0
        res = _run_weighted_variant(
            name=f"Ablation: -{drop_channel}",
            df=df,
            weights=ablated,
            k=k,
            sample_size=sample_size,
            config_note=f"Weighted TF-IDF without '{drop_channel}' channel",
        )
        results.append(res)
    return results


def generate_comparison_chart(results: List[Dict[str, Any]], filename: str = "crs2_experiment_comparison.png") -> None:
    EVALUATION_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    labels = [r["experiment"].replace(": ", "\n") for r in results]
    precision = [r["precision_at_k"] for r in results]
    diversity = [r["diversity"] for r in results]
    coverage = [r["catalog_coverage"] for r in results]

    x = range(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 5.8))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.bar([i - width for i in x], precision, width, label="Precision@10 (Proxy)", color="#111111")
    ax.bar(x, diversity, width, label="Diversity (1 - ILS)", color="#666666")
    ax.bar([i + width for i in x], coverage, width, label="Catalog Coverage", color="#d4d4d4", edgecolor="#222222")

    ax.set_ylabel("Score (0 to 1)", fontsize=10)
    ax.set_title("CRS 2.0 Experiments Comparison (K=10)", fontsize=12, fontweight="bold")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = EVALUATION_REPORTS_DIR / filename
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved comparison chart to %s", out_path)


def run_all_experiments(k: int = 10, sample_size: int = 200) -> List[Dict[str, Any]]:
    df, _ = run_preprocessing(save_outputs=True)
    base_w = DEFAULT_FEATURE_WEIGHTS.as_dict()

    country_heavy_w = dict(base_w, country=3.0)
    cross_type_w = dict(base_w, content_type=0.0, category=0.8, genre=4.0)

    main_results = [
        run_baseline_tfidf_experiment(df, k=k, sample_size=sample_size),
        run_genre_only_experiment(df, k=k, sample_size=sample_size),
        run_combined_unweighted_experiment(df, k=k, sample_size=sample_size),
        run_weighted_features_experiment(df, k=k, sample_size=sample_size),
        _run_weighted_variant(
            name="Exp F: Country-Aware (country=3.0)",
            df=df,
            weights=country_heavy_w,
            k=k,
            sample_size=sample_size,
            config_note="Boosted country weight (3.0) over default TF-IDF weights",
        ),
        _run_weighted_variant(
            name="Exp G: Cross-Type (type=0, genre=4)",
            df=df,
            weights=cross_type_w,
            k=k,
            sample_size=sample_size,
            config_note="Cross-type configuration removing content_type penalty and boosting canonical genre",
        ),
        _run_weighted_variant(
            name="Exp H: Weighted CountVectorizer",
            df=df,
            weights=base_w,
            vectorizer_type="count",
            k=k,
            sample_size=sample_size,
            config_note="Same tuned weights as Exp D using CountVectorizer",
        ),
    ]

    save_evaluation_report(main_results, filename="crs2_experiments.json")
    generate_comparison_chart(main_results)

    ablation_results = run_ablation_study(df, k=k, sample_size=sample_size)
    save_evaluation_report(ablation_results, filename="feature_ablation.json")
    return main_results


if __name__ == "__main__":
    summary = run_all_experiments(k=10, sample_size=200)
    print("\n=== CRS 2.0 MAIN EXPERIMENTS (K=10, n=200) ===")
    for row in summary:
        print(
            f"{row['experiment']:<38} | "
            f"P@10={row['precision_at_k']:.4f} | "
            f"Div={row['diversity']:.4f} | "
            f"Cov={row['catalog_coverage']:.4f} | "
            f"XType={row['cross_type_rec_rate']:.4f}"
        )
    print("\nSaved crs2_experiments.{json,csv}, feature_ablation.{json,csv}, and chart.")

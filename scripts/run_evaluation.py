"""Run the model evaluation protocol on one or all datasets.

Primary benchmarks are two public UCI datasets (downloaded on first use into
the gitignored ``data/raw/`` and checksum-verified). The synthetic dataset is
kept as a clearly labeled secondary example with its original three-model
comparison, so its published results stay reproducible.

Usage:
    python scripts/run_evaluation.py [--dataset all|credit_card|german_credit|synthetic]
                                     [--seed 42] [--samples 4000]
                                     [--output-root results]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mleval.data import Dataset, make_credit_dataset  # noqa: E402
from mleval.datasets import load_public_dataset  # noqa: E402
from mleval.experiment import ExperimentResult, run_experiment  # noqa: E402
from mleval.report import label, write_report  # noqa: E402

# Search budgets (randomized-search iterations per model, 5-fold CV each).
# Budgets shrink where an estimator is expensive at the dataset's scale;
# the budget used for every model is recorded in its report.
PUBLIC_BUDGETS = {
    "credit_card": {
        "logistic_regression": 8,
        "random_forest": 6,
        "gradient_boosting": 10,
        "svm": 8,   # linear SVM at this scale; see mleval.models
        "mlp": 5,
    },
    "german_credit": {
        "logistic_regression": 12,
        "random_forest": 12,
        "gradient_boosting": 12,
        "svm": 12,  # RBF SVM; only 750 training rows
        "mlp": 10,
    },
}
SYNTHETIC_MODELS = ["logistic_regression", "random_forest", "gradient_boosting"]


def run_one(
    key: str, dataset: Dataset, output_root: Path, seed: int
) -> ExperimentResult:
    started = time.time()
    if key == "synthetic":
        result = run_experiment(
            dataset, seed=seed, n_iter=12, models=SYNTHETIC_MODELS, verbose=True
        )
    else:
        result = run_experiment(
            dataset,
            seed=seed,
            search_budgets=PUBLIC_BUDGETS[key],
            clip_scaled=5.0, verbose=True,
        )
    paths = write_report(result, output_root / key)
    print(
        f"\n== {result.dataset_title} ==  "
        f"({result.n_samples:,} samples, {result.positive_label} rate "
        f"{result.positive_rate:.3f}, {time.time() - started:.0f}s)"
    )
    for model in result.models:
        lo, hi = model.confidence_intervals["roc_auc"]
        print(
            f"{label(model.name):22s} CV AUC {model.cv_roc_auc:.3f}  "
            f"holdout AUC {model.holdout_metrics['roc_auc']:.3f} ({lo:.3f}-{hi:.3f})  "
            f"PR-AUC {model.holdout_metrics['pr_auc']:.3f}  "
            f"F1 {model.holdout_metrics['f1']:.3f}  "
            f"Brier {model.holdout_metrics['brier']:.3f}  "
            f"ECE {model.calibration['ece']:.3f}"
        )
    print(f"Best model: {label(result.best_model)}")
    for name, path in paths.items():
        print(f"Wrote {name}: {path.relative_to(ROOT)}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["all", "credit_card", "german_credit", "synthetic"],
        default="all",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--samples", type=int, default=4000,
        help="synthetic dataset size (synthetic run only)",
    )
    parser.add_argument("--output-root", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    keys = (
        ["credit_card", "german_credit", "synthetic"]
        if args.dataset == "all"
        else [args.dataset]
    )
    for key in keys:
        if key == "synthetic":
            dataset = make_credit_dataset(n_samples=args.samples, seed=args.seed)
        else:
            dataset = load_public_dataset(key)
        run_one(key, dataset, args.output_root, args.seed)


if __name__ == "__main__":
    main()

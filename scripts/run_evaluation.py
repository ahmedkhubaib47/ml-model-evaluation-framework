"""Run the full model evaluation protocol and write the report.

Usage:
    python scripts/run_evaluation.py [--samples 4000] [--seed 42]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mleval.data import make_credit_dataset  # noqa: E402
from mleval.experiment import run_experiment  # noqa: E402
from mleval.report import write_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset = make_credit_dataset(n_samples=args.samples, seed=args.seed)
    result = run_experiment(dataset, seed=args.seed)
    paths = write_report(result, ROOT / "results")

    print(f"Samples {result.n_samples}, default rate {result.positive_rate:.3f}")
    for model in result.models:
        lo, hi = model.confidence_intervals["roc_auc"]
        print(
            f"{model.name:22s} CV AUC {model.cv_roc_auc:.3f}  "
            f"holdout AUC {model.holdout_metrics['roc_auc']:.3f} ({lo:.3f}-{hi:.3f})  "
            f"F1 {model.holdout_metrics['f1']:.3f}  Brier {model.holdout_metrics['brier']:.3f}"
        )
    print(f"Best model: {result.best_model}")
    for label, path in paths.items():
        print(f"Wrote {label}: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

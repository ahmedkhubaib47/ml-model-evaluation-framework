"""Automated evaluation report generation (Markdown, JSON, figures)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import RocCurveDisplay  # noqa: E402

from .experiment import ExperimentResult


def _format_params(params: dict) -> str:
    parts = []
    for key, value in sorted(params.items()):
        short = key.replace("model__", "")
        parts.append(f"{short}={value:.4g}" if isinstance(value, float) else f"{short}={value}")
    return ", ".join(parts)


def write_report(result: ExperimentResult, results_dir: str | Path) -> dict[str, Path]:
    """Write report.md, metrics.json, and figures; return their paths."""
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)

    metrics_payload = {
        "seed": result.seed,
        "n_samples": result.n_samples,
        "positive_rate": round(result.positive_rate, 4),
        "n_train": result.n_train,
        "n_holdout": result.n_holdout,
        "best_model": result.best_model,
        "environment": result.environment,
        "models": {
            model.name: {
                "best_params": model.best_params,
                "cv_roc_auc": round(model.cv_roc_auc, 4),
                "holdout_metrics": {k: round(v, 4) for k, v in model.holdout_metrics.items()},
                "confidence_intervals_95": {
                    k: [round(lo, 4), round(hi, 4)]
                    for k, (lo, hi) in model.confidence_intervals.items()
                },
                "calibration": {k: round(v, 4) for k, v in model.calibration.items()},
            }
            for model in result.models
        },
        "permutation_importance_best_model": result.importance.round(4).to_dict("records"),
    }
    metrics_path = out / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    roc_path = out / "roc_curves.png"
    fig, ax = plt.subplots(figsize=(6, 5))
    for model in result.models:
        RocCurveDisplay.from_predictions(
            result.y_holdout, model.holdout_probabilities, ax=ax, name=model.name
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set_title("Holdout ROC curves")
    fig.tight_layout()
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)

    calibration_path = out / "calibration.png"
    table = result.calibration_table
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(table["mean_predicted"], table["observed_rate"], marker="o", label=result.best_model)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1, label="perfect")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed default rate")
    ax.set_title(f"Calibration by decile — {result.best_model}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(calibration_path, dpi=150)
    plt.close(fig)

    importance_path = out / "permutation_importance.png"
    top = result.importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"])
    ax.set_xlabel("Decrease in holdout ROC-AUC when shuffled")
    ax.set_title(f"Permutation importance — {result.best_model}")
    fig.tight_layout()
    fig.savefig(importance_path, dpi=150)
    plt.close(fig)

    lines = [
        "# Model Evaluation Report",
        "",
        "Synthetic consumer credit data (documented data-generating process, "
        f"seed {result.seed}); no real customer records.",
        "",
        f"- Samples: {result.n_samples} (train {result.n_train}, holdout {result.n_holdout})",
        f"- Default rate: {result.positive_rate:.3f}",
        f"- Best holdout model by ROC-AUC: **{result.best_model}**",
        "",
        "## Holdout comparison (tuned by 5-fold CV on train only)",
        "",
        "| Model | CV AUC | Holdout AUC (95% CI) | PR-AUC | F1 | Brier | ECE |",
        "|---|---|---|---|---|---|---|",
    ]
    for model in result.models:
        lo, hi = model.confidence_intervals["roc_auc"]
        lines.append(
            f"| {model.name} | {model.cv_roc_auc:.3f} | "
            f"{model.holdout_metrics['roc_auc']:.3f} ({lo:.3f}–{hi:.3f}) | "
            f"{model.holdout_metrics['pr_auc']:.3f} | "
            f"{model.holdout_metrics['f1']:.3f} | "
            f"{model.holdout_metrics['brier']:.3f} | "
            f"{model.calibration['ece']:.3f} |"
        )
    lines += ["", "## Selected hyperparameters", ""]
    for model in result.models:
        lines.append(f"- **{model.name}**: {_format_params(model.best_params)}")
    lines += [
        "",
        f"## Permutation importance — {result.best_model} (top 10)",
        "",
        "| Feature | AUC decrease | Std |",
        "|---|---|---|",
    ]
    for row in result.importance.head(10).itertuples():
        lines.append(f"| {row.feature} | {row.importance_mean:.4f} | {row.importance_std:.4f} |")
    lines += [
        "",
        "## Figures",
        "",
        "- `roc_curves.png` — holdout ROC curves for all models",
        "- `calibration.png` — decile calibration for the best model",
        "- `permutation_importance.png` — feature importance for the best model",
        "",
        "## Environment",
        "",
    ]
    lines += [f"- {key}: {value}" for key, value in result.environment.items()]
    lines.append("")
    report_path = out / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "report": report_path,
        "metrics": metrics_path,
        "roc": roc_path,
        "calibration": calibration_path,
        "importance": importance_path,
    }

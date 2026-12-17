"""Automated evaluation report generation (Markdown, HTML, JSON, figures).

Every number in the generated report comes from the ``ExperimentResult``
produced by the run — nothing is hand-entered. Figures are SVG (checked to
stay well under 400 KB by downsampling curve points) and the HTML report is
self-contained: inline CSS and inline SVG, no external resources.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from .experiment import ExperimentResult, ModelResult

MODEL_LABELS = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
    "svm": "SVM",
    "mlp": "MLP",
}


def label(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def _format_params(params: dict) -> str:
    parts = []
    for key, value in sorted(params.items()):
        short = key.replace("model__", "")
        if isinstance(value, float):
            parts.append(f"{short}={value:.4g}")
        elif isinstance(value, list):
            parts.append(f"{short}={tuple(value)}")
        else:
            parts.append(f"{short}={value}")
    return ", ".join(parts)


def _downsample(x: np.ndarray, y: np.ndarray, max_points: int = 400):
    if len(x) <= max_points:
        return x, y
    idx = np.unique(np.linspace(0, len(x) - 1, max_points).astype(int))
    return x[idx], y[idx]


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _roc_figure(result: ExperimentResult, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for model in result.models:
        fpr, tpr, _ = roc_curve(result.y_holdout, model.holdout_probabilities)
        fpr, tpr = _downsample(fpr, tpr)
        ax.plot(
            fpr,
            tpr,
            linewidth=1.6,
            label=f"{label(model.name)} (AUC {model.holdout_metrics['roc_auc']:.3f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"Holdout ROC curves — {result.dataset_title}")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def _pr_figure(result: ExperimentResult, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for model in result.models:
        precision, recall, _ = precision_recall_curve(
            result.y_holdout, model.holdout_probabilities
        )
        recall, precision = _downsample(recall, precision)
        ax.plot(
            recall,
            precision,
            linewidth=1.6,
            label=f"{label(model.name)} (PR-AUC {model.holdout_metrics['pr_auc']:.3f})",
        )
    ax.axhline(
        result.holdout_positive_rate,
        linestyle="--",
        color="grey",
        linewidth=1,
        label=f"prevalence ({result.holdout_positive_rate:.3f})",
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Holdout precision-recall curves — {result.dataset_title}")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def _calibration_figure(result: ExperimentResult, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5))
    upper = 0.0
    for model in result.models:
        table = model.calibration_table
        upper = max(upper, float(table["mean_predicted"].max()))
        ax.plot(
            table["mean_predicted"],
            table["observed_rate"],
            marker="o",
            markersize=4,
            linewidth=1.4,
            label=(
                f"{label(model.name)} (Brier {model.calibration['brier']:.3f}, "
                f"ECE {model.calibration['ece']:.3f})"
            ),
        )
    limit = min(1.0, max(0.5, upper * 1.1))
    ax.plot([0, limit], [0, limit], linestyle="--", color="grey", linewidth=1,
            label="perfect calibration")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("Mean predicted probability (decile bins)")
    ax.set_ylabel(f"Observed {result.positive_label} rate")
    ax.set_title(f"Holdout calibration by decile — {result.dataset_title}")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def _importance_figure(result: ExperimentResult, path: Path) -> None:
    top = result.importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"])
    ax.set_xlabel("Decrease in holdout ROC-AUC when shuffled")
    ax.set_title(
        f"Permutation importance — {label(result.best_model)} "
        f"({result.dataset_title})"
    )
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def _fairness_figure(result: ExperimentResult, path: Path) -> None:
    groupings = list(result.fairness.items())
    fig, axes = plt.subplots(
        1, len(groupings), figsize=(6.5 * len(groupings), 4.8), squeeze=False
    )
    for ax, (grouping, table) in zip(axes[0], groupings):
        positions = np.arange(len(table))
        width = 0.38
        ax.bar(
            positions - width / 2,
            table["selection_rate"],
            width=width,
            label="selection rate",
        )
        ax.bar(positions + width / 2, table["tpr"], width=width, label="TPR")
        ax.set_xticks(positions)
        ax.set_xticklabels(
            [f"{g}\n(n={n})" for g, n in zip(table["group"], table["n"])],
            fontsize=7,
            rotation=20,
            ha="right",
        )
        ax.set_ylim(0, 1)
        ax.set_title(grouping.replace("_", " "), fontsize=10)
        ax.legend(fontsize=8)
    fig.suptitle(
        f"Fairness slices — {label(result.best_model)} at threshold "
        f"{result.threshold:g} ({result.dataset_title})"
    )
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Tables (shared by Markdown and HTML)
# ---------------------------------------------------------------------------

def _comparison_rows(result: ExperimentResult) -> tuple[list[str], list[list[str]]]:
    header = [
        "Model", "Search budget", "CV AUC (mean ± sd)",
        "Holdout AUC (95% CI)", "PR-AUC", "Accuracy", "F1",
        "Brier", "Log loss", "ECE",
    ]
    if any(m.cost_per_observation is not None for m in result.models):
        header.append("Cost / obs.")
    rows = []
    for model in result.models:
        lo, hi = model.confidence_intervals["roc_auc"]
        metrics = model.holdout_metrics
        row = [
            label(model.name),
            str(model.search_budget),
            f"{model.cv_roc_auc:.3f} ± {model.cv_roc_auc_std:.3f}",
            f"{metrics['roc_auc']:.3f} ({lo:.3f}–{hi:.3f})",
            f"{metrics['pr_auc']:.3f}",
            f"{metrics['accuracy']:.3f}",
            f"{metrics['f1']:.3f}",
            f"{metrics['brier']:.3f}",
            f"{metrics['log_loss']:.3f}",
            f"{model.calibration['ece']:.3f}",
        ]
        if any(m.cost_per_observation is not None for m in result.models):
            row.append(
                f"{model.cost_per_observation:.3f}"
                if model.cost_per_observation is not None
                else "—"
            )
        rows.append(row)
    return header, rows


def _paired_rows(result: ExperimentResult) -> tuple[list[str], list[list[str]]]:
    header = ["Comparison (A − B)", "AUC difference", "95% CI", "Share of resamples ≤ 0"]
    rows = []
    for comp in result.comparisons:
        rows.append(
            [
                f"{label(comp['model_a'])} − {label(comp['model_b'])}",
                f"{comp['difference']:+.3f}",
                f"[{comp['ci_lower']:+.3f}, {comp['ci_upper']:+.3f}]",
                f"{comp['share_diff_le_zero']:.3f}",
            ]
        )
    return header, rows


def _fairness_rows(table: pd.DataFrame) -> tuple[list[str], list[list[str]]]:
    header = [
        "Group", "n", "Prevalence", "AUC", "Selection rate", "TPR", "FPR",
        "Precision", "Mean predicted",
    ]
    rows = []
    for row in table.itertuples():
        def fmt(value: float) -> str:
            return "—" if pd.isna(value) else f"{value:.3f}"

        rows.append(
            [
                str(row.group), str(row.n), fmt(row.prevalence), fmt(row.roc_auc),
                fmt(row.selection_rate), fmt(row.tpr), fmt(row.fpr),
                fmt(row.precision), fmt(row.mean_predicted),
            ]
        )
    return header, rows


def _md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _html_table(header: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{html.escape(cell)}</th>" for cell in header)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------

def _payload(result: ExperimentResult) -> dict:
    def rounded(mapping: dict) -> dict:
        return {
            key: (round(value, 4) if isinstance(value, float) else value)
            for key, value in mapping.items()
        }

    return {
        "dataset": result.dataset_name,
        "dataset_title": result.dataset_title,
        "provenance": result.provenance,
        "source_url": result.source_url,
        "positive_label": result.positive_label,
        "seed": result.seed,
        "threshold": result.threshold,
        "n_samples": result.n_samples,
        "positive_rate": round(result.positive_rate, 4),
        "n_train": result.n_train,
        "n_holdout": result.n_holdout,
        "holdout_positive_rate": round(result.holdout_positive_rate, 4),
        "best_model": result.best_model,
        "environment": result.environment,
        "models": {
            model.name: {
                "best_params": model.best_params,
                "search_budget": model.search_budget,
                "cv_roc_auc": round(model.cv_roc_auc, 4),
                "cv_roc_auc_std": round(model.cv_roc_auc_std, 4),
                "holdout_metrics": rounded(model.holdout_metrics),
                "confidence_intervals_95": {
                    key: [round(lo, 4), round(hi, 4)]
                    for key, (lo, hi) in model.confidence_intervals.items()
                },
                "calibration": rounded(model.calibration),
                "calibration_table": model.calibration_table.round(4).to_dict(
                    "records"
                ),
                "cost_per_observation": (
                    round(model.cost_per_observation, 4)
                    if model.cost_per_observation is not None
                    else None
                ),
            }
            for model in result.models
        },
        "paired_bootstrap_auc_differences": [
            {key: (round(v, 4) if isinstance(v, float) else v) for key, v in c.items()}
            for c in result.comparisons
        ],
        "fairness_best_model": {
            grouping: {
                "table": table.round(4).to_dict("records"),
                "disparities": rounded(result.fairness_disparities[grouping]),
            }
            for grouping, table in result.fairness.items()
        },
        "permutation_importance_best_model": result.importance.round(4).to_dict(
            "records"
        ),
        "notes": result.notes,
    }


def _sections(result: ExperimentResult) -> list[tuple[str, list[str]]]:
    """(heading, markdown lines) for the narrative sections shared by formats."""
    sections: list[tuple[str, list[str]]] = []
    intro = [
        result.provenance,
        "",
        f"- Samples: {result.n_samples:,} (train {result.n_train:,}, "
        f"holdout {result.n_holdout:,}); {result.positive_label} rate "
        f"{result.positive_rate:.3f} overall, "
        f"{result.holdout_positive_rate:.3f} in holdout",
        f"- Seed: {result.seed}; stratified 75/25 split; tuning by 5-fold "
        "stratified CV on the training split only (ROC-AUC)",
        f"- Threshold for accuracy/F1/selection metrics: {result.threshold:g}",
        f"- Best holdout model by ROC-AUC: **{label(result.best_model)}** "
        "(selected on the holdout, so its holdout metrics are mildly "
        "optimistic; read CV scores and paired comparisons alongside)",
    ]
    if result.source_url:
        intro.append(f"- Source: {result.source_url}")
    sections.append(("Data and protocol", intro))

    header, rows = _comparison_rows(result)
    sections.append(
        ("Holdout comparison", _md_table(header, rows))
    )
    sections.append(
        (
            "Selected hyperparameters",
            [
                f"- **{label(m.name)}**: {_format_params(m.best_params)}"
                for m in result.models
            ],
        )
    )

    calibration_lines = [
        "Brier score and expected calibration error (ECE, decile bins) are in "
        "the comparison table; decile curves for every model are in "
        "`calibration_curves.svg`. Mean predicted probability vs observed "
        f"{result.positive_label} rate in the holdout:",
        "",
    ]
    calibration_lines += _md_table(
        ["Model", "Mean predicted", "Observed rate", "Brier", "ECE"],
        [
            [
                label(m.name),
                f"{m.calibration['mean_predicted']:.3f}",
                f"{m.calibration['observed_rate']:.3f}",
                f"{m.calibration['brier']:.3f}",
                f"{m.calibration['ece']:.3f}",
            ]
            for m in result.models
        ],
    )
    sections.append(("Calibration", calibration_lines))

    if result.comparisons:
        header, rows = _paired_rows(result)
        lines = [
            "Paired bootstrap (identical resamples scored by both models); "
            "an interval excluding zero is evidence of an AUC difference on "
            "this holdout. With several comparisons, read them as a set — "
            "some intervals can exclude zero by chance.",
            "",
        ] + _md_table(header, rows)
        sections.append(("Statistical comparison of models", lines))

    if result.fairness:
        lines = [
            f"Slices for **{label(result.best_model)}** at threshold "
            f"{result.threshold:g}. Selection rate is the share flagged as "
            f"{result.positive_label} (the adverse action). These are "
            "diagnostics on one holdout, not a fairness certification: small "
            "groups are imprecise, grouping attributes may be coarse, and "
            "excluding a sensitive attribute from the features does not "
            "remove correlated proxies.",
            "",
        ]
        for grouping, table in result.fairness.items():
            header, rows = _fairness_rows(table)
            disparity = result.fairness_disparities[grouping]
            lines += [f"### By {grouping.replace('_', ' ')}", ""]
            lines += _md_table(header, rows)
            lines += [
                "",
                f"Selection-rate gap {disparity['selection_rate_gap']:.3f} "
                f"(min/max ratio {disparity['selection_rate_ratio']:.3f}); "
                f"TPR gap {disparity['tpr_gap']:.3f}; "
                f"FPR gap {disparity['fpr_gap']:.3f}; "
                f"AUC gap {disparity['roc_auc_gap']:.3f}.",
                "",
            ]
        sections.append(("Fairness slices (best model)", lines))

    importance_lines = _md_table(
        ["Feature", "AUC decrease", "Std"],
        [
            [row.feature, f"{row.importance_mean:.4f}", f"{row.importance_std:.4f}"]
            for row in result.importance.head(12).itertuples()
        ],
    )
    sections.append(
        (
            f"Permutation importance — {label(result.best_model)} (top 12)",
            importance_lines,
        )
    )

    if result.notes:
        sections.append(
            ("Dataset-specific notes and limitations",
             [f"- {note}" for note in result.notes])
        )
    sections.append(
        ("Environment", [
            f"- {label}: {result.environment[key]}"
            for key, label in [
                ("python", "Python"), ("platform", "Platform"),
                ("numpy", "NumPy"), ("pandas", "pandas"), ("scipy", "SciPy"),
                ("scikit_learn", "scikit-learn"), ("matplotlib", "Matplotlib"),
            ]
            if key in result.environment
        ])
    )
    return sections


def _inline_svg(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"<\?xml[^>]*\?>", "", text)
    text = re.sub(r"<!DOCTYPE[^>]*>", "", text)
    return text.strip()


def write_report(result: ExperimentResult, results_dir: str | Path) -> dict[str, Path]:
    """Write report.md, report.html, metrics.json, and SVG figures."""
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    metrics_path = out / "metrics.json"
    metrics_path.write_text(
        json.dumps(_payload(result), indent=2), encoding="utf-8"
    )
    paths["metrics"] = metrics_path

    figure_builders = {
        "roc": ("roc_curves.svg", _roc_figure),
        "pr": ("pr_curves.svg", _pr_figure),
        "calibration": ("calibration_curves.svg", _calibration_figure),
        "importance": ("permutation_importance.svg", _importance_figure),
    }
    if result.fairness:
        figure_builders["fairness"] = ("fairness_slices.svg", _fairness_figure)
    for key, (filename, builder) in figure_builders.items():
        path = out / filename
        builder(result, path)
        paths[key] = path

    sections = _sections(result)
    figure_names = [filename for filename, _ in figure_builders.values()]

    md_lines = [f"# Model Evaluation Report — {result.dataset_title}", ""]
    for heading, lines in sections:
        md_lines += [f"## {heading}", ""] + lines + [""]
        if heading == "Holdout comparison":
            md_lines += ["Figures: " + ", ".join(f"`{n}`" for n in figure_names), ""]
    report_path = out / "report.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    paths["report"] = report_path

    # Self-contained HTML: render the same sections, converting the Markdown
    # tables we generated, and embed the SVG figures inline.
    html_parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        f"<title>Model Evaluation Report — {html.escape(result.dataset_title)}</title>",
        "<style>body{font-family:system-ui,sans-serif;max-width:1000px;"
        "margin:2rem auto;padding:0 1rem;line-height:1.5;color:#1a1a1a}"
        "table{border-collapse:collapse;margin:1rem 0;font-size:.9rem}"
        "th,td{border:1px solid #ccc;padding:.35rem .6rem;text-align:right}"
        "th:first-child,td:first-child{text-align:left}"
        "svg{max-width:100%;height:auto}figure{margin:1.5rem 0}</style>",
        "</head><body>",
        f"<h1>Model Evaluation Report — {html.escape(result.dataset_title)}</h1>",
    ]
    for heading, lines in sections:
        html_parts.append(f"<h2>{html.escape(heading)}</h2>")
        html_parts.append(_markdown_lines_to_html(lines))
        if heading == "Holdout comparison":
            for key in ("roc", "pr", "calibration"):
                html_parts.append(
                    f"<figure>{_inline_svg(paths[key])}</figure>"
                )
        if heading.startswith("Fairness") and "fairness" in paths:
            html_parts.append(f"<figure>{_inline_svg(paths['fairness'])}</figure>")
        if heading.startswith("Permutation importance"):
            html_parts.append(f"<figure>{_inline_svg(paths['importance'])}</figure>")
    html_parts.append("</body></html>")
    html_path = out / "report.html"
    html_path.write_text("\n".join(html_parts), encoding="utf-8")
    paths["html_report"] = html_path
    return paths


def _markdown_lines_to_html(lines: list[str]) -> str:
    """Convert the limited Markdown subset generated above to HTML."""
    parts: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("| "):
            table_lines = []
            while index < len(lines) and lines[index].startswith("|"):
                table_lines.append(lines[index])
                index += 1
            header = [c.strip() for c in table_lines[0].strip("|").split("|")]
            rows = [
                [c.strip() for c in row.strip("|").split("|")]
                for row in table_lines[2:]
            ]
            parts.append(_html_table(header, rows))
            continue
        if line.startswith("### "):
            parts.append(f"<h3>{html.escape(line[4:])}</h3>")
        elif line.startswith("- "):
            items = []
            while index < len(lines) and lines[index].startswith("- "):
                items.append(f"<li>{_inline_md(lines[index][2:])}</li>")
                index += 1
            parts.append("<ul>" + "".join(items) + "</ul>")
            continue
        elif line.strip():
            parts.append(f"<p>{_inline_md(line)}</p>")
        index += 1
    return "\n".join(parts)


def _inline_md(text: str) -> str:
    escaped = html.escape(text)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    return escaped

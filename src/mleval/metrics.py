"""Classification metrics with bootstrap confidence intervals.

Threshold-dependent metrics (accuracy, F1, ...) use a stated threshold,
0.5 by default. That threshold is a reporting convention, not a claim of
optimality: under asymmetric misclassification costs (e.g. German Credit's
documented 5:1 matrix) a lower threshold would typically be preferred, so
cost per observation at the reporting threshold is reported separately where
a cost matrix is known.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

DEFAULT_THRESHOLD = 0.5


def _metric_functions(threshold: float) -> dict:
    return {
        "roc_auc": lambda y, p: roc_auc_score(y, p),
        "pr_auc": lambda y, p: average_precision_score(y, p),
        "accuracy": lambda y, p: accuracy_score(y, p >= threshold),
        "balanced_accuracy": lambda y, p: balanced_accuracy_score(
            y, p >= threshold
        ),
        "precision": lambda y, p: precision_score(
            y, p >= threshold, zero_division=0
        ),
        "recall": lambda y, p: recall_score(y, p >= threshold, zero_division=0),
        "f1": lambda y, p: f1_score(y, p >= threshold, zero_division=0),
        "brier": lambda y, p: brier_score_loss(y, p),
        "log_loss": lambda y, p: log_loss(y, np.clip(p, 1e-9, 1 - 1e-9)),
    }


def classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, float]:
    """Point estimates for discrimination, classification, and scoring rules."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    return {
        name: float(fn(y_true, y_prob))
        for name, fn in _metric_functions(threshold).items()
    }


def cost_per_observation(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fn_cost: float,
    fp_cost: float,
    threshold: float = DEFAULT_THRESHOLD,
) -> float:
    """Mean misclassification cost under an asymmetric cost matrix."""
    y_true = np.asarray(y_true)
    predicted = np.asarray(y_prob, dtype=float) >= threshold
    false_negatives = int(((y_true == 1) & ~predicted).sum())
    false_positives = int(((y_true == 0) & predicted).sum())
    return float(
        (fn_cost * false_negatives + fp_cost * false_positives) / len(y_true)
    )


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_names: tuple[str, ...] = ("roc_auc", "f1", "brier"),
    n_bootstrap: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap CIs, resampling holdout observations."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    functions = _metric_functions(threshold)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    samples: dict[str, list[float]] = {name: [] for name in metric_names}
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        for name in metric_names:
            samples[name].append(float(functions[name](y_true[idx], y_prob[idx])))
    intervals: dict[str, tuple[float, float]] = {}
    for name, values in samples.items():
        lower, upper = np.quantile(values, [alpha / 2, 1 - alpha / 2])
        intervals[name] = (float(lower), float(upper))
    return intervals

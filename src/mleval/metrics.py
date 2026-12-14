"""Classification metrics with bootstrap confidence intervals."""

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

_METRICS = {
    "roc_auc": lambda y, p: roc_auc_score(y, p),
    "pr_auc": lambda y, p: average_precision_score(y, p),
    "accuracy": lambda y, p: accuracy_score(y, p >= 0.5),
    "balanced_accuracy": lambda y, p: balanced_accuracy_score(y, p >= 0.5),
    "precision": lambda y, p: precision_score(y, p >= 0.5, zero_division=0),
    "recall": lambda y, p: recall_score(y, p >= 0.5, zero_division=0),
    "f1": lambda y, p: f1_score(y, p >= 0.5, zero_division=0),
    "brier": lambda y, p: brier_score_loss(y, p),
    "log_loss": lambda y, p: log_loss(y, np.clip(p, 1e-9, 1 - 1e-9)),
}


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Point estimates for discrimination, classification, and scoring rules."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    return {name: float(fn(y_true, y_prob)) for name, fn in _METRICS.items()}


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_names: tuple[str, ...] = ("roc_auc", "f1", "brier"),
    n_bootstrap: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap CIs, resampling holdout observations."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    samples: dict[str, list[float]] = {name: [] for name in metric_names}
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        for name in metric_names:
            samples[name].append(float(_METRICS[name](y_true[idx], y_prob[idx])))
    intervals: dict[str, tuple[float, float]] = {}
    for name, values in samples.items():
        lower, upper = np.quantile(values, [alpha / 2, 1 - alpha / 2])
        intervals[name] = (float(lower), float(upper))
    return intervals

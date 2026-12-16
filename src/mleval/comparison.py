"""Statistical comparison of models on a common holdout.

Point-estimate AUC rankings overstate how separated models really are. This
module runs a *paired* bootstrap: the same resampled holdout indices are
scored by every model, so the distribution of AUC *differences* accounts for
the correlation between models evaluated on identical observations. A 95%
percentile interval that excludes zero is evidence of a difference on this
holdout; overlapping individual AUC intervals are not a valid substitute.

Caveats: the bootstrap conditions on the fitted models and the holdout
sample (it does not capture training-set variability), and with several
pairwise comparisons some intervals will exclude zero by chance — read the
set of comparisons together rather than cherry-picking one.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import rankdata


def fast_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """ROC-AUC via the Mann-Whitney rank statistic (average ranks for ties)."""
    y_true = np.asarray(y_true)
    ranks = rankdata(np.asarray(scores, dtype=float))
    positives = y_true == 1
    n_pos = int(positives.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def paired_bootstrap_auc_differences(
    y_true: np.ndarray,
    probabilities: dict[str, np.ndarray],
    n_bootstrap: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> list[dict]:
    """Paired bootstrap AUC differences for every model pair.

    Returns one dict per pair with the observed difference (a - b), its
    percentile confidence interval, and the share of resamples in which the
    difference was <= 0 (a one-sided bootstrap tail share; double it, capped
    at 1, for a rough two-sided reading).
    """
    y_true = np.asarray(y_true)
    names = list(probabilities)
    if len(names) < 2:
        return []
    probs = {name: np.asarray(probabilities[name], dtype=float) for name in names}
    observed = {name: fast_auc(y_true, probs[name]) for name in names}

    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot_aucs: dict[str, list[float]] = {name: [] for name in names}
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        y_boot = y_true[idx]
        if len(np.unique(y_boot)) < 2:
            continue
        for name in names:
            boot_aucs[name].append(fast_auc(y_boot, probs[name][idx]))

    comparisons = []
    for a, b in itertools.combinations(names, 2):
        diffs = np.asarray(boot_aucs[a]) - np.asarray(boot_aucs[b])
        lower, upper = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
        comparisons.append(
            {
                "model_a": a,
                "model_b": b,
                "auc_a": observed[a],
                "auc_b": observed[b],
                "difference": observed[a] - observed[b],
                "ci_lower": float(lower),
                "ci_upper": float(upper),
                "share_diff_le_zero": float(np.mean(diffs <= 0)),
                "n_bootstrap": int(len(diffs)),
            }
        )
    return comparisons

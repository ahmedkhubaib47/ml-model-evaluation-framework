"""Fairness slice analysis on holdout predictions.

For each grouping attribute (e.g. sex, education, age band) this reports, per
group: sample size, outcome prevalence, ROC-AUC within the group, selection
rate (share flagged positive at the reporting threshold — here the adverse
action, since the positive class is default / bad credit), true/false
positive rates, and precision.

These are *diagnostics*, not a fairness certification. Slices are computed
on a single holdout, small groups give imprecise estimates, the grouping
attributes themselves may be recorded coarsely (German Credit personal status
conflates sex and marital status), and excluding a sensitive attribute from
the features does not remove correlated proxies. Which criterion matters
(selection-rate parity, equal opportunity, calibration within group, ...)
depends on the decision context and applicable law; the tables are reported
so those trade-offs are visible rather than assumed away.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def slice_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: pd.Series,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Per-group discrimination and error-rate metrics at ``threshold``."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    groups = pd.Series(np.asarray(groups)).reset_index(drop=True)
    if not (len(y_true) == len(y_prob) == len(groups)):
        raise ValueError("y_true, y_prob, and groups must have equal length")
    predicted = y_prob >= threshold

    rows = []
    for group in sorted(groups.unique(), key=str):
        mask = (groups == group).to_numpy()
        y_g, p_g, pred_g = y_true[mask], y_prob[mask], predicted[mask]
        positives = int(y_g.sum())
        negatives = int(len(y_g) - positives)
        auc = (
            float(roc_auc_score(y_g, p_g))
            if positives and negatives
            else float("nan")
        )
        rows.append(
            {
                "group": str(group),
                "n": int(len(y_g)),
                "prevalence": float(y_g.mean()) if len(y_g) else float("nan"),
                "roc_auc": auc,
                "selection_rate": float(pred_g.mean()) if len(y_g) else float("nan"),
                "tpr": (
                    float(pred_g[y_g == 1].mean()) if positives else float("nan")
                ),
                "fpr": (
                    float(pred_g[y_g == 0].mean()) if negatives else float("nan")
                ),
                "precision": (
                    float(y_g[pred_g].mean()) if pred_g.any() else float("nan")
                ),
                "mean_predicted": float(p_g.mean()) if len(y_g) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def disparity_summary(table: pd.DataFrame) -> dict[str, float]:
    """Max-min gaps and min/max selection-rate ratio across groups."""
    selection = table["selection_rate"].dropna()
    summary = {
        "selection_rate_gap": float(selection.max() - selection.min())
        if len(selection)
        else float("nan"),
        "selection_rate_ratio": float(selection.min() / selection.max())
        if len(selection) and selection.max() > 0
        else float("nan"),
    }
    for column in ("tpr", "fpr", "roc_auc"):
        values = table[column].dropna()
        summary[f"{column}_gap"] = (
            float(values.max() - values.min()) if len(values) > 1 else float("nan")
        )
    return summary

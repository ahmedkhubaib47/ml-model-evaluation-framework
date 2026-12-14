"""Probability calibration analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss


def calibration_table(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> pd.DataFrame:
    """Observed event rate vs. mean predicted probability by quantile bin."""
    frame = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_prob, dtype=float)})
    frame["bin"] = pd.qcut(frame["p"], q=n_bins, duplicates="drop")
    table = (
        frame.groupby("bin", observed=True)
        .agg(
            count=("y", "size"),
            mean_predicted=("p", "mean"),
            observed_rate=("y", "mean"),
        )
        .reset_index(drop=True)
    )
    return table


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    """Count-weighted mean |observed - predicted| across quantile bins."""
    table = calibration_table(y_true, y_prob, n_bins=n_bins)
    weights = table["count"] / table["count"].sum()
    return float((weights * (table["observed_rate"] - table["mean_predicted"]).abs()).sum())


def calibration_summary(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    return {
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob),
        "mean_predicted": float(np.mean(y_prob)),
        "observed_rate": float(np.mean(y_true)),
    }

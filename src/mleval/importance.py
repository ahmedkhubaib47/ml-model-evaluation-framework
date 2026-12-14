"""Permutation feature importance under the common evaluation protocol."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def permutation_feature_importance(
    fitted_pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    n_repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Drop in ROC-AUC when each raw input column is shuffled.

    Importance is measured on raw columns (before preprocessing) so that
    categorical features are assessed as single variables rather than as
    individual one-hot dummies.
    """
    result = permutation_importance(
        fitted_pipeline,
        X,
        y,
        n_repeats=n_repeats,
        random_state=seed,
        scoring="roc_auc",
        n_jobs=1,
    )
    table = pd.DataFrame(
        {
            "feature": X.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    return table.reset_index(drop=True)

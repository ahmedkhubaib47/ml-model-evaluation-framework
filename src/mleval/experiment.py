"""Common evaluation protocol: tune on train, compare once on holdout.

Protocol
--------
1. Stratified 75/25 train/holdout split (seeded).
2. Each model is tuned with randomized search under 5-fold stratified
   cross-validation on the training split only, optimizing ROC-AUC.
3. Tuned models are refit on the full training split and evaluated once on
   the untouched holdout: discrimination and scoring metrics, bootstrap
   confidence intervals, and calibration.
4. The best holdout model by ROC-AUC receives permutation-importance and
   calibration analysis. Holdout results are reported, never used for
   further tuning.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split

from .calibration import calibration_summary, calibration_table
from .data import Dataset
from .importance import permutation_feature_importance
from .metrics import bootstrap_confidence_intervals, classification_metrics
from .models import build_model_zoo
from .reproducibility import environment_info, set_seed


@dataclass
class ModelResult:
    name: str
    best_params: dict
    cv_roc_auc: float
    holdout_metrics: dict[str, float]
    confidence_intervals: dict[str, tuple[float, float]]
    calibration: dict[str, float]
    holdout_probabilities: np.ndarray = field(repr=False)


@dataclass
class ExperimentResult:
    seed: int
    n_samples: int
    positive_rate: float
    n_train: int
    n_holdout: int
    models: list[ModelResult]
    best_model: str
    importance: pd.DataFrame
    calibration_table: pd.DataFrame
    environment: dict[str, str]
    y_holdout: np.ndarray = field(repr=False)


def run_experiment(
    dataset: Dataset,
    seed: int = 42,
    n_iter: int = 12,
    n_bootstrap: int = 1000,
) -> ExperimentResult:
    """Execute the full protocol and return structured results."""
    set_seed(seed)
    X, y = dataset.features, dataset.target.to_numpy()
    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    zoo = build_model_zoo(dataset.numeric_features, dataset.categorical_features, seed)

    results: list[ModelResult] = []
    fitted: dict[str, object] = {}
    for name, (pipeline, distributions) in zoo.items():
        search = RandomizedSearchCV(
            pipeline,
            distributions,
            n_iter=n_iter,
            scoring="roc_auc",
            cv=cv,
            random_state=seed,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        probabilities = search.predict_proba(X_holdout)[:, 1]
        fitted[name] = search.best_estimator_
        results.append(
            ModelResult(
                name=name,
                best_params={
                    key: (float(v) if isinstance(v, (np.floating,)) else v)
                    for key, v in search.best_params_.items()
                },
                cv_roc_auc=float(search.best_score_),
                holdout_metrics=classification_metrics(y_holdout, probabilities),
                confidence_intervals=bootstrap_confidence_intervals(
                    y_holdout, probabilities, n_bootstrap=n_bootstrap, seed=seed
                ),
                calibration=calibration_summary(y_holdout, probabilities),
                holdout_probabilities=probabilities,
            )
        )

    best = max(results, key=lambda r: r.holdout_metrics["roc_auc"])
    importance = permutation_feature_importance(
        fitted[best.name], X_holdout, y_holdout, seed=seed
    )
    return ExperimentResult(
        seed=seed,
        n_samples=len(y),
        positive_rate=float(y.mean()),
        n_train=len(y_train),
        n_holdout=len(y_holdout),
        models=results,
        best_model=best.name,
        importance=importance,
        calibration_table=calibration_table(y_holdout, best.holdout_probabilities),
        environment=environment_info(),
        y_holdout=y_holdout,
    )

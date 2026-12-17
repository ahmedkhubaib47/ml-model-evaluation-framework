"""Common evaluation protocol: tune on train, compare once on holdout.

Protocol
--------
1. Stratified 75/25 train/holdout split (seeded).
2. Each model is tuned with randomized search under 5-fold stratified
   cross-validation on the training split only, optimizing ROC-AUC. Search
   budgets can differ per model (``search_budgets``) where an estimator is
   expensive at the dataset's scale; the budget used is recorded.
3. Tuned models are refit on the full training split and evaluated once on
   the untouched holdout: discrimination and scoring metrics at a stated
   threshold, bootstrap confidence intervals, and calibration (Brier, ECE,
   decile table) for *every* model. SVM pipelines, which emit no
   probabilities, are wrapped in 5-fold cross-validated Platt scaling fitted
   on the training split only.
4. Models are compared statistically with a paired bootstrap of holdout AUC
   differences (same resamples for every model).
5. The best holdout model by ROC-AUC receives permutation-importance and
   fairness slice analysis (per-group AUC, selection rate, TPR/FPR).
   Holdout results are reported, never used for further tuning — note this
   still means "best model" is selected on the holdout, so its holdout
   metrics are mildly optimistic as an estimate of future performance; the
   paired comparisons and CV scores should be read alongside.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split

from .calibration import calibration_summary, calibration_table
from .comparison import paired_bootstrap_auc_differences
from .data import Dataset
from .fairness import disparity_summary, slice_metrics
from .importance import permutation_feature_importance
from .metrics import (
    DEFAULT_THRESHOLD,
    bootstrap_confidence_intervals,
    classification_metrics,
    cost_per_observation,
)
from .models import NEEDS_CALIBRATION, build_model_zoo, svm_kernel_for
from .reproducibility import environment_info, set_seed


@dataclass
class ModelResult:
    name: str
    best_params: dict
    cv_roc_auc: float
    cv_roc_auc_std: float
    search_budget: int
    holdout_metrics: dict[str, float]
    confidence_intervals: dict[str, tuple[float, float]]
    calibration: dict[str, float]
    calibration_table: pd.DataFrame
    cost_per_observation: float | None = None
    holdout_probabilities: np.ndarray = field(default=None, repr=False)


@dataclass
class ExperimentResult:
    seed: int
    dataset_name: str
    dataset_title: str
    provenance: str
    source_url: str | None
    positive_label: str
    threshold: float
    n_samples: int
    positive_rate: float
    n_train: int
    n_holdout: int
    holdout_positive_rate: float
    models: list[ModelResult]
    best_model: str
    importance: pd.DataFrame
    comparisons: list[dict]
    fairness: dict[str, pd.DataFrame]
    fairness_disparities: dict[str, dict[str, float]]
    notes: list[str]
    environment: dict[str, str]
    y_holdout: np.ndarray = field(default=None, repr=False)

    @property
    def calibration_table(self) -> pd.DataFrame:
        """Decile calibration table of the best model (back-compat helper)."""
        return next(m for m in self.models if m.name == self.best_model).calibration_table


def _clean_params(params: dict) -> dict:
    cleaned = {}
    for key, value in params.items():
        if isinstance(value, (np.floating,)):
            cleaned[key] = float(value)
        elif isinstance(value, (np.integer,)):
            cleaned[key] = int(value)
        elif isinstance(value, tuple):
            cleaned[key] = list(value)
        else:
            cleaned[key] = value
    return cleaned


def run_experiment(
    dataset: Dataset,
    seed: int = 42,
    n_iter: int = 12,
    n_bootstrap: int = 1000,
    models: list[str] | None = None,
    search_budgets: dict[str, int] | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    clip_scaled: float | None = None,
    n_jobs: int = -1,
    verbose: bool = False,
) -> ExperimentResult:
    """Execute the full protocol and return structured results."""
    set_seed(seed)
    X, y = dataset.features, dataset.target.to_numpy()
    indices = np.arange(len(y))
    idx_train, idx_holdout = train_test_split(
        indices, test_size=0.25, stratify=y, random_state=seed
    )
    X_train, X_holdout = X.iloc[idx_train], X.iloc[idx_holdout]
    y_train, y_holdout = y[idx_train], y[idx_holdout]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    zoo = build_model_zoo(
        dataset.numeric_features,
        dataset.categorical_features,
        seed,
        models=models,
        n_train=len(y_train),
        clip_scaled=clip_scaled,
    )
    budgets = search_budgets or {}

    results: list[ModelResult] = []
    fitted: dict[str, object] = {}
    for name, (pipeline, distributions) in zoo.items():
        budget = int(budgets.get(name, n_iter))
        if verbose:
            print(f"  tuning {name} ({budget} candidates x 5 folds) ...", flush=True)
        search = RandomizedSearchCV(
            pipeline,
            distributions,
            n_iter=budget,
            scoring="roc_auc",
            cv=cv,
            random_state=seed,
            n_jobs=n_jobs,
            refit=True,
        )
        search.fit(X_train, y_train)
        estimator = search.best_estimator_
        if name in NEEDS_CALIBRATION:
            # Platt scaling fitted by cross-validation on the training split
            # only; the holdout is never used to fit the calibrator.
            estimator = CalibratedClassifierCV(
                estimator=search.best_estimator_, method="sigmoid", cv=5
            )
            estimator.fit(X_train, y_train)
        probabilities = estimator.predict_proba(X_holdout)[:, 1]
        fitted[name] = estimator

        best_index = search.best_index_
        split_scores = [
            search.cv_results_[f"split{i}_test_score"][best_index] for i in range(5)
        ]
        cost = None
        if dataset.cost_matrix is not None:
            fn_cost, fp_cost = dataset.cost_matrix
            cost = cost_per_observation(
                y_holdout, probabilities, fn_cost, fp_cost, threshold=threshold
            )
        results.append(
            ModelResult(
                name=name,
                best_params=_clean_params(search.best_params_),
                cv_roc_auc=float(search.best_score_),
                cv_roc_auc_std=float(np.std(split_scores, ddof=1)),
                search_budget=budget,
                holdout_metrics=classification_metrics(
                    y_holdout, probabilities, threshold=threshold
                ),
                confidence_intervals=bootstrap_confidence_intervals(
                    y_holdout,
                    probabilities,
                    n_bootstrap=n_bootstrap,
                    seed=seed,
                    threshold=threshold,
                ),
                calibration=calibration_summary(y_holdout, probabilities),
                calibration_table=calibration_table(y_holdout, probabilities),
                cost_per_observation=cost,
                holdout_probabilities=probabilities,
            )
        )

    best = max(results, key=lambda r: r.holdout_metrics["roc_auc"])
    importance = permutation_feature_importance(
        fitted[best.name], X_holdout, y_holdout, seed=seed
    )
    comparisons = paired_bootstrap_auc_differences(
        y_holdout,
        {r.name: r.holdout_probabilities for r in results},
        n_bootstrap=n_bootstrap,
        seed=seed + 1,
    )

    fairness: dict[str, pd.DataFrame] = {}
    disparities: dict[str, dict[str, float]] = {}
    if dataset.groups is not None:
        holdout_groups = dataset.groups.iloc[idx_holdout]
        for column in holdout_groups.columns:
            table = slice_metrics(
                y_holdout,
                best.holdout_probabilities,
                holdout_groups[column],
                threshold=threshold,
            )
            fairness[column] = table
            disparities[column] = disparity_summary(table)

    notes = list(dataset.notes)
    if "svm" in zoo:
        kernel = svm_kernel_for(len(y_train))
        notes.append(
            f"SVM kernel used: {kernel.upper() if kernel == 'rbf' else kernel} "
            f"(training rows = {len(y_train):,}; RBF "
            "search is used up to 5,000 training rows, linear above that for "
            "computational feasibility). SVM probabilities come from 5-fold "
            "cross-validated Platt scaling fitted on the training split."
        )
    if clip_scaled is not None:
        notes.append(
            f"Standardized numeric features are winsorized at ±{clip_scaled:g} "
            "standard deviations for scaled models (logistic regression, SVM, "
            "MLP); tree models receive unscaled features."
        )

    return ExperimentResult(
        seed=seed,
        dataset_name=dataset.name,
        dataset_title=dataset.title,
        provenance=dataset.provenance,
        source_url=dataset.source_url,
        positive_label=dataset.positive_label,
        threshold=threshold,
        n_samples=len(y),
        positive_rate=float(y.mean()),
        n_train=len(y_train),
        n_holdout=len(y_holdout),
        holdout_positive_rate=float(y_holdout.mean()),
        models=results,
        best_model=best.name,
        importance=importance,
        comparisons=comparisons,
        fairness=fairness,
        fairness_disparities=disparities,
        notes=notes,
        environment=environment_info(),
        y_holdout=y_holdout,
    )

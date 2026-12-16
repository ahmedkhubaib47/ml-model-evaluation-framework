"""Preprocessing pipelines shared by every model under comparison."""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def _clip(values: np.ndarray, limit: float = 5.0) -> np.ndarray:
    return np.clip(values, -limit, limit)


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    scale_numeric: bool = True,
    clip_scaled: float | None = None,
    dense_output: bool = False,
) -> ColumnTransformer:
    """Median/mode imputation, optional scaling, one-hot encoding.

    A missingness indicator is retained for numeric features rather than
    imputing silently (e.g. in the synthetic data, months since delinquency
    is missing precisely when a borrower has no delinquency history).

    ``clip_scaled`` winsorizes standardized numeric features at that many
    standard deviations. It is used for the public benchmarks, whose monetary
    amounts are heavy-tailed: without it a handful of extreme balances
    dominate distance- and gradient-based learners (SVM, MLP). Tree models
    receive unscaled, unclipped features.

    ``dense_output`` forces a dense matrix, which the MLP requires.
    """
    numeric_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
        if clip_scaled is not None:
            numeric_steps.append(
                (
                    "clip",
                    FunctionTransformer(
                        _clip, kw_args={"limit": clip_scaled}, validate=False
                    ),
                )
            )
    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=not dense_output),
            ),
        ]
    )
    transformers: list[tuple[str, object, list[str]]] = [
        ("numeric", numeric_pipeline, numeric_features)
    ]
    if categorical_features:
        transformers.append(("categorical", categorical_pipeline, categorical_features))
    return ColumnTransformer(
        transformers, sparse_threshold=0.0 if dense_output else 0.3
    )

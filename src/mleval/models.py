"""Model zoo and hyperparameter search spaces."""

from __future__ import annotations

from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .preprocessing import build_preprocessor


def build_model_zoo(
    numeric_features: list[str],
    categorical_features: list[str],
    seed: int = 42,
) -> dict[str, tuple[Pipeline, dict]]:
    """Return {name: (pipeline, randomized-search distributions)}.

    Every model shares the same preprocessing so that performance
    differences reflect the estimator, not the feature pipeline.
    """
    logistic = Pipeline(
        [
            ("preprocess", build_preprocessor(numeric_features, categorical_features)),
            ("model", LogisticRegression(max_iter=2000, random_state=seed)),
        ]
    )
    random_forest = Pipeline(
        [
            (
                "preprocess",
                build_preprocessor(
                    numeric_features, categorical_features, scale_numeric=False
                ),
            ),
            (
                "model",
                RandomForestClassifier(n_estimators=300, random_state=seed),
            ),
        ]
    )
    gradient_boosting = Pipeline(
        [
            (
                "preprocess",
                build_preprocessor(
                    numeric_features, categorical_features, scale_numeric=False
                ),
            ),
            ("model", HistGradientBoostingClassifier(random_state=seed)),
        ]
    )
    return {
        "logistic_regression": (
            logistic,
            {"model__C": loguniform(0.01, 10.0)},
        ),
        "random_forest": (
            random_forest,
            {
                "model__max_depth": randint(3, 16),
                "model__min_samples_leaf": randint(1, 25),
                "model__max_features": uniform(0.3, 0.7),
            },
        ),
        "gradient_boosting": (
            gradient_boosting,
            {
                "model__learning_rate": loguniform(0.01, 0.3),
                "model__max_iter": randint(100, 600),
                "model__max_leaf_nodes": randint(7, 63),
                "model__l2_regularization": loguniform(1e-4, 1.0),
            },
        ),
    }

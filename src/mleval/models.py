"""Model zoo and hyperparameter search spaces.

Five estimators are compared under identical preprocessing (scaling/clipping
only where the estimator needs it), so differences reflect the estimator
rather than the feature pipeline:

* ``logistic_regression`` — L2-regularized linear baseline.
* ``random_forest`` — bagged decision trees.
* ``gradient_boosting`` — histogram gradient boosting.
* ``svm`` — support vector machine. RBF kernel for small training sets;
  linear (``LinearSVC``) above :data:`RBF_SVM_MAX_TRAIN` rows, because RBF
  SVM training scales roughly quadratically-to-cubically in sample size and
  was measured infeasible for repeated cross-validated search on the
  22,500-row credit-card training split in this environment. The kernel
  actually used is recorded in the results. SVMs do not emit probabilities,
  so the tuned pipeline is wrapped in cross-validated Platt scaling
  (``CalibratedClassifierCV``, sigmoid, 5 folds) before holdout scoring;
  hyperparameter search itself scores the decision function by ROC-AUC.
* ``mlp`` — feed-forward neural network with early stopping on an internal
  validation split.
"""

from __future__ import annotations

from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC

from .preprocessing import build_preprocessor

ALL_MODELS = [
    "logistic_regression",
    "random_forest",
    "gradient_boosting",
    "svm",
    "mlp",
]
# Models whose tuned pipeline needs a probability-calibration wrapper.
NEEDS_CALIBRATION = {"svm"}
RBF_SVM_MAX_TRAIN = 5000


def svm_kernel_for(n_train: int) -> str:
    """RBF for small training sets, linear where RBF search is infeasible."""
    return "rbf" if n_train <= RBF_SVM_MAX_TRAIN else "linear"


def build_model_zoo(
    numeric_features: list[str],
    categorical_features: list[str],
    seed: int = 42,
    models: list[str] | None = None,
    n_train: int | None = None,
    clip_scaled: float | None = None,
) -> dict[str, tuple[Pipeline, dict]]:
    """Return {name: (pipeline, randomized-search distributions)}."""
    selected = list(models) if models is not None else list(ALL_MODELS)
    unknown = set(selected) - set(ALL_MODELS)
    if unknown:
        raise ValueError(f"unknown models {sorted(unknown)}; choose from {ALL_MODELS}")

    def scaled_preprocessor() -> object:
        return build_preprocessor(
            numeric_features,
            categorical_features,
            scale_numeric=True,
            clip_scaled=clip_scaled,
            dense_output=True,
        )

    def tree_preprocessor() -> object:
        return build_preprocessor(
            numeric_features, categorical_features, scale_numeric=False
        )

    zoo: dict[str, tuple[Pipeline, dict]] = {}

    if "logistic_regression" in selected:
        zoo["logistic_regression"] = (
            Pipeline(
                [
                    ("preprocess", scaled_preprocessor()),
                    ("model", LogisticRegression(max_iter=2000, random_state=seed)),
                ]
            ),
            # alpha = 1/C in scikit-learn >= 1.10 (C is deprecated there).
            {"model__alpha": loguniform(0.1, 100.0)},
        )
    if "random_forest" in selected:
        # Fewer trees on large training sets: cross-validated search refits
        # the forest dozens of times, and 150 trees already stabilizes the
        # vote share at this scale.
        n_estimators = 150 if (n_train or 0) > RBF_SVM_MAX_TRAIN else 250
        zoo["random_forest"] = (
            Pipeline(
                [
                    ("preprocess", tree_preprocessor()),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=n_estimators, random_state=seed
                        ),
                    ),
                ]
            ),
            {
                "model__max_depth": randint(3, 16),
                "model__min_samples_leaf": randint(1, 25),
                "model__max_features": uniform(0.3, 0.7),
            },
        )
    if "gradient_boosting" in selected:
        zoo["gradient_boosting"] = (
            Pipeline(
                [
                    ("preprocess", tree_preprocessor()),
                    ("model", HistGradientBoostingClassifier(random_state=seed)),
                ]
            ),
            {
                "model__learning_rate": loguniform(0.01, 0.3),
                "model__max_iter": randint(100, 400),
                "model__max_leaf_nodes": randint(7, 63),
                "model__l2_regularization": loguniform(1e-4, 1.0),
            },
        )
    if "svm" in selected:
        kernel = svm_kernel_for(n_train) if n_train is not None else "rbf"
        if kernel == "rbf":
            estimator: object = SVC(kernel="rbf", cache_size=1000, random_state=seed)
            distributions = {
                "model__C": loguniform(0.1, 10.0),
                "model__gamma": loguniform(0.002, 0.2),
            }
        else:
            estimator = LinearSVC(max_iter=5000, dual="auto", random_state=seed)
            distributions = {"model__C": loguniform(1e-4, 1e-1)}
        zoo["svm"] = (
            Pipeline([("preprocess", scaled_preprocessor()), ("model", estimator)]),
            distributions,
        )
    if "mlp" in selected:
        zoo["mlp"] = (
            Pipeline(
                [
                    ("preprocess", scaled_preprocessor()),
                    (
                        "model",
                        MLPClassifier(
                            hidden_layer_sizes=(64,),
                            max_iter=300,
                            early_stopping=True,
                            random_state=seed,
                        ),
                    ),
                ]
            ),
            {
                "model__hidden_layer_sizes": [(32,), (64,), (64, 32)],
                "model__alpha": loguniform(1e-4, 1e-1),
                "model__learning_rate_init": loguniform(3e-4, 3e-3),
            },
        )
    # Preserve canonical ordering regardless of selection order.
    return {name: zoo[name] for name in ALL_MODELS if name in zoo}

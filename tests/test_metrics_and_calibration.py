import numpy as np

from mleval.calibration import calibration_summary, expected_calibration_error
from mleval.metrics import bootstrap_confidence_intervals, classification_metrics


def _toy(seed: int = 0, n: int = 800):
    rng = np.random.default_rng(seed)
    scores = rng.normal(0, 1, n)
    prob = 1 / (1 + np.exp(-scores))
    y = (rng.random(n) < prob).astype(int)
    return y, prob


def test_metrics_are_bounded_and_sensible():
    y, prob = _toy()
    metrics = classification_metrics(y, prob)
    assert metrics["roc_auc"] > 0.7
    for name in ["pr_auc", "accuracy", "balanced_accuracy", "precision", "recall", "f1"]:
        assert 0.0 <= metrics[name] <= 1.0
    assert metrics["brier"] < 0.25


def test_bootstrap_intervals_bracket_point_estimate():
    y, prob = _toy()
    intervals = bootstrap_confidence_intervals(y, prob, n_bootstrap=200, seed=1)
    point = classification_metrics(y, prob)
    for name, (lower, upper) in intervals.items():
        assert lower <= upper
        assert lower - 0.05 <= point[name] <= upper + 0.05


def test_calibration_error_small_for_true_probabilities():
    y, prob = _toy(n=4000)
    assert expected_calibration_error(y, prob) < 0.05
    summary = calibration_summary(y, prob)
    assert abs(summary["mean_predicted"] - summary["observed_rate"]) < 0.05

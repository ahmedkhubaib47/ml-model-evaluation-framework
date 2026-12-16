import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from mleval.comparison import fast_auc, paired_bootstrap_auc_differences
from mleval.fairness import disparity_summary, slice_metrics
from mleval.metrics import cost_per_observation


def test_slice_metrics_known_values():
    y = np.array([1, 1, 0, 0, 1, 0])
    p = np.array([0.9, 0.4, 0.6, 0.1, 0.8, 0.2])
    groups = pd.Series(["a", "a", "a", "a", "b", "b"])
    table = slice_metrics(y, p, groups, threshold=0.5).set_index("group")
    assert table.loc["a", "n"] == 4
    assert table.loc["a", "prevalence"] == pytest.approx(0.5)
    assert table.loc["a", "selection_rate"] == pytest.approx(0.5)
    assert table.loc["a", "tpr"] == pytest.approx(0.5)
    assert table.loc["a", "fpr"] == pytest.approx(0.5)
    assert table.loc["b", "roc_auc"] == pytest.approx(1.0)
    summary = disparity_summary(table.reset_index())
    assert summary["selection_rate_gap"] == pytest.approx(0.0)
    assert summary["tpr_gap"] == pytest.approx(0.5)


def test_slice_metrics_single_class_group_has_nan_auc():
    y = np.array([1, 1, 0, 1])
    p = np.array([0.9, 0.8, 0.2, 0.7])
    groups = pd.Series(["a", "a", "b", "b"])
    table = slice_metrics(y, p, groups).set_index("group")
    assert np.isnan(table.loc["a", "roc_auc"])
    assert np.isnan(table.loc["a", "fpr"])


def test_fast_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(3)
    y = rng.choice([0, 1], 500)
    p = np.round(rng.random(500), 1)  # many ties
    assert fast_auc(y, p) == pytest.approx(roc_auc_score(y, p))


def test_paired_bootstrap_identical_models_zero_difference():
    rng = np.random.default_rng(0)
    y = rng.choice([0, 1], 400)
    p = rng.random(400)
    comparisons = paired_bootstrap_auc_differences(
        y, {"a": p, "b": p.copy()}, n_bootstrap=100, seed=1
    )
    assert len(comparisons) == 1
    comp = comparisons[0]
    assert comp["difference"] == pytest.approx(0.0)
    assert comp["ci_lower"] == pytest.approx(0.0)
    assert comp["ci_upper"] == pytest.approx(0.0)


def test_paired_bootstrap_detects_better_model():
    rng = np.random.default_rng(0)
    scores = rng.normal(0, 1, 1000)
    y = (rng.random(1000) < 1 / (1 + np.exp(-scores))).astype(int)
    good = 1 / (1 + np.exp(-scores))
    noise = rng.random(1000)
    comp = paired_bootstrap_auc_differences(
        y, {"good": good, "noise": noise}, n_bootstrap=200, seed=1
    )[0]
    assert comp["difference"] > 0.1
    assert comp["ci_lower"] > 0
    assert comp["share_diff_le_zero"] < 0.05


def test_cost_per_observation_asymmetric():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.1, 0.8, 0.2])  # one FN, one FP at 0.5
    assert cost_per_observation(y, p, fn_cost=5.0, fp_cost=1.0) == pytest.approx(1.5)

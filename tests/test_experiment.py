from mleval.data import make_credit_dataset
from mleval.experiment import run_experiment

SYNTHETIC_MODELS = ["logistic_regression", "random_forest", "gradient_boosting"]


def test_experiment_smoke_run():
    dataset = make_credit_dataset(n_samples=1200, seed=11)
    result = run_experiment(
        dataset, seed=11, n_iter=3, n_bootstrap=100, models=SYNTHETIC_MODELS
    )
    assert {m.name for m in result.models} == set(SYNTHETIC_MODELS)
    for model in result.models:
        assert 0.5 < model.holdout_metrics["roc_auc"] <= 1.0
        assert model.cv_roc_auc > 0.5
        assert model.cv_roc_auc_std >= 0
        assert len(model.calibration_table) >= 5
    assert result.best_model in {m.name for m in result.models}
    assert len(result.importance) == len(dataset.features.columns)
    assert result.n_train + result.n_holdout == 1200
    # Paired comparisons cover every model pair.
    assert len(result.comparisons) == 3
    for comp in result.comparisons:
        assert comp["ci_lower"] <= comp["difference"] + 0.05
        assert comp["ci_upper"] >= comp["difference"] - 0.05


def test_svm_and_mlp_run_with_calibrated_probabilities():
    dataset = make_credit_dataset(n_samples=1000, seed=5)
    result = run_experiment(
        dataset, seed=5, n_iter=2, n_bootstrap=50, models=["svm", "mlp"]
    )
    assert {m.name for m in result.models} == {"svm", "mlp"}
    for model in result.models:
        probabilities = model.holdout_probabilities
        assert probabilities.min() >= 0.0
        assert probabilities.max() <= 1.0
        assert model.holdout_metrics["roc_auc"] > 0.5
    # RBF kernel at this training size, recorded in the notes.
    assert any("SVM kernel used: RBF" in note for note in result.notes)

from mleval.data import make_credit_dataset
from mleval.experiment import run_experiment


def test_experiment_smoke_run():
    dataset = make_credit_dataset(n_samples=1200, seed=11)
    result = run_experiment(dataset, seed=11, n_iter=3, n_bootstrap=100)
    assert {m.name for m in result.models} == {
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
    }
    for model in result.models:
        assert 0.5 < model.holdout_metrics["roc_auc"] <= 1.0
        assert model.cv_roc_auc > 0.5
    assert result.best_model in {m.name for m in result.models}
    assert len(result.importance) == len(dataset.features.columns)
    assert result.n_train + result.n_holdout == 1200

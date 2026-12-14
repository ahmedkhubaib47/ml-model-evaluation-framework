import numpy as np

from mleval.data import make_credit_dataset
from mleval.preprocessing import build_preprocessor


def test_dataset_is_deterministic_and_shaped():
    first = make_credit_dataset(n_samples=500, seed=7)
    second = make_credit_dataset(n_samples=500, seed=7)
    assert first.features.shape == (500, 15)
    assert first.target.equals(second.target)
    assert 0.05 < first.target.mean() < 0.6
    # Missingness is present by design so imputation is exercised.
    assert first.features.isna().sum().sum() > 0


def test_preprocessor_handles_missing_and_unseen_categories():
    dataset = make_credit_dataset(n_samples=600, seed=3)
    preprocessor = build_preprocessor(
        dataset.numeric_features, dataset.categorical_features
    )
    transformed = preprocessor.fit_transform(dataset.features)
    assert transformed.shape[0] == 600
    assert not np.isnan(np.asarray(transformed, dtype=float)).any()

    unseen = dataset.features.head(5).copy()
    unseen["loan_purpose"] = "space_tourism"
    # handle_unknown="ignore" must not raise on categories absent in training.
    assert preprocessor.transform(unseen).shape[0] == 5

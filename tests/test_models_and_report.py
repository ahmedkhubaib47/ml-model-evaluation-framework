import json

import numpy as np
import pandas as pd

from mleval.data import Dataset, make_credit_dataset
from mleval.experiment import run_experiment
from mleval.models import ALL_MODELS, build_model_zoo, svm_kernel_for
from mleval.preprocessing import build_preprocessor
from mleval.report import write_report


def test_model_zoo_has_five_models_and_kernel_rule():
    zoo = build_model_zoo(["a"], ["b"], seed=1, n_train=750)
    assert list(zoo) == ALL_MODELS
    assert zoo["svm"][0].named_steps["model"].kernel == "rbf"
    zoo_large = build_model_zoo(["a"], ["b"], seed=1, n_train=22_500)
    assert type(zoo_large["svm"][0].named_steps["model"]).__name__ == "LinearSVC"
    assert svm_kernel_for(5000) == "rbf"
    assert svm_kernel_for(5001) == "linear"


def test_preprocessor_clipping_bounds_scaled_features():
    frame = pd.DataFrame(
        {"x": [0.0] * 99 + [1e6], "c": ["a", "b"] * 50}
    )
    preprocessor = build_preprocessor(
        ["x"], ["c"], scale_numeric=True, clip_scaled=5.0, dense_output=True
    )
    transformed = np.asarray(preprocessor.fit_transform(frame), dtype=float)
    assert np.abs(transformed[:, 0]).max() <= 5.0
    assert not np.isnan(transformed).any()


def test_report_writes_markdown_html_json_and_svg(tmp_path):
    base = make_credit_dataset(n_samples=1000, seed=9)
    groups = pd.DataFrame(
        {
            "segment": np.where(base.features["age"] >= 42, "older", "younger"),
        }
    )
    dataset = Dataset(
        features=base.features,
        target=base.target,
        numeric_features=base.numeric_features,
        categorical_features=base.categorical_features,
        name="synthetic_credit",
        title=base.title,
        provenance=base.provenance,
        groups=groups,
        notes=["test note"],
        cost_matrix=(5.0, 1.0),
    )
    result = run_experiment(
        dataset,
        seed=9,
        n_iter=2,
        n_bootstrap=50,
        models=["logistic_regression", "random_forest"],
    )
    paths = write_report(result, tmp_path)
    for path in paths.values():
        assert path.exists() and path.stat().st_size > 0
    svg_paths = [p for p in paths.values() if p.suffix == ".svg"]
    assert len(svg_paths) == 5  # roc, pr, calibration, importance, fairness
    for path in svg_paths:
        assert path.stat().st_size < 400_000

    payload = json.loads(paths["metrics"].read_text())
    assert payload["dataset"] == "synthetic_credit"
    assert set(payload["models"]) == {"logistic_regression", "random_forest"}
    assert payload["fairness_best_model"]["segment"]["table"]
    assert payload["paired_bootstrap_auc_differences"]
    assert payload["models"]["logistic_regression"]["cost_per_observation"] is not None

    markdown = paths["report"].read_text()
    assert "Fairness slices" in markdown
    assert "Statistical comparison" in markdown
    assert "test note" in markdown
    html_text = paths["html_report"].read_text()
    assert "<table>" in html_text
    assert "<svg" in html_text
    assert "http://" not in html_text.split("<style>")[0]  # no external assets

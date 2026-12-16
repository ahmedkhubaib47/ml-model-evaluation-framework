"""Parsing tests for the public datasets (no network, small fixtures)."""

import numpy as np
import pandas as pd
import pytest

from mleval.datasets import (
    SPECS,
    parse_credit_card_frame,
    parse_german_credit_frame,
)


def _credit_frame(n=60, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "ID": np.arange(1, n + 1),
            "LIMIT_BAL": rng.integers(10_000, 500_000, n),
            "SEX": rng.choice([1, 2], n),
            "EDUCATION": rng.choice([0, 1, 2, 3, 4, 5, 6], n),
            "MARRIAGE": rng.choice([0, 1, 2, 3], n),
            "AGE": rng.integers(21, 70, n),
            "default payment next month": rng.choice([0, 1], n),
        }
    )
    for column in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
        frame[column] = rng.choice([-2, -1, 0, 1, 2], n)
    for i in range(1, 7):
        frame[f"BILL_AMT{i}"] = rng.integers(-1000, 200_000, n)
        frame[f"PAY_AMT{i}"] = rng.integers(0, 50_000, n)
    return frame


def test_credit_card_parsing_excludes_sensitive_features():
    dataset = parse_credit_card_frame(_credit_frame())
    assert dataset.name == "credit_card"
    assert len(dataset.features) == 60
    # Sex and marriage are not model inputs; sex is a fairness slice.
    assert "sex" not in dataset.features.columns
    assert "marriage" not in dataset.features.columns
    assert list(dataset.groups.columns) == ["sex", "education"]
    assert set(dataset.groups["sex"]) <= {"male", "female"}
    # Undocumented education codes collapse instead of dropping rows.
    assert set(dataset.features["education"]) <= {
        "graduate school", "university", "high school", "other/unknown",
    }
    assert set(dataset.target.unique()) <= {0, 1}
    assert dataset.source_url == SPECS["credit_card"].landing_url


def test_credit_card_parsing_rejects_duplicate_ids():
    frame = _credit_frame()
    frame.loc[1, "ID"] = frame.loc[0, "ID"]
    with pytest.raises(ValueError, match="duplicate"):
        parse_credit_card_frame(frame)


def _german_frame(n=40):
    rows = []
    for i in range(n):
        rows.append(
            [
                "A11", "6", "A34", "A43", "1169", "A65", "A75", "4",
                ["A91", "A92", "A93", "A94"][i % 4], "A101", "4", "A121",
                str(20 + i), "A143", "A152", "2", "A173", "1", "A192",
                "A201", "1" if i % 3 else "2",
            ]
        )
    return pd.DataFrame(rows, dtype=str)


def test_german_credit_parsing():
    dataset = parse_german_credit_frame(_german_frame())
    assert dataset.name == "german_credit"
    assert len(dataset.features) == 40
    assert "personal_status_and_sex" not in dataset.features.columns
    assert list(dataset.groups.columns) == ["personal_status_and_sex", "age_group"]
    assert "male, single" in set(dataset.groups["personal_status_and_sex"])
    assert dataset.cost_matrix == (5.0, 1.0)
    # Positive class is bad credit (raw class 2).
    assert dataset.target.mean() == pytest.approx(14 / 40)
    assert dataset.features["age_years"].dtype.kind == "i"


def test_german_credit_parsing_rejects_bad_shape():
    with pytest.raises(ValueError, match="columns"):
        parse_german_credit_frame(pd.DataFrame([["A11", "6"]]))


def test_specs_have_pinned_checksums_and_urls():
    for spec in SPECS.values():
        assert len(spec.sha256) == 64
        assert spec.download_url.startswith("https://archive.ics.uci.edu/")
        assert spec.landing_url.startswith("https://archive.ics.uci.edu/dataset/")

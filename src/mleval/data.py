"""Dataset construction for the model evaluation demonstration.

Provenance: the dataset is **synthetic**, generated in this module from a
documented data-generating process that mimics consumer credit-risk data
(demographics, bureau-style variables, loan terms, and a default outcome).
It contains no real customer records. Synthetic data is used deliberately so
the full evaluation protocol — including categorical encoding and missing
value handling — can be demonstrated and reproduced exactly from a seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "age",
    "annual_income",
    "employment_years",
    "credit_score",
    "debt_to_income",
    "loan_amount",
    "loan_term_months",
    "interest_rate",
    "open_accounts",
    "recent_inquiries",
    "utilization",
    "months_since_delinquency",
]
CATEGORICAL_FEATURES = ["home_ownership", "loan_purpose", "employment_type"]
TARGET = "default"


@dataclass(frozen=True)
class Dataset:
    """A modeling dataset plus the metadata needed to report it with provenance.

    ``groups`` holds slice attributes (e.g. sex, education) aligned row-for-row
    with ``features``; they are used for fairness analysis and are not
    necessarily model inputs. ``provenance`` is a human-readable statement of
    where the data came from and must be carried into every report.
    """

    features: pd.DataFrame
    target: pd.Series
    numeric_features: list[str]
    categorical_features: list[str]
    name: str = "synthetic_credit"
    title: str = "Synthetic consumer credit (simulated)"
    provenance: str = (
        "Synthetic data generated in src/mleval/data.py from a documented "
        "logistic data-generating process; no real customer records."
    )
    source_url: str | None = None
    groups: pd.DataFrame | None = None
    notes: list[str] = field(default_factory=list)
    # Optional asymmetric misclassification costs (false negative, false
    # positive) documented by the dataset provider, e.g. German Credit 5:1.
    cost_matrix: tuple[float, float] | None = None
    positive_label: str = "default"


def make_credit_dataset(n_samples: int = 4000, seed: int = 42) -> Dataset:
    """Generate a synthetic consumer credit dataset with known signal.

    Default probability follows a logistic model in credit score, debt-to-
    income, utilization, inquiries, income, and loan purpose, plus noise.
    Missing values are injected into selected columns so that imputation is
    exercised by the preprocessing pipeline.
    """
    if n_samples < 200:
        raise ValueError("n_samples must be at least 200")
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(42, 12, n_samples), 18, 85)
    annual_income = np.exp(rng.normal(11.0, 0.55, n_samples))
    employment_years = np.clip(rng.gamma(2.2, 3.0, n_samples), 0, 40)
    credit_score = np.clip(rng.normal(685, 62, n_samples), 450, 850)
    debt_to_income = np.clip(rng.beta(2.2, 5.0, n_samples), 0.01, 0.85)
    loan_amount = np.exp(rng.normal(9.6, 0.7, n_samples))
    loan_term_months = rng.choice([24, 36, 48, 60], n_samples, p=[0.2, 0.4, 0.25, 0.15])
    # Lenders price risk: worse credit scores receive higher rates.
    interest_rate = np.clip(
        0.16 - 0.00013 * credit_score + rng.normal(0, 0.012, n_samples), 0.03, 0.32
    )
    open_accounts = rng.poisson(7, n_samples)
    recent_inquiries = rng.poisson(1.4, n_samples)
    utilization = np.clip(rng.beta(2.0, 3.2, n_samples), 0, 1.05)
    months_since_delinquency = np.where(
        rng.random(n_samples) < 0.55,
        np.nan,
        np.clip(rng.gamma(2.0, 14.0, n_samples), 1, 120),
    )
    home_ownership = rng.choice(
        ["rent", "own", "mortgage"], n_samples, p=[0.42, 0.23, 0.35]
    )
    loan_purpose = rng.choice(
        ["debt_consolidation", "home_improvement", "auto", "medical", "other"],
        n_samples,
        p=[0.38, 0.18, 0.2, 0.1, 0.14],
    )
    employment_type = rng.choice(
        ["full_time", "part_time", "self_employed", "retired"],
        n_samples,
        p=[0.68, 0.12, 0.13, 0.07],
    )

    purpose_effect = pd.Series(loan_purpose).map(
        {
            "debt_consolidation": 0.55,
            "home_improvement": -0.1,
            "auto": 0.0,
            "medical": 0.35,
            "other": 0.15,
        }
    ).to_numpy()
    log_odds = (
        -3.6
        - 0.016 * (credit_score - 685)
        + 3.2 * debt_to_income
        + 1.8 * utilization
        + 0.32 * recent_inquiries
        - 0.4 * np.log(annual_income / 60000)
        + 0.9 * interest_rate * 4
        - 0.03 * employment_years
        + purpose_effect
        + rng.normal(0, 0.45, n_samples)
    )
    probability = 1.0 / (1.0 + np.exp(-log_odds))
    default = (rng.random(n_samples) < probability).astype(int)

    frame = pd.DataFrame(
        {
            "age": age,
            "annual_income": annual_income,
            "employment_years": employment_years,
            "credit_score": credit_score,
            "debt_to_income": debt_to_income,
            "loan_amount": loan_amount,
            "loan_term_months": loan_term_months.astype(float),
            "interest_rate": interest_rate,
            "open_accounts": open_accounts.astype(float),
            "recent_inquiries": recent_inquiries.astype(float),
            "utilization": utilization,
            "months_since_delinquency": months_since_delinquency,
            "home_ownership": home_ownership,
            "loan_purpose": loan_purpose,
            "employment_type": employment_type,
        }
    )
    # Inject missingness so imputation is part of the demonstrated protocol.
    for column, rate in [("annual_income", 0.04), ("employment_years", 0.03),
                         ("utilization", 0.02), ("employment_type", 0.02)]:
        mask = rng.random(n_samples) < rate
        frame.loc[mask, column] = np.nan

    return Dataset(
        features=frame,
        target=pd.Series(default, name=TARGET),
        numeric_features=list(NUMERIC_FEATURES),
        categorical_features=list(CATEGORICAL_FEATURES),
    )

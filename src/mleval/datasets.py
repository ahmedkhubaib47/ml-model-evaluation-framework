"""Public benchmark datasets: download, verify, and parse.

Two real, public credit-risk datasets from the UCI Machine Learning
Repository are used as the primary benchmarks:

* **Default of Credit Card Clients** (Yeh & Lien, 2009) — 30,000 Taiwanese
  credit-card clients, April–September 2005, outcome = default in the
  following month.
  Landing page: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
* **Statlog German Credit Data** (Hofmann) — 1,000 loan applicants classified
  as good/bad credit risks, with a documented 5:1 cost matrix (classifying a
  bad applicant as good costs five times the reverse error).
  Landing page: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

Raw archives are downloaded into ``data/raw/`` (gitignored) by
:func:`download_dataset` / ``scripts/download_data.py`` and verified against
pinned SHA-256 checksums, so a changed upstream file fails loudly instead of
silently changing results. Neither dataset contains any employer or partner
proprietary data.

Design choices that affect interpretation (also stated in every report):

* Directly sensitive attributes are **excluded from model features** and used
  only for fairness slicing: sex and marriage (credit-card data) and personal
  status/sex (German Credit). Education and age remain features and are also
  sliced; correlated proxies for the excluded attributes remain in the data,
  so exclusion does not imply fairness.
* Credit-card ``PAY_*`` repayment-status codes (-2 = no consumption,
  -1 = paid in full, 0 = revolving credit, 1..9 = months of delay) are
  treated as ordinal numeric severity scores.
* Undocumented education codes (0, 4, 5, 6) are collapsed into
  ``other/unknown`` rather than dropped.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .data import Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    title: str
    landing_url: str
    download_url: str
    archive_name: str
    sha256: str
    member_name: str  # file inside the archive that holds the data
    citation: str


SPECS: dict[str, DatasetSpec] = {
    "credit_card": DatasetSpec(
        key="credit_card",
        title="UCI Default of Credit Card Clients",
        landing_url=(
            "https://archive.ics.uci.edu/dataset/350/"
            "default+of+credit+card+clients"
        ),
        download_url=(
            "https://archive.ics.uci.edu/static/public/350/"
            "default+of+credit+card+clients.zip"
        ),
        archive_name="default_of_credit_card_clients.zip",
        sha256="56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602",
        member_name="default of credit card clients.xls",
        citation=(
            "Yeh, I.-C. & Lien, C.-H. (2009). The comparisons of data mining "
            "techniques for the predictive accuracy of probability of default "
            "of credit card clients. Expert Systems with Applications, "
            "36(2), 2473-2480. UCI Machine Learning Repository."
        ),
    ),
    "german_credit": DatasetSpec(
        key="german_credit",
        title="UCI Statlog German Credit Data",
        landing_url=(
            "https://archive.ics.uci.edu/dataset/144/"
            "statlog+german+credit+data"
        ),
        download_url=(
            "https://archive.ics.uci.edu/static/public/144/"
            "statlog+german+credit+data.zip"
        ),
        archive_name="statlog_german_credit_data.zip",
        sha256="e12d9d5def6845c0622634a1cd2ab87fa470668c4298f1ec52a4e403376a435b",
        member_name="german.data",
        citation=(
            "Hofmann, H. (1994). Statlog German Credit Data. UCI Machine "
            "Learning Repository. https://doi.org/10.24432/C5NC77"
        ),
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(
    key: str,
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    force: bool = False,
    verify: bool = True,
) -> Path:
    """Download (if needed), checksum-verify, and extract one dataset.

    Returns the path of the extracted data file under ``raw_dir/<key>/``.
    """
    if key not in SPECS:
        raise ValueError(f"unknown dataset {key!r}; choose from {sorted(SPECS)}")
    spec = SPECS[key]
    dest_dir = Path(raw_dir) / key
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive = dest_dir / spec.archive_name
    member = dest_dir / spec.member_name

    if force or not archive.exists():
        request = urllib.request.Request(
            spec.download_url, headers={"User-Agent": "ml-model-evaluation-framework"}
        )
        with urllib.request.urlopen(request) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
    if verify:
        actual = _sha256(archive)
        if actual != spec.sha256:
            raise ValueError(
                f"checksum mismatch for {spec.archive_name}: expected "
                f"{spec.sha256}, got {actual}. The upstream file may have "
                "changed; inspect it before re-running with verify=False."
            )
    if force or not member.exists():
        with zipfile.ZipFile(archive) as bundle:
            if spec.member_name not in bundle.namelist():
                raise ValueError(
                    f"{spec.member_name!r} not found in {spec.archive_name}: "
                    f"{bundle.namelist()}"
                )
            bundle.extract(spec.member_name, dest_dir)
    return member


# --------------------------------------------------------------------------
# Default of Credit Card Clients
# --------------------------------------------------------------------------

CREDIT_NUMERIC = [
    "limit_bal",
    "age",
    "pay_0",
    "pay_2",
    "pay_3",
    "pay_4",
    "pay_5",
    "pay_6",
    "bill_amt1",
    "bill_amt2",
    "bill_amt3",
    "bill_amt4",
    "bill_amt5",
    "bill_amt6",
    "pay_amt1",
    "pay_amt2",
    "pay_amt3",
    "pay_amt4",
    "pay_amt5",
    "pay_amt6",
]
CREDIT_CATEGORICAL = ["education"]

_EDUCATION_LABELS = {1: "graduate school", 2: "university", 3: "high school"}
_SEX_LABELS = {1: "male", 2: "female"}


def parse_credit_card_frame(frame: pd.DataFrame) -> Dataset:
    """Parse the raw spreadsheet frame (header row already applied)."""
    spec = SPECS["credit_card"]
    target_col = "default payment next month"
    required = {"ID", "SEX", "EDUCATION", "MARRIAGE", target_col}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"credit-card frame missing columns: {sorted(missing)}")
    if frame["ID"].duplicated().any():
        raise ValueError("credit-card frame contains duplicate IDs")

    work = frame.copy()
    work.columns = [str(c).strip().lower() for c in work.columns]
    work = work.rename(columns={target_col: "default_next_month"})
    education = work["education"].map(_EDUCATION_LABELS).fillna("other/unknown")
    features = work[[c for c in CREDIT_NUMERIC]].copy()
    features["education"] = education
    groups = pd.DataFrame(
        {
            "sex": work["sex"].map(_SEX_LABELS).fillna("unknown"),
            "education": education,
        }
    )
    target = work["default_next_month"].astype(int)
    if set(target.unique()) - {0, 1}:
        raise ValueError("credit-card target is not binary")
    return Dataset(
        features=features.reset_index(drop=True),
        target=target.reset_index(drop=True).rename("default_next_month"),
        numeric_features=list(CREDIT_NUMERIC),
        categorical_features=list(CREDIT_CATEGORICAL),
        name="credit_card",
        title=spec.title,
        provenance=(
            "Public dataset: UCI Default of Credit Card Clients (30,000 "
            "Taiwanese credit-card clients, Apr-Sep 2005; outcome = default "
            "in the following month). " + spec.citation
        ),
        source_url=spec.landing_url,
        groups=groups.reset_index(drop=True),
        notes=[
            "Sex and marriage are excluded from model features; sex is used "
            "only for fairness slicing. Education is both a feature and a "
            "fairness slice. Correlated proxies remain in the data.",
            "PAY_* repayment-status codes are treated as ordinal numeric "
            "severity scores (-2 no consumption, -1 paid in full, 0 "
            "revolving, 1-9 months delayed).",
            "Undocumented education codes (0, 4, 5, 6) are collapsed to "
            "'other/unknown' rather than dropped.",
            "Historical 2005 data from one market; performance does not "
            "transfer automatically to current portfolios.",
        ],
        positive_label="default next month",
    )


def load_credit_card(raw_dir: str | Path = DEFAULT_RAW_DIR) -> Dataset:
    path = download_dataset("credit_card", raw_dir=raw_dir)
    # The archive ships a legacy .xls workbook whose first row is a header
    # band; the real column names are in the second row.
    frame = pd.read_excel(path, header=1, engine="xlrd")
    return parse_credit_card_frame(frame)


# --------------------------------------------------------------------------
# Statlog German Credit
# --------------------------------------------------------------------------

GERMAN_COLUMNS = [
    "checking_status",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_status",
    "employment_since",
    "installment_rate_pct",
    "personal_status_and_sex",
    "other_debtors",
    "residence_since_years",
    "property",
    "age_years",
    "other_installment_plans",
    "housing",
    "existing_credits",
    "job",
    "num_dependents",
    "telephone",
    "foreign_worker",
    "credit_class",
]
GERMAN_NUMERIC = [
    "duration_months",
    "credit_amount",
    "installment_rate_pct",
    "residence_since_years",
    "age_years",
    "existing_credits",
    "num_dependents",
]
GERMAN_CATEGORICAL = [
    "checking_status",
    "credit_history",
    "purpose",
    "savings_status",
    "employment_since",
    "other_debtors",
    "property",
    "other_installment_plans",
    "housing",
    "job",
    "telephone",
    "foreign_worker",
]

# Codebook from german.doc shipped in the archive. Personal status conflates
# sex and marital status; code A95 (female, single) does not occur in the data.
PERSONAL_STATUS_LABELS = {
    "A91": "male, divorced/separated",
    "A92": "female, divorced/separated/married",
    "A93": "male, single",
    "A94": "male, married/widowed",
    "A95": "female, single",
}


def parse_german_credit_frame(frame: pd.DataFrame) -> Dataset:
    """Parse the whitespace-delimited german.data frame (21 raw columns)."""
    spec = SPECS["german_credit"]
    if frame.shape[1] != len(GERMAN_COLUMNS):
        raise ValueError(
            f"german credit frame has {frame.shape[1]} columns, "
            f"expected {len(GERMAN_COLUMNS)}"
        )
    work = frame.copy()
    work.columns = GERMAN_COLUMNS
    for column in GERMAN_NUMERIC:
        work[column] = pd.to_numeric(work[column], errors="raise")
    credit_class = pd.to_numeric(work["credit_class"], errors="raise")
    if set(credit_class.unique()) - {1, 2}:
        raise ValueError("german credit class must be 1 (good) or 2 (bad)")
    target = (credit_class == 2).astype(int).rename("bad_credit")

    features = work[GERMAN_NUMERIC + GERMAN_CATEGORICAL].copy()
    age_group = pd.cut(
        work["age_years"],
        bins=[0, 25, 35, 50, float("inf")],
        labels=["under 25", "25-34", "35-49", "50+"],
        right=False,
    ).astype(str)
    groups = pd.DataFrame(
        {
            "personal_status_and_sex": work["personal_status_and_sex"]
            .map(PERSONAL_STATUS_LABELS)
            .fillna("unknown"),
            "age_group": age_group,
        }
    )
    return Dataset(
        features=features.reset_index(drop=True),
        target=target.reset_index(drop=True),
        numeric_features=list(GERMAN_NUMERIC),
        categorical_features=list(GERMAN_CATEGORICAL),
        name="german_credit",
        title=spec.title,
        provenance=(
            "Public dataset: UCI Statlog German Credit Data (1,000 loan "
            "applicants classified as good/bad credit risks; positive class "
            "here = bad credit). " + spec.citation
        ),
        source_url=spec.landing_url,
        groups=groups.reset_index(drop=True),
        notes=[
            "Personal status/sex is excluded from model features and used "
            "only for fairness slicing; it conflates sex with marital "
            "status, and code A95 (female, single) never occurs in the data. "
            "Age is both a feature and a fairness slice.",
            "The provider documents a 5:1 cost matrix: classifying a bad "
            "applicant as good costs five times the reverse error. The 0.5 "
            "reporting threshold is not cost-optimal under that matrix; "
            "cost per applicant at 0.5 is reported alongside.",
            "Only 1,000 records, so holdout slices are small and per-group "
            "estimates are imprecise; treat them as diagnostic, not conclusive.",
            "Historical German lending data (Deutschmark era); categories "
            "and base rates do not describe a current portfolio.",
        ],
        cost_matrix=(5.0, 1.0),
        positive_label="bad credit",
    )


def load_german_credit(raw_dir: str | Path = DEFAULT_RAW_DIR) -> Dataset:
    path = download_dataset("german_credit", raw_dir=raw_dir)
    frame = pd.read_csv(path, sep=r"\s+", header=None, dtype=str)
    return parse_german_credit_frame(frame)


LOADERS = {"credit_card": load_credit_card, "german_credit": load_german_credit}


def load_public_dataset(
    key: str, raw_dir: str | Path = DEFAULT_RAW_DIR
) -> Dataset:
    if key not in LOADERS:
        raise ValueError(f"unknown dataset {key!r}; choose from {sorted(LOADERS)}")
    return LOADERS[key](raw_dir=raw_dir)

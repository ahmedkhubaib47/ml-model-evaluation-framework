# Machine Learning Model Evaluation Framework

An independent public demonstration of disciplined machine learning model development and evaluation: the full path from preprocessing to calibrated, compared and reproducibly reported models, using public or synthetic data.

> **Disclosure:** This is an independent demonstration of relevant technical skills, developed for portfolio purposes. It contains no FanDuel proprietary models, internal datasets, research findings or source code. It reflects skills from graduate research experience involving machine learning and predictive modeling.

## Components

- Data preprocessing and feature engineering
- Model training with cross-validation
- Hyperparameter optimization
- Classification and regression metrics
- Model calibration
- Feature importance
- Model comparison under a common evaluation protocol
- Reproducibility (seeds, pinned dependencies, recorded environment)
- Automated evaluation reports

## Evaluation Protocol

1. Stratified 75/25 train/holdout split (seeded).
2. Each model tuned by randomized search under 5-fold stratified cross-validation on the training split only, optimizing ROC-AUC.
3. Tuned models refit on the full training split and evaluated once on the untouched holdout: discrimination and scoring metrics, bootstrap 95% confidence intervals, and calibration (ECE, Brier).
4. Best holdout model receives permutation-importance and decile-calibration analysis. Holdout results are reported, never used for further tuning.

All models share identical preprocessing (median/mode imputation with missingness indicators, scaling where appropriate, one-hot encoding with unknown-category handling), so differences reflect the estimator rather than the feature pipeline.

## Data

Synthetic consumer credit data generated in `src/mleval/data.py` from a documented logistic data-generating process (credit score, debt-to-income, utilization, inquiries, income, loan purpose), with injected missing values. No real customer records are used; provenance is stated in code and in every generated report.

## Results

Measured run: 4,000 synthetic loans, 28.6% default rate, seed 42 (`python scripts/run_evaluation.py`; full output in `results/report.md` and `results/metrics.json`, figures in `results/`):

| Model | CV AUC | Holdout AUC (95% CI) | PR-AUC | F1 | Brier | ECE |
|---|---|---|---|---|---|---|
| Logistic regression | 0.779 | 0.785 (0.753–0.815) | 0.636 | 0.439 | 0.159 | 0.038 |
| Random forest | 0.763 | 0.775 (0.742–0.807) | 0.609 | 0.375 | 0.164 | 0.057 |
| Gradient boosting | 0.764 | 0.775 (0.742–0.807) | 0.612 | 0.477 | 0.161 | 0.038 |

Logistic regression performs best, consistent with the logistic data-generating process — a useful reminder that model rankings are properties of the data, not of model complexity. Permutation importance for the best model is led by credit score (AUC decrease 0.163), debt-to-income (0.047), recent inquiries (0.038), and utilization (0.020).

## Running Locally

```bash
pip install -r requirements.txt
python scripts/run_evaluation.py
python -m pytest tests -q
```

## Status

Implemented and tested: synthetic data generation with documented provenance, shared preprocessing pipelines, three-model comparison under a common protocol, randomized hyperparameter search, bootstrap confidence intervals, calibration analysis, permutation importance, reproducibility capture, and automated Markdown/JSON/figure reporting.

## Limitations

- Demonstration datasets cannot establish performance on any real production problem.
- Framework choices (metrics, calibration method) must be justified per use case; defaults are documented, not assumed correct.

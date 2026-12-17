# Model Evaluation Report — Synthetic consumer credit (simulated)

## Data and protocol

Synthetic data generated in src/mleval/data.py from a documented logistic data-generating process; no real customer records.

- Samples: 4,000 (train 3,000, holdout 1,000); default rate 0.286 overall, 0.287 in holdout
- Seed: 42; stratified 75/25 split; tuning by 5-fold stratified CV on the training split only (ROC-AUC)
- Threshold for accuracy/F1/selection metrics: 0.5
- Best holdout model by ROC-AUC: **Logistic regression** (selected on the holdout, so its holdout metrics are mildly optimistic; read CV scores and paired comparisons alongside)

## Holdout comparison

| Model | Search budget | CV AUC (mean ± sd) | Holdout AUC (95% CI) | PR-AUC | Accuracy | F1 | Brier | Log loss | ECE |
|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | 12 | 0.779 ± 0.029 | 0.785 (0.753–0.815) | 0.636 | 0.767 | 0.436 | 0.159 | 0.486 | 0.040 |
| Random forest | 12 | 0.763 ± 0.034 | 0.775 (0.742–0.807) | 0.609 | 0.750 | 0.375 | 0.164 | 0.501 | 0.057 |
| Gradient boosting | 12 | 0.764 ± 0.031 | 0.775 (0.742–0.807) | 0.612 | 0.770 | 0.477 | 0.161 | 0.494 | 0.038 |

Figures: `roc_curves.svg`, `pr_curves.svg`, `calibration_curves.svg`, `permutation_importance.svg`

## Selected hyperparameters

- **Logistic regression**: alpha=71.14
- **Random forest**: max_depth=8, max_features=0.3395, min_samples_leaf=24
- **Gradient boosting**: l2_regularization=0.006871, learning_rate=0.03111, max_iter=251, max_leaf_nodes=9

## Calibration

Brier score and expected calibration error (ECE, decile bins) are in the comparison table; decile curves for every model are in `calibration_curves.svg`. Mean predicted probability vs observed default rate in the holdout:

| Model | Mean predicted | Observed rate | Brier | ECE |
|---|---|---|---|---|
| Logistic regression | 0.281 | 0.287 | 0.159 | 0.040 |
| Random forest | 0.285 | 0.287 | 0.164 | 0.057 |
| Gradient boosting | 0.277 | 0.287 | 0.161 | 0.038 |

## Statistical comparison of models

Paired bootstrap (identical resamples scored by both models); an interval excluding zero is evidence of an AUC difference on this holdout. With several comparisons, read them as a set — some intervals can exclude zero by chance.

| Comparison (A − B) | AUC difference | 95% CI | Share of resamples ≤ 0 |
|---|---|---|---|
| Logistic regression − Random forest | +0.009 | [-0.004, +0.022] | 0.098 |
| Logistic regression − Gradient boosting | +0.010 | [-0.004, +0.022] | 0.079 |
| Random forest − Gradient boosting | +0.000 | [-0.014, +0.013] | 0.483 |

## Permutation importance — Logistic regression (top 12)

| Feature | AUC decrease | Std |
|---|---|---|
| credit_score | 0.1624 | 0.0108 |
| debt_to_income | 0.0464 | 0.0064 |
| recent_inquiries | 0.0380 | 0.0038 |
| utilization | 0.0203 | 0.0068 |
| annual_income | 0.0094 | 0.0030 |
| interest_rate | 0.0060 | 0.0021 |
| employment_years | 0.0039 | 0.0012 |
| loan_purpose | 0.0018 | 0.0039 |
| loan_term_months | 0.0010 | 0.0011 |
| age | 0.0009 | 0.0005 |
| home_ownership | 0.0002 | 0.0008 |
| open_accounts | 0.0000 | 0.0003 |

## Environment

- Python: 3.12.3
- Platform: Linux-7.0.0-57-generic-x86_64-with-glibc2.39
- NumPy: 2.5.5
- pandas: 3.1.2
- SciPy: 1.18.1
- scikit-learn: 1.10.0
- Matplotlib: 3.11.2

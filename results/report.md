# Model Evaluation Report

Synthetic consumer credit data (documented data-generating process, seed 42); no real customer records.

- Samples: 4000 (train 3000, holdout 1000)
- Default rate: 0.286
- Best holdout model by ROC-AUC: **logistic_regression**

## Holdout comparison (tuned by 5-fold CV on train only)

| Model | CV AUC | Holdout AUC (95% CI) | PR-AUC | F1 | Brier | ECE |
|---|---|---|---|---|---|---|
| logistic_regression | 0.779 | 0.785 (0.753–0.815) | 0.636 | 0.439 | 0.159 | 0.038 |
| random_forest | 0.763 | 0.775 (0.742–0.807) | 0.609 | 0.375 | 0.164 | 0.057 |
| gradient_boosting | 0.764 | 0.775 (0.742–0.807) | 0.612 | 0.477 | 0.161 | 0.038 |

## Selected hyperparameters

- **logistic_regression**: C=0.01494
- **random_forest**: max_depth=8, max_features=0.3395, min_samples_leaf=24
- **gradient_boosting**: l2_regularization=0.006871, learning_rate=0.03111, max_iter=251, max_leaf_nodes=9

## Permutation importance — logistic_regression (top 10)

| Feature | AUC decrease | Std |
|---|---|---|
| credit_score | 0.1630 | 0.0108 |
| debt_to_income | 0.0466 | 0.0063 |
| recent_inquiries | 0.0380 | 0.0038 |
| utilization | 0.0204 | 0.0068 |
| annual_income | 0.0095 | 0.0030 |
| interest_rate | 0.0059 | 0.0021 |
| employment_years | 0.0040 | 0.0012 |
| loan_purpose | 0.0019 | 0.0039 |
| loan_term_months | 0.0012 | 0.0010 |
| age | 0.0010 | 0.0005 |

## Figures

- `roc_curves.png` — holdout ROC curves for all models
- `calibration.png` — decile calibration for the best model
- `permutation_importance.png` — feature importance for the best model

## Environment

- python: 3.12.3
- platform: Linux-7.0.0-56-generic-x86_64-with-glibc2.39
- numpy: 2.5.5
- pandas: 3.1.2
- scipy: 1.18.1
- scikit_learn: 1.10.0
- matplotlib: 3.11.2

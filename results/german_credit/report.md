# Model Evaluation Report — UCI Statlog German Credit Data

## Data and protocol

Public dataset: UCI Statlog German Credit Data (1,000 loan applicants classified as good/bad credit risks; positive class here = bad credit). Hofmann, H. (1994). Statlog German Credit Data. UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77

- Samples: 1,000 (train 750, holdout 250); bad credit rate 0.300 overall, 0.300 in holdout
- Seed: 42; stratified 75/25 split; tuning by 5-fold stratified CV on the training split only (ROC-AUC)
- Threshold for accuracy/F1/selection metrics: 0.5
- Best holdout model by ROC-AUC: **Logistic regression** (selected on the holdout, so its holdout metrics are mildly optimistic; read CV scores and paired comparisons alongside)
- Source: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

## Holdout comparison

| Model | Search budget | CV AUC (mean ± sd) | Holdout AUC (95% CI) | PR-AUC | Accuracy | F1 | Brier | Log loss | ECE | Cost / obs. |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | 12 | 0.772 ± 0.021 | 0.811 (0.747–0.868) | 0.655 | 0.772 | 0.521 | 0.157 | 0.481 | 0.074 | 0.932 |
| Random forest | 12 | 0.783 ± 0.009 | 0.772 (0.707–0.832) | 0.574 | 0.744 | 0.492 | 0.170 | 0.510 | 0.061 | 0.960 |
| Gradient boosting | 12 | 0.787 ± 0.013 | 0.772 (0.705–0.828) | 0.620 | 0.756 | 0.520 | 0.169 | 0.508 | 0.081 | 0.916 |
| SVM | 12 | 0.777 ± 0.037 | 0.804 (0.740–0.862) | 0.629 | 0.780 | 0.560 | 0.159 | 0.487 | 0.055 | 0.860 |
| MLP | 10 | 0.678 ± 0.121 | 0.790 (0.728–0.843) | 0.622 | 0.748 | 0.504 | 0.164 | 0.493 | 0.036 | 0.940 |

Figures: `roc_curves.svg`, `pr_curves.svg`, `calibration_curves.svg`, `permutation_importance.svg`, `fairness_slices.svg`

## Selected hyperparameters

- **Logistic regression**: alpha=15.7
- **Random forest**: max_depth=11, max_features=0.5039, min_samples_leaf=10
- **Gradient boosting**: l2_regularization=0.0005337, learning_rate=0.01866, max_iter=121, max_leaf_nodes=50
- **SVM**: C=1.593, gamma=0.05214
- **MLP**: alpha=0.0002938, hidden_layer_sizes=(64, 32), learning_rate_init=0.0008637

## Calibration

Brier score and expected calibration error (ECE, decile bins) are in the comparison table; decile curves for every model are in `calibration_curves.svg`. Mean predicted probability vs observed bad credit rate in the holdout:

| Model | Mean predicted | Observed rate | Brier | ECE |
|---|---|---|---|---|
| Logistic regression | 0.307 | 0.300 | 0.157 | 0.074 |
| Random forest | 0.307 | 0.300 | 0.170 | 0.061 |
| Gradient boosting | 0.296 | 0.300 | 0.169 | 0.081 |
| SVM | 0.321 | 0.300 | 0.159 | 0.055 |
| MLP | 0.298 | 0.300 | 0.164 | 0.036 |

## Statistical comparison of models

Paired bootstrap (identical resamples scored by both models); an interval excluding zero is evidence of an AUC difference on this holdout. With several comparisons, read them as a set — some intervals can exclude zero by chance.

| Comparison (A − B) | AUC difference | 95% CI | Share of resamples ≤ 0 |
|---|---|---|---|
| Logistic regression − Random forest | +0.039 | [+0.002, +0.075] | 0.021 |
| Logistic regression − Gradient boosting | +0.039 | [-0.002, +0.083] | 0.039 |
| Logistic regression − SVM | +0.008 | [-0.025, +0.039] | 0.348 |
| Logistic regression − MLP | +0.021 | [-0.005, +0.050] | 0.048 |
| Random forest − Gradient boosting | +0.000 | [-0.027, +0.029] | 0.484 |
| Random forest − SVM | -0.031 | [-0.071, +0.009] | 0.938 |
| Random forest − MLP | -0.018 | [-0.058, +0.027] | 0.785 |
| Gradient boosting − SVM | -0.031 | [-0.076, +0.011] | 0.932 |
| Gradient boosting − MLP | -0.018 | [-0.064, +0.030] | 0.770 |
| SVM − MLP | +0.013 | [-0.020, +0.050] | 0.205 |

## Fairness slices (best model)

Slices for **Logistic regression** at threshold 0.5. Selection rate is the share flagged as bad credit (the adverse action). These are diagnostics on one holdout, not a fairness certification: small groups are imprecise, grouping attributes may be coarse, and excluding a sensitive attribute from the features does not remove correlated proxies.

### By personal status and sex

| Group | n | Prevalence | AUC | Selection rate | TPR | FPR | Precision | Mean predicted |
|---|---|---|---|---|---|---|---|---|
| female, divorced/separated/married | 78 | 0.346 | 0.834 | 0.179 | 0.333 | 0.098 | 0.643 | 0.319 |
| male, divorced/separated | 10 | 0.400 | 0.833 | 0.400 | 0.750 | 0.167 | 0.750 | 0.405 |
| male, married/widowed | 23 | 0.261 | 0.716 | 0.130 | 0.500 | 0.000 | 1.000 | 0.281 |
| male, single | 139 | 0.273 | 0.799 | 0.165 | 0.421 | 0.069 | 0.696 | 0.297 |

Selection-rate gap 0.270 (min/max ratio 0.326); TPR gap 0.417; FPR gap 0.167; AUC gap 0.118.

### By age group

| Group | n | Prevalence | AUC | Selection rate | TPR | FPR | Precision | Mean predicted |
|---|---|---|---|---|---|---|---|---|
| 25-34 | 87 | 0.310 | 0.785 | 0.241 | 0.519 | 0.117 | 0.667 | 0.345 |
| 35-49 | 80 | 0.200 | 0.876 | 0.075 | 0.250 | 0.031 | 0.667 | 0.244 |
| 50+ | 35 | 0.200 | 0.694 | 0.114 | 0.429 | 0.036 | 0.750 | 0.266 |
| under 25 | 48 | 0.521 | 0.788 | 0.271 | 0.400 | 0.130 | 0.769 | 0.372 |

Selection-rate gap 0.196 (min/max ratio 0.277); TPR gap 0.269; FPR gap 0.099; AUC gap 0.182.


## Permutation importance — Logistic regression (top 12)

| Feature | AUC decrease | Std |
|---|---|---|
| checking_status | 0.0909 | 0.0269 |
| duration_months | 0.0257 | 0.0082 |
| purpose | 0.0224 | 0.0061 |
| credit_amount | 0.0156 | 0.0078 |
| credit_history | 0.0148 | 0.0082 |
| savings_status | 0.0127 | 0.0115 |
| installment_rate_pct | 0.0114 | 0.0089 |
| age_years | 0.0084 | 0.0033 |
| housing | 0.0061 | 0.0055 |
| employment_since | 0.0056 | 0.0048 |
| telephone | 0.0048 | 0.0039 |
| other_debtors | 0.0043 | 0.0012 |

## Dataset-specific notes and limitations

- Personal status/sex is excluded from model features and used only for fairness slicing; it conflates sex with marital status, and code A95 (female, single) never occurs in the data. Age is both a feature and a fairness slice.
- The provider documents a 5:1 cost matrix: classifying a bad applicant as good costs five times the reverse error. The 0.5 reporting threshold is not cost-optimal under that matrix; cost per applicant at 0.5 is reported alongside.
- Only 1,000 records, so holdout slices are small and per-group estimates are imprecise; treat them as diagnostic, not conclusive.
- Historical German lending data (Deutschmark era); categories and base rates do not describe a current portfolio.
- SVM kernel used: RBF (training rows = 750; RBF search is used up to 5,000 training rows, linear above that for computational feasibility). SVM probabilities come from 5-fold cross-validated Platt scaling fitted on the training split.
- Standardized numeric features are winsorized at ±5 standard deviations for scaled models (logistic regression, SVM, MLP); tree models receive unscaled features.

## Environment

- Python: 3.12.3
- Platform: Linux-7.0.0-57-generic-x86_64-with-glibc2.39
- NumPy: 2.5.5
- pandas: 3.1.2
- SciPy: 1.18.1
- scikit-learn: 1.10.0
- Matplotlib: 3.11.2

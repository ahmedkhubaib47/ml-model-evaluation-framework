# Model Evaluation Report — UCI Default of Credit Card Clients

## Data and protocol

Public dataset: UCI Default of Credit Card Clients (30,000 Taiwanese credit-card clients, Apr-Sep 2005; outcome = default in the following month). Yeh, I.-C. & Lien, C.-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. Expert Systems with Applications, 36(2), 2473-2480. UCI Machine Learning Repository.

- Samples: 30,000 (train 22,500, holdout 7,500); default next month rate 0.221 overall, 0.221 in holdout
- Seed: 42; stratified 75/25 split; tuning by 5-fold stratified CV on the training split only (ROC-AUC)
- Threshold for accuracy/F1/selection metrics: 0.5
- Best holdout model by ROC-AUC: **Gradient boosting** (selected on the holdout, so its holdout metrics are mildly optimistic; read CV scores and paired comparisons alongside)
- Source: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

## Holdout comparison

| Model | Search budget | CV AUC (mean ± sd) | Holdout AUC (95% CI) | PR-AUC | Accuracy | F1 | Brier | Log loss | ECE |
|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | 8 | 0.728 ± 0.008 | 0.717 (0.702–0.732) | 0.502 | 0.811 | 0.366 | 0.146 | 0.466 | 0.051 |
| Random forest | 6 | 0.782 ± 0.007 | 0.774 (0.761–0.787) | 0.552 | 0.820 | 0.474 | 0.135 | 0.431 | 0.014 |
| Gradient boosting | 10 | 0.784 ± 0.008 | 0.778 (0.765–0.790) | 0.551 | 0.819 | 0.474 | 0.135 | 0.431 | 0.012 |
| SVM | 8 | 0.724 ± 0.007 | 0.713 (0.698–0.728) | 0.498 | 0.810 | 0.367 | 0.146 | 0.467 | 0.047 |
| MLP | 5 | 0.771 ± 0.006 | 0.771 (0.758–0.784) | 0.541 | 0.819 | 0.481 | 0.136 | 0.434 | 0.016 |

Figures: `roc_curves.svg`, `pr_curves.svg`, `calibration_curves.svg`, `permutation_importance.svg`, `fairness_slices.svg`

## Selected hyperparameters

- **Logistic regression**: alpha=0.2938
- **Random forest**: max_depth=13, max_features=0.6215, min_samples_leaf=21
- **Gradient boosting**: l2_regularization=0.7853, learning_rate=0.02207, max_iter=274, max_leaf_nodes=57
- **SVM**: C=0.07114
- **MLP**: alpha=0.0002938, hidden_layer_sizes=(64, 32), learning_rate_init=0.0008637

## Calibration

Brier score and expected calibration error (ECE, decile bins) are in the comparison table; decile curves for every model are in `calibration_curves.svg`. Mean predicted probability vs observed default next month rate in the holdout:

| Model | Mean predicted | Observed rate | Brier | ECE |
|---|---|---|---|---|
| Logistic regression | 0.223 | 0.221 | 0.146 | 0.051 |
| Random forest | 0.224 | 0.221 | 0.135 | 0.014 |
| Gradient boosting | 0.222 | 0.221 | 0.135 | 0.012 |
| SVM | 0.223 | 0.221 | 0.146 | 0.047 |
| MLP | 0.232 | 0.221 | 0.136 | 0.016 |

## Statistical comparison of models

Paired bootstrap (identical resamples scored by both models); an interval excluding zero is evidence of an AUC difference on this holdout. With several comparisons, read them as a set — some intervals can exclude zero by chance.

| Comparison (A − B) | AUC difference | 95% CI | Share of resamples ≤ 0 |
|---|---|---|---|
| Logistic regression − Random forest | -0.057 | [-0.069, -0.044] | 1.000 |
| Logistic regression − Gradient boosting | -0.060 | [-0.072, -0.049] | 1.000 |
| Logistic regression − SVM | +0.004 | [+0.003, +0.005] | 0.000 |
| Logistic regression − MLP | -0.054 | [-0.066, -0.041] | 1.000 |
| Random forest − Gradient boosting | -0.003 | [-0.007, +0.000] | 0.965 |
| Random forest − SVM | +0.061 | [+0.048, +0.073] | 0.000 |
| Random forest − MLP | +0.003 | [-0.003, +0.009] | 0.176 |
| Gradient boosting − SVM | +0.064 | [+0.052, +0.077] | 0.000 |
| Gradient boosting − MLP | +0.007 | [+0.001, +0.012] | 0.008 |
| SVM − MLP | -0.058 | [-0.070, -0.045] | 1.000 |

## Fairness slices (best model)

Slices for **Gradient boosting** at threshold 0.5. Selection rate is the share flagged as default next month (the adverse action). These are diagnostics on one holdout, not a fairness certification: small groups are imprecise, grouping attributes may be coarse, and excluding a sensitive attribute from the features does not remove correlated proxies.

### By sex

| Group | n | Prevalence | AUC | Selection rate | TPR | FPR | Precision | Mean predicted |
|---|---|---|---|---|---|---|---|---|
| female | 4517 | 0.212 | 0.780 | 0.120 | 0.379 | 0.051 | 0.667 | 0.218 |
| male | 2983 | 0.235 | 0.774 | 0.126 | 0.353 | 0.056 | 0.660 | 0.227 |

Selection-rate gap 0.006 (min/max ratio 0.955); TPR gap 0.026; FPR gap 0.005; AUC gap 0.006.

### By education

| Group | n | Prevalence | AUC | Selection rate | TPR | FPR | Precision | Mean predicted |
|---|---|---|---|---|---|---|---|---|
| graduate school | 2654 | 0.188 | 0.788 | 0.089 | 0.310 | 0.038 | 0.654 | 0.193 |
| high school | 1256 | 0.253 | 0.734 | 0.149 | 0.358 | 0.078 | 0.610 | 0.245 |
| other/unknown | 96 | 0.062 | 0.669 | 0.031 | 0.167 | 0.022 | 0.333 | 0.100 |
| university | 3494 | 0.239 | 0.779 | 0.141 | 0.408 | 0.057 | 0.692 | 0.238 |

Selection-rate gap 0.118 (min/max ratio 0.210); TPR gap 0.242; FPR gap 0.056; AUC gap 0.120.


## Permutation importance — Gradient boosting (top 12)

| Feature | AUC decrease | Std |
|---|---|---|
| pay_0 | 0.0805 | 0.0037 |
| limit_bal | 0.0195 | 0.0021 |
| bill_amt1 | 0.0144 | 0.0007 |
| pay_amt3 | 0.0092 | 0.0012 |
| pay_amt2 | 0.0074 | 0.0019 |
| pay_amt1 | 0.0051 | 0.0009 |
| pay_2 | 0.0050 | 0.0012 |
| pay_3 | 0.0049 | 0.0013 |
| pay_4 | 0.0043 | 0.0014 |
| bill_amt3 | 0.0038 | 0.0010 |
| pay_5 | 0.0024 | 0.0008 |
| age | 0.0023 | 0.0006 |

## Dataset-specific notes and limitations

- Sex and marriage are excluded from model features; sex is used only for fairness slicing. Education is both a feature and a fairness slice. Correlated proxies remain in the data.
- PAY_* repayment-status codes are treated as ordinal numeric severity scores (-2 no consumption, -1 paid in full, 0 revolving, 1-9 months delayed).
- Undocumented education codes (0, 4, 5, 6) are collapsed to 'other/unknown' rather than dropped.
- Historical 2005 data from one market; performance does not transfer automatically to current portfolios.
- SVM kernel used: linear (training rows = 22,500; RBF search is used up to 5,000 training rows, linear above that for computational feasibility). SVM probabilities come from 5-fold cross-validated Platt scaling fitted on the training split.
- Standardized numeric features are winsorized at ±5 standard deviations for scaled models (logistic regression, SVM, MLP); tree models receive unscaled features.

## Environment

- Python: 3.12.3
- Platform: Linux-7.0.0-57-generic-x86_64-with-glibc2.39
- NumPy: 2.5.5
- pandas: 3.1.2
- SciPy: 1.18.1
- scikit-learn: 1.10.0
- Matplotlib: 3.11.2

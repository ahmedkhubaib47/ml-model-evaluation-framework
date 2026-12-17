# Machine Learning Model Evaluation Framework

Ahmed Khubaib — MS in Quantitative Risk Analysis and Management, Georgia State University (expected May 2027); BSc (Hons) Management Science, LUMS

## Abstract

An independent public demonstration of disciplined machine learning model development and evaluation: the full path from preprocessing to tuned, calibrated, statistically compared, fairness-sliced and reproducibly reported models. The primary benchmarks run on two real public credit-risk datasets from the UCI Machine Learning Repository; a clearly labeled synthetic dataset is kept as a secondary example.

> **Note:** This is my own work, developed independently. All results below are on public or synthetic data, as labeled per dataset. No proprietary models or data are included.

## Research question and contribution

When several model classes are compared on credit-risk data under one
leakage-controlled protocol, which differences survive uncertainty
quantification — and do discrimination, calibration, cost, and
fairness slices rank the same model first? The contribution is the
protocol itself, applied identically to five model classes on two
public UCI benchmarks of very different sizes (30,000 and 1,000 rows)
plus a labeled synthetic example: tuning confined to the training
split, bootstrap confidence intervals, paired-bootstrap model
comparisons on identical resamples, calibration for every model, and
per-group fairness slices with sample sizes, all reported from run
outputs so no number is transcribed by hand.

## Problem

Model comparisons are often reported as a single accuracy or AUC
figure, without calibration, uncertainty, or subgroup analysis.
This framework applies one evaluation protocol to several model
classes so that discrimination, calibration, statistical
differences, and fairness slices are reported together on public
credit-risk benchmarks.

## What the framework does

- **Model zoo under one protocol** — logistic regression, random forest, gradient boosting, SVM, and MLP share identical preprocessing, so differences reflect the estimator rather than the feature pipeline.
- **Leakage-controlled tuning** — randomized hyperparameter search under 5-fold stratified cross-validation on the training split only; the holdout is touched once, for reporting.
- **Discrimination and scoring metrics** — ROC-AUC with bootstrap 95% CIs, PR-AUC, accuracy/F1 at a stated 0.5 threshold, Brier score, and log loss.
- **Calibration for every model** — decile calibration curves, Brier score, and expected calibration error (ECE). SVM probabilities come from 5-fold cross-validated Platt scaling fitted on the training split only.
- **Statistical model comparison** — paired bootstrap of holdout AUC differences (identical resamples scored by both models), not just point-estimate rankings.
- **Fairness slice analysis** — per-group AUC, selection rate, TPR/FPR, and precision with sample sizes, for the best model.
- **Automated reporting** — Markdown and self-contained HTML reports, machine-readable `metrics.json`, and SVG figures, generated entirely from run outputs.
- **Reproducibility** — fixed seeds everywhere, checksum-pinned dataset downloads, recorded environment, relative paths.

## Data

| Dataset | Rows | Positive rate | Source |
|---|---:|---:|---|
| UCI Default of Credit Card Clients | 30,000 | 22.1% default next month | [archive.ics.uci.edu/dataset/350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) |
| UCI Statlog German Credit Data | 1,000 | 30.0% bad credit | [archive.ics.uci.edu/dataset/144](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) |
| Synthetic consumer credit (secondary) | 4,000 | 28.6% simulated default | generated in `src/mleval/data.py` from a documented logistic process |

**Access and license.** Both UCI datasets are publicly downloadable
from the UCI Machine Learning Repository without an account and are
distributed under a Creative Commons Attribution 4.0 International
(CC BY 4.0) license; cite the dataset creators and the repository
(see References). The synthetic dataset is generated in code from a
documented logistic process and is labeled synthetic wherever it
appears.

Raw archives are downloaded into the gitignored `data/raw/` by `scripts/download_data.py` and verified against pinned SHA-256 checksums, so a changed upstream file fails loudly instead of silently changing results.

Design choices that affect interpretation:

- **Sensitive attributes are excluded from model features** and used only for fairness slicing: sex and marriage (credit-card data) and personal status/sex (German Credit). Education and age remain features and are also sliced. Correlated proxies remain in the data, so exclusion does not imply fairness.
- Credit-card `PAY_*` repayment-status codes are treated as ordinal numeric severity scores; undocumented education codes (0, 4, 5, 6) are collapsed to `other/unknown` rather than dropped.
- German Credit's documented 5:1 cost matrix (a bad applicant classified as good costs five times the reverse) is reported as cost per applicant at the 0.5 threshold, which is not cost-optimal under that matrix.
- **SVM kernel adapts to scale**: RBF for training sets up to 5,000 rows (German Credit), linear above that (credit-card, 22,500 training rows), because RBF SVM training scales roughly quadratically-to-cubically and cross-validated RBF search at that size was measured infeasible in this environment. The kernel used is recorded in each report. Random forest likewise uses 150 trees instead of 250 on the large dataset, where search refits the forest dozens of times.

## Methods

### Evaluation protocol

1. Stratified 75/25 train/holdout split, seed 42.
2. Each model tuned by randomized search (per-model budgets recorded in the reports; smaller where an estimator is expensive at the dataset's scale) under 5-fold stratified CV on the training split, optimizing ROC-AUC.
3. Tuned models refit on the full training split and evaluated once on the holdout: metrics at threshold 0.5, bootstrap CIs (1,000 resamples), calibration, paired-bootstrap AUC differences, permutation importance and fairness slices for the best model.
4. Holdout results are reported, never used for further tuning. Note "best model" is still selected on the holdout, so its holdout metrics are mildly optimistic as an estimate of future performance; CV scores and paired comparisons are reported alongside for exactly this reason.

Preprocessing: median/mode imputation with missingness indicators, one-hot encoding with unknown-category handling; standardized numeric features winsorized at ±5 SD for scaled models (logistic regression, SVM, MLP) on the public benchmarks, whose monetary amounts are heavy-tailed; tree models receive unscaled features.

## Results — UCI Default of Credit Card Clients (public data)

30,000 clients, 22.1% default rate; holdout n = 7,500. Full output in [`results/credit_card/`](results/credit_card/) (`report.md`, `report.html`, `metrics.json`, figures).

| Model | CV AUC | Holdout AUC (95% CI) | PR-AUC | Accuracy | F1 | Brier | Log loss | ECE |
|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.728 | 0.717 (0.702–0.732) | 0.502 | 0.811 | 0.366 | 0.146 | 0.466 | 0.051 |
| Random forest | 0.782 | 0.774 (0.761–0.787) | 0.552 | 0.820 | 0.474 | 0.135 | 0.431 | 0.014 |
| Gradient boosting | 0.784 | **0.778 (0.765–0.790)** | 0.551 | 0.819 | 0.474 | 0.135 | 0.431 | 0.012 |
| SVM (linear) | 0.724 | 0.713 (0.698–0.728) | 0.498 | 0.810 | 0.367 | 0.146 | 0.467 | 0.047 |
| MLP | 0.771 | 0.771 (0.758–0.784) | 0.541 | 0.819 | 0.481 | 0.136 | 0.434 | 0.016 |

Findings:

- **Non-linear models outperform linear ones here.** Gradient boosting, random forest, and MLP cluster at AUC 0.77–0.78; logistic regression and the linear SVM are at 0.71–0.72. Paired bootstrap: gradient boosting − logistic regression = +0.060 AUC (95% CI [+0.049, +0.072]); gradient boosting − random forest = +0.003 ([0.000, +0.007] in gradient boosting's favor, share of resamples ≤ 0 is 0.035) — the top two are effectively tied, and gradient boosting's edge over the MLP (+0.007, [+0.001, +0.012]) is small.
- **Calibration tracks discrimination**: gradient boosting and random forest have the lowest Brier (0.135) and ECE (0.012–0.014); the linear models are both weaker and worse calibrated (ECE ≈ 0.05), consistent with a mis-specified linear form rather than a pure ranking problem.
- **Permutation importance** (gradient boosting) is dominated by the most recent repayment status `pay_0` (AUC decrease 0.081), then credit limit (0.020) and most recent bill amount (0.014) — recent repayment behavior carries most of the signal, as the dataset's literature reports.
- **Fairness slices (gradient boosting, threshold 0.5).** By sex the model is close: selection rate 0.120 (female, n = 4,517) vs 0.126 (male, n = 2,983), AUC 0.780 vs 0.774, TPR 0.379 vs 0.353 — small gaps, though prevalence also differs (0.212 vs 0.235). By education the gaps are larger and track prevalence: selection rate 0.089 (graduate school) vs 0.149 (high school) vs 0.141 (university), AUC 0.788 / 0.734 / 0.779. The `other/unknown` education group (n = 96, prevalence 0.062, AUC 0.669) is too small and too heterogeneous (collapsed undocumented codes) to interpret beyond flagging it. Education is a model feature here, so these slices partly reflect the model using education and its correlates, not only outcome differences.

![Holdout ROC curves — credit card](results/credit_card/roc_curves.svg)
![Calibration by decile — credit card](results/credit_card/calibration_curves.svg)
![Fairness slices — credit card](results/credit_card/fairness_slices.svg)

## Results — UCI Statlog German Credit (public data)

1,000 applicants, 30.0% bad credit; holdout n = 250, so intervals are wide and rankings are fragile. Full output in [`results/german_credit/`](results/german_credit/).

| Model | CV AUC | Holdout AUC (95% CI) | PR-AUC | Accuracy | F1 | Brier | ECE | Cost/applicant (5:1) |
|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.772 | **0.811 (0.747–0.868)** | 0.655 | 0.772 | 0.521 | 0.157 | 0.074 | 0.932 |
| Random forest | 0.783 | 0.772 (0.707–0.832) | 0.574 | 0.744 | 0.492 | 0.170 | 0.061 | 0.960 |
| Gradient boosting | 0.787 | 0.772 (0.705–0.828) | 0.620 | 0.756 | 0.520 | 0.169 | 0.081 | 0.916 |
| SVM (RBF) | 0.777 | 0.804 (0.740–0.862) | 0.629 | 0.780 | 0.560 | 0.159 | 0.055 | 0.860 |
| MLP | 0.678 | 0.790 (0.728–0.843) | 0.622 | 0.748 | 0.504 | 0.164 | 0.036 | 0.940 |

Findings:

- **No model is clearly best.** Logistic regression has the highest holdout AUC (0.811) but the paired-bootstrap interval against the SVM is [−0.025, +0.039] and against gradient boosting [−0.002, +0.083]; only the gap over random forest (+0.039, [+0.002, +0.075]) excludes zero, and with ten comparisons even that should be read cautiously. CV rankings (gradient boosting and random forest on top) disagree with holdout rankings — at n = 1,000, that disagreement is the central finding.
- **The MLP is unstable at this sample size**: CV AUC 0.678 ± 0.121 across folds, yet 0.790 on the holdout. Small-data neural networks with early stopping are high-variance; the framework surfaces this rather than hiding it behind the holdout number.
- **Cost tells a different story from AUC**: under the provider's 5:1 cost matrix at threshold 0.5, the SVM has the lowest cost per applicant (0.860) despite ranking second by AUC, because it flags more bad applicants (F1 0.560, the highest). A cost-sensitive threshold below 0.5 would likely beat all of these; the framework reports the 0.5 convention and flags it as not cost-optimal.
- **Fairness slices (logistic regression, threshold 0.5)** are diagnostic only at these sizes: personal-status groups in the holdout range from n = 10 (male, divorced/separated; selection rate 0.400) to n = 139 (male, single; 0.165), with female divorced/separated/married at n = 78, selection rate 0.179, AUC 0.834. The attribute conflates sex with marital status and one documented category (female, single) never occurs in the data. By age, under-25s have the highest prevalence (0.521, n = 48) and selection rate (0.271); 35–49 has the lowest selection rate (0.075) and highest within-group AUC (0.876). These gaps mix real prevalence differences, age being a model feature, and small-sample noise — they warrant investigation in a real deployment, not a conclusion here.
- Permutation importance is led by checking-account status (AUC decrease 0.091), loan duration (0.026), and purpose (0.022).

![Holdout ROC curves — German credit](results/german_credit/roc_curves.svg)
![Fairness slices — German credit](results/german_credit/fairness_slices.svg)

## Results — synthetic data (secondary example, simulated)

4,000 simulated loans, 28.6% default rate, original three-model comparison, seed 42. Full output in [`results/synthetic/`](results/synthetic/). This example exists to demonstrate the protocol end-to-end (including missing-value handling) on data with a known generating process; it is not evidence about any real portfolio.

| Model | CV AUC | Holdout AUC (95% CI) | PR-AUC | F1 | Brier | ECE |
|---|---|---|---|---|---|---|
| Logistic regression | 0.779 | 0.785 (0.753–0.815) | 0.636 | 0.436 | 0.159 | 0.040 |
| Random forest | 0.763 | 0.775 (0.742–0.807) | 0.609 | 0.375 | 0.164 | 0.057 |
| Gradient boosting | 0.764 | 0.775 (0.742–0.807) | 0.612 | 0.477 | 0.161 | 0.038 |

Logistic regression performs best, consistent with the logistic data-generating process — a useful reminder that model rankings are properties of the data, not of model complexity. The contrast with the credit-card benchmark (where linear models trail by ~0.06 AUC) is the point of running both.

## Repository layout

```
src/mleval/
  data.py           synthetic dataset + Dataset container with provenance metadata
  datasets.py       public UCI datasets: pinned downloads, parsing, codebooks
  preprocessing.py  shared imputation / scaling / clipping / one-hot pipelines
  models.py         five-model zoo and search spaces (scale-aware SVM/RF)
  metrics.py        discrimination/scoring metrics, bootstrap CIs, cost matrix
  calibration.py    decile calibration tables, ECE, Brier
  comparison.py     paired-bootstrap AUC differences
  fairness.py       per-group slice metrics and disparity summaries
  importance.py     permutation importance on raw columns
  experiment.py     the common evaluation protocol
  report.py         Markdown/HTML/JSON reports and SVG figures
  reproducibility.py  seeds and environment capture
scripts/
  download_data.py  fetch + checksum-verify the public datasets
  run_evaluation.py run one or all benchmarks, write results/<dataset>/
tests/              parsing, metrics, fairness, comparison, zoo, report, smoke runs
results/            generated reports per dataset (public and synthetic separated)
```

## Reproducibility

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt   # tests
python scripts/download_data.py            # optional; runs download on first use
python scripts/run_evaluation.py           # all three datasets
python scripts/run_evaluation.py --dataset german_credit
python -m pytest tests -q   # 21 tests
```

Environment: Python 3.10 or later (`pyproject.toml`); dependencies in
`requirements.txt`, tests in `requirements-dev.txt`. Seed 42 is the
default everywhere — the stratified split, cross-validation folds,
randomized search, bootstrap resamples, permutation importance, and
the synthetic data-generating process all derive from it
(`--seed` overrides it end to end) — and each run records its seed and
environment in `results/<dataset>/metrics.json`. Dataset downloads
are verified against pinned SHA-256 checksums, so a changed upstream
archive fails loudly instead of silently changing results. Exact
reproduction of the committed reports assumes the same seed and
checksum-verified data; library version differences can move
tie-breaking and search draws slightly.

The credit-card benchmark is the slow one (five models tuned by 5-fold CV on 22,500 training rows); German Credit and the synthetic example each take a few minutes on a modest CPU.

## Limitations

- Both public datasets are historical (Taiwan 2005; Deutschmark-era Germany) and from single markets; performance, calibration, and fairness slices do not transfer automatically to a current portfolio or jurisdiction.
- A single stratified holdout is used. German Credit conclusions in particular are fragile at n = 1,000; repeated CV or nested CV would quantify model-selection variance better.
- "Best model" selection on the holdout makes its holdout metrics mildly optimistic; paired comparisons and CV scores mitigate but do not eliminate this.
- Fairness analysis is slice diagnostics on one holdout, not a fairness audit: grouping attributes are coarse (German personal status conflates sex and marital status), some groups are very small, proxies for excluded attributes remain, and no legal or policy criterion is adjudicated.
- The 0.5 threshold is a reporting convention. Under asymmetric costs (German Credit 5:1) or capacity constraints, threshold choice is a decision problem the framework reports inputs for, not a default it endorses.
- Hyperparameter search budgets are modest and randomized; results are "well-tuned under a stated budget," not globally optimal configurations.
- Calibration is assessed, not repaired, for non-SVM models; Platt/isotonic recalibration on a validation split is a natural extension.

## References

- Yeh, I.-C. & Lien, C.-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480. Dataset: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- Hofmann, H. (1994). Statlog German Credit Data. UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77 — https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data
- Platt, J. C. (1999). Probabilistic outputs for support vector
  machines and comparisons to regularized likelihood methods.
  *Advances in Large Margin Classifiers*, MIT Press.
- Breiman, L. (2001). Random forests. *Machine Learning* 45, 5–32.
- Friedman, J. H. (2001). Greedy function approximation: a gradient
  boosting machine. *Annals of Statistics* 29(5), 1189–1232.
- Pedregosa, F. et al. (2011). Scikit-learn: machine learning in
  Python. *Journal of Machine Learning Research* 12, 2825–2830.

## Citation

If you use this work, please cite it as below (see also
[`CITATION.cff`](CITATION.cff)), and cite the UCI dataset creators
above for the benchmark data:

```bibtex
@software{khubaib_ml_model_evaluation_framework_2026,
  author  = {Khubaib, Ahmed},
  title   = {Machine Learning Model Evaluation Framework},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/ahmedkhubaib47/ml-model-evaluation-framework}
}
```

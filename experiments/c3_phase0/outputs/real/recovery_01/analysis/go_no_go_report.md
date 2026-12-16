# C3 Phase 0 — Analysis report

**Decision: NO-GO**

Data source: `real`.

- Valid pairs: 600 / 600
- Complete forks: 200 / 200
- Episodes: 30
- Results SHA-256: `eb3531a1d9ffdfd6ee14866de85e33e09b5610c59f4b3a733cf736777af302cf`
- Config SHA-256: `6539e7cec3ade03b5934f43385cee46981b444a6ac1eeb7f8c5feffaf5087c1c`
- Provenance: Manifest, fork checksum, sanity checksum and result/fork identity checked.

## RQ1: Heterogeneity

| Speed | N | Mean | SD | Variance | Median | Cluster CI | Positive | Zero | Negative |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| slow | 200 | -0.034655 | 0.22246 | 0.04949 | -0.01 | [-0.077982, 0.011312] | 33.5% | 8.5% | 58.0% |
| medium | 200 | -0.061943 | 0.25959 | 0.067389 | -0.03 | [-0.10389, -0.018036] | 33.0% | 7.5% | 59.5% |
| fast | 200 | -0.10538 | 0.30652 | 0.093957 | -0.06 | [-0.14784, -0.058246] | 26.5% | 7.0% | 66.5% |

Mean CI: 95% episode-cluster percentile bootstrap, 2000 replicates. Descriptive zero tolerance 1e-08; prediction uses strict Delta V > 0. Quantiles in summary_statistics.csv.

![Violin](delta_v_violin.png)

![Histogram](delta_v_histogram.png)

## RQ2: Speed sensitivity

Only complete three-speed forks enter paired tests. Positive slower-minus-faster contrast means a decline. Episode-level tests use within-episode mean differences (equal episode weighting); bootstrap and fork-weighted contrast weight forks equally.

| Contrast | Episode N | Fork-weighted decline | Episode mean decline | Cluster CI | Wilcoxon p (Holm) | Paired t p (Holm) | Cohen dz |
|---|---:|---:|---:|---|---:|---:|---:|
| slow - medium | 30 | 0.027287 | 0.024039 | [-0.0010688, 0.051264] | 0.02085 | 0.056498 | 0.36269 |
| slow - fast | 30 | 0.070727 | 0.066238 | [0.021539, 0.11961] | 0.009669 | 0.011974 | 0.54215 |
| medium - fast | 30 | 0.043439 | 0.042199 | [0.016404, 0.073769] | 0.009669 | 0.011974 | 0.57099 |

Two-sided tests; Holm separately within three planned contrasts for each outcome, test and unit. Fork-level p-values are exploratory; component tests are secondary and not adjusted across outcomes. A mechanically increased waiting penalty can cause a decline without reduced progress; this protocol cannot isolate pure reasoning or humanoid-specific causality.

![Speed](speed_sensitivity.png)

![Components](score_decomposition.png)

## RQ3: Predictive value

| Scope | Feature | Spearman rho | N |
|---|---|---:|---:|
| slow | U_t | 0.039068 | 200 |
| slow | E_t | 0.027421 | 200 |
| slow | distance_m | 0.014157 | 200 |
| slow | same_room | 0.049302 | 200 |
| medium | U_t | -0.06371 | 200 |
| medium | E_t | 0.021924 | 200 |
| medium | distance_m | 0.037684 | 200 |
| medium | same_room | 0.017572 | 200 |
| fast | U_t | -0.02641 | 200 |
| fast | E_t | -0.0087139 | 200 |
| fast | distance_m | 0.11414 | 200 |
| fast | same_room | -0.010638 | 200 |
| pooled | U_t | -0.0078299 | 600 |
| pooled | E_t | 0.01718 | 600 |
| pooled | distance_m | 0.045084 | 600 |
| pooled | same_room | 0.030961 | 600 |

Marginal Spearman p-values are exploratory, not cluster-adjusted. Unknown room is missing, not false.

| Predictor | Slow | Medium | Fast | Pooled (+ k) |
|---|---:|---:|---:|---:|
| U | 0.32869 | 0.43521 | 0.40033 | 0.44185 |
| E | 0.31332 | 0.36499 | 0.397 | 0.43717 |
| distance | 0.35596 | 0.36211 | 0.44141 | 0.42774 |
| same_room | 0.4977 | 0.44346 | 0.53151 | 0.53231 |
| D | 0.41735 | 0.41604 | 0.53613 | 0.50458 |
| E_D | 0.39743 | 0.39015 | 0.50777 | 0.49 |
| U_E_D | 0.39895 | 0.42843 | 0.49506 | 0.49239 |

AUROC uses held-out episode-group probabilities; imputation and scaling fitted on training only. Single-class test-fold AUROC is NA, not 0.5. Overall OOF AUROC requires full prediction coverage and both classes. Pooled model includes k; it is not the feature-only incremental effect. Selecting the maximum AUROC is exploratory and optimistic; no independent test set or nested selection.

![Predictors](predictor_comparison.png)

## Quality gate

| Criterion | Observed | Required | Status |
|---|---:|---:|---|
| Complete forks | 200 | 180 | PASS |
| Episodes among complete forks | 30 | 20 | PASS |
| Valid pair fraction | 1 | 0.9 | PASS |
| Finite required measurements | True | True | PASS |
| Verified collection and branch replay flags | True | True | PASS |
| Active humanoid preflight | True | True | PASS |

## Signal gate

| Criterion | Observed | Threshold | Status |
|---|---:|---:|---|
| Max SD (matched forks) | 0.30652 | >= 0.03 | PASS |
| Joint positive/negative threshold ratio | 3.35 | >= 1.0 | PASS |
| Slow-fast mean decline | 0.070727 | >= 0.02 | PASS |
| Episode slow-fast Holm Wilcoxon p | 0.009669 | < 0.05 | PASS |
| Best grouped OOF AUROC | 0.53613 | >= 0.6 | FAIL |

Joint ratio >= 1 requires both sign proportions to meet thresholds at the same speed. Quality failure or undefined necessary statistics yields INCONCLUSIVE. These thresholds are exploratory.

## Reproduction and limitations

- Descriptions, correlations and CV use all valid rows; paired tests and heterogeneity gates use complete forks. No missing pairs are imputed.
- CV assignments and probabilities: cv_fold_audit.csv and oof_predictions.csv.
- Logged replay and exported state verification do not establish equality of all hidden physics state.
- No live H200/Habitat/vLLM verification.
- Synthetic fixtures use replay flags only for schema compatibility, never as replay evidence.

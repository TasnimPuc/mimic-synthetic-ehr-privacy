# Results — Synthetic EHR and membership inference (MIMIC-IV)

**Real table:** 94,458 adult ICU stays (full MIMIC-IV), 29 mixed-type columns (demographics, unit,
admission type, first-day vitals/labs/SOFA/GCS/urine/weight, ICU LOS, in-hospital death). Split by patient:
train / members 37,665 · holdout / non-members 18,952 · attacker reference 18,910 ·
test 18,931. Generators see **only** the training split.

**Generators:** Gaussian copula (baseline) · TVAE · CTGAN (both after 25, 100, 300 epochs).
Anchor row "Copy of training data" = releasing the real records (worst case).

## Privacy — can an attacker tell who was in the training data?
`mia_auc_*`: membership-inference AUC with 10,000 members + 10,000 non-members (0.5 = no leak,
1.0 = full leak). `mia_tpr_at_1pct_fpr`: members caught when only 1% of non-members are falsely accused (strongest of
the two attacks). `dcr_closer_to_train`: share of synthetic rows closer to a training row than to an equally large set
of unseen patients (≈ 0.5 is ideal). `exact_match_rate`: synthetic rows identical to a training row.

| generator | epochs | mia_auc_dcr | mia_auc_density | mia_tpr_at_1pct_fpr | dcr_closer_to_train | exact_match_rate |
|---|---|---|---|---|---|---|
| Gaussian copula | – | 0.500 | 0.496 | 0.010 | 0.503 | 0.000 |
| TVAE | 25 | 0.499 | 0.494 | 0.010 | 0.489 | 0.000 |
| TVAE | 100 | 0.497 | 0.490 | 0.013 | 0.515 | 0.000 |
| TVAE | 300 | 0.500 | 0.495 | 0.011 | 0.511 | 0.000 |
| CTGAN | 25 | 0.499 | 0.497 | 0.011 | 0.471 | 0.000 |
| CTGAN | 100 | 0.500 | 0.498 | 0.012 | 0.496 | 0.000 |
| CTGAN | 300 | 0.501 | 0.498 | 0.011 | 0.503 | 0.000 |
| Copy of training data | – | 1.000 | 0.606 | 1.000 | 0.757 | 1.000 |

## Utility and fidelity
`tstr_auroc`: XGBoost for in-hospital death trained on synthetic and tested on real test patients. Trained on the real
training data instead (TRTR): **0.891**. `detection_auc`: a classifier separating real from synthetic
(0.5 = indistinguishable). `ks_mean` / `tvd_mean`: marginal differences of continuous / categorical columns.
`corr_diff`: mean absolute difference of pairwise correlations.

| generator | epochs | tstr_auroc | detection_auc | ks_mean | tvd_mean | corr_diff | missing_rate_diff |
|---|---|---|---|---|---|---|---|
| Gaussian copula | – | 0.783 | 0.870 | 0.010 | 0.009 | 0.026 | 0.001 |
| TVAE | 25 | 0.824 | 1.000 | 0.229 | 0.156 | 0.131 | 0.010 |
| TVAE | 100 | 0.817 | 1.000 | 0.201 | 0.126 | 0.114 | 0.012 |
| TVAE | 300 | 0.823 | 1.000 | 0.192 | 0.161 | 0.117 | 0.011 |
| CTGAN | 25 | 0.661 | 1.000 | 0.283 | 0.115 | 0.126 | 0.030 |
| CTGAN | 100 | 0.784 | 1.000 | 0.201 | 0.174 | 0.148 | 0.016 |
| CTGAN | 300 | 0.737 | 1.000 | 0.183 | 0.103 | 0.145 | 0.026 |
| Copy of training data | – | 0.891 | 0.510 | 0.008 | 0.008 | 0.009 | 0.001 |

![trade-off](figures/privacy_utility.png)
![KS](figures/ks_per_column.png)

---
Synthetic rows are not published: low membership-inference AUC alone does not prove that a release is safe.
No differential-privacy guarantee is claimed. Runtime 28.6 min. Aggregate results only; no
patient-level data, synthetic data or model weights in this repo.

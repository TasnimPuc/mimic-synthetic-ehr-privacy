from __future__ import annotations

import shutil
from pathlib import Path

from .metrics import md


def build(out: Path, res, s: dict) -> str:
    rep = out / "report"
    (rep / "figures").mkdir(parents=True, exist_ok=True)
    for f in (out / "figures").glob("*.png"):
        shutil.copy(f, rep / "figures" / f.name)
    for f in (out / "tables").glob("*.csv"):
        shutil.copy(f, rep / f.name)
    c = s["config"]
    res = res.assign(epochs=res.epochs.map(lambda v: "–" if v != v else str(int(v))))
    priv = ["generator", "epochs", "mia_auc_dcr", "mia_auc_density", "mia_tpr_at_1pct_fpr", "dcr_closer_to_train",
            "exact_match_rate"]
    util = ["generator", "epochs", "tstr_auroc", "detection_auc", "ks_mean", "tvd_mean", "corr_diff", "missing_rate_diff"]
    p = s["parts"]
    text = f"""# Results — Synthetic EHR and membership inference (MIMIC-IV)

**Real table:** {s['stays']:,} adult ICU stays (full MIMIC-IV), {s['columns']} mixed-type columns (demographics, unit,
admission type, first-day vitals/labs/SOFA/GCS/urine/weight, ICU LOS, in-hospital death). Split by patient:
train / members {p['train']:,} · holdout / non-members {p['holdout']:,} · attacker reference {p['reference']:,} ·
test {p['test']:,}. Generators see **only** the training split.

**Generators:** Gaussian copula (baseline) · TVAE · CTGAN (both after {', '.join(map(str, c['snapshot_epochs']))} epochs).
Anchor row "Copy of training data" = releasing the real records (worst case).

## Privacy — can an attacker tell who was in the training data?
`mia_auc_*`: membership-inference AUC with {c['n_attack']:,} members + {c['n_attack']:,} non-members (0.5 = no leak,
1.0 = full leak). `mia_tpr_at_1pct_fpr`: members caught when only 1% of non-members are falsely accused (strongest of
the two attacks). `dcr_closer_to_train`: share of synthetic rows closer to a training row than to an equally large set
of unseen patients (≈ 0.5 is ideal). `exact_match_rate`: synthetic rows identical to a training row.

{md(res[priv])}

## Utility and fidelity
`tstr_auroc`: XGBoost for in-hospital death trained on synthetic and tested on real test patients. Trained on the real
training data instead (TRTR): **{s['trtr_auroc']:.3f}**. `detection_auc`: a classifier separating real from synthetic
(0.5 = indistinguishable). `ks_mean` / `tvd_mean`: marginal differences of continuous / categorical columns.
`corr_diff`: mean absolute difference of pairwise correlations.

{md(res[util])}

![trade-off](figures/privacy_utility.png)
![KS](figures/ks_per_column.png)

---
Synthetic rows are not published: low membership-inference AUC alone does not prove that a release is safe.
No differential-privacy guarantee is claimed. Runtime {s['runtime_min']} min. Aggregate results only; no
patient-level data, synthetic data or model weights in this repo.
"""
    (rep / "REPORT.md").write_text(text, encoding="utf-8")
    return text

"""MIMIC-IV tabular subset: one row per adult ICU stay with first-day summaries (mimic-code derived concepts)."""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL = ["gender", "first_careunit", "admission_type", "hospital_expire_flag"]
CONTINUOUS = ["admission_age", "los_icu", "heart_rate_mean", "heart_rate_max", "sbp_min", "mbp_mean", "resp_rate_mean",
              "temperature_max", "spo2_min", "glucose_max", "hemoglobin_min", "platelets_min", "wbc_max",
              "bicarbonate_min", "bun_max", "creatinine_max", "sodium_min", "potassium_max", "aniongap_max", "inr_max",
              "bilirubin_total_max", "sofa", "gcs_min", "urineoutput", "weight"]
_V = ["heart_rate_mean", "heart_rate_max", "sbp_min", "mbp_mean", "resp_rate_mean", "temperature_max", "spo2_min",
      "glucose_max"]
_L = ["hemoglobin_min", "platelets_min", "wbc_max", "bicarbonate_min", "bun_max", "creatinine_max", "sodium_min",
      "potassium_max", "aniongap_max", "inr_max", "bilirubin_total_max"]


def sql(cfg) -> str:
    return f"""
SELECT d.subject_id, d.stay_id, d.gender, i.first_careunit, a.admission_type,
  CAST(d.hospital_expire_flag AS STRING) AS hospital_expire_flag,
  d.admission_age, d.los_icu,
  {", ".join(f"v.{c}" for c in _V)},
  {", ".join(f"l.{c}" for c in _L)},
  s.sofa, g.gcs_min, u.urineoutput, w.weight
FROM {{derived}}.icustay_detail d
JOIN {{icu}}.icustays i ON i.stay_id = d.stay_id
JOIN {{hosp}}.admissions a ON a.hadm_id = d.hadm_id
LEFT JOIN {{derived}}.first_day_vitalsign v ON v.stay_id = d.stay_id
LEFT JOIN {{derived}}.first_day_lab l ON l.stay_id = d.stay_id
LEFT JOIN {{derived}}.first_day_sofa s ON s.stay_id = d.stay_id
LEFT JOIN {{derived}}.first_day_gcs g ON g.stay_id = d.stay_id
LEFT JOIN {{derived}}.first_day_urine_output u ON u.stay_id = d.stay_id
LEFT JOIN {{derived}}.first_day_weight w ON w.stay_id = d.stay_id
WHERE d.admission_age >= {cfg.min_age}
"""


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates("stay_id").reset_index(drop=True)
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).replace({"None": "unknown", "nan": "unknown", "<NA>": "unknown"})
    for c in CONTINUOUS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df


def split(df: pd.DataFrame, cfg) -> dict:
    """By patient: train (members) / holdout (non-members) / reference (attacker's population sample) / test."""
    u = (pd.util.hash_pandas_object(df.subject_id.astype(str) + f"|{cfg.seed}", index=False).to_numpy() % 10_000) / 10_000
    edges = np.cumsum(cfg.split)
    part = np.select([u < edges[0], u < edges[1], u < edges[2]], ["train", "holdout", "reference"], "test")
    cols = CATEGORICAL + CONTINUOUS
    return {p: df.loc[part == p, cols].reset_index(drop=True) for p in ("train", "holdout", "reference", "test")}

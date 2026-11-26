"""Project-specific texts for tools/build_notebook.py."""
ACCELERATOR = "nvidiaTeslaT4"
PROBES = ["mimiciv_3_1_derived.icustay_detail", "mimiciv_derived.icustay_detail", "mimiciv_3_1_icu.icustays",
          "mimiciv_icu.icustays"]

INTRO = """# 🔐 Synthetic EHR + Membership Inference — MIMIC-IV (Kaggle)

Trains **Gaussian copula, TVAE and CTGAN** on a MIMIC-IV ICU table (all adult stays, ~30 mixed-type columns). It then
asks two questions: **is the synthetic data useful** (train on synthetic, test on real), and **does it leak who was in
the training data** (membership-inference attacks, distance to closest record)?

**Before Run All**
1. Accelerator **GPU T4** · Internet **On**.
2. Add-ons → **Google Cloud Services** → attach the Google account with PhysioNet BigQuery access → tick
   **BigQuery** and **Cloud Storage**.
3. Set `project_id` in the Config cell. The `mimiciv_derived` (mimic-code) dataset must be visible in BigQuery.

**Resume:** the real table (Parquet), the fitted transformer and every generator checkpoint (networks + optimizers +
position inside the epoch + snapshots) are kept in a private bucket
(`gs://<project_id>-mimic-ckpt/mimic-synthetic-ehr-privacy/`). If the session stops, **Run All** again.

Pipeline (~30–60 min on T4): BigQuery → 4-way patient split → transformer → copula → TVAE → CTGAN → privacy / utility /
fidelity for every snapshot → report. Synthetic rows are never saved to disk or published."""

CONFIG = """import sys
sys.path.insert(0, "/kaggle/working/repo")
from src.config import Config

cfg = Config(
    project_id="mimic-cxr-training",   # <-- your GCP project ID (billing + BigQuery); bucket is created automatically
    work_dir="/kaggle/working/synth",
    generators=("gaussian_copula", "tvae", "ctgan"),
    tvae_epochs=300, ctgan_epochs=300,
    snapshot_epochs=(25, 100, 300),    # evaluate privacy/utility after these epochs
    n_attack=10_000,                   # members + the same number of non-members for the attacks
    run_name="main",                   # change to start a fresh set of checkpoints
)
cfg"""

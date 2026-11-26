from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Config:
    # --- data: MIMIC-IV ICU stays (one row each, ~30 mixed-type columns), full cohort ---
    hosp_dataset: str = ""
    icu_dataset: str = ""
    derived_dataset: str = ""
    min_age: int = 18
    outcome: str = "hospital_expire_flag"     # target for TSTR utility
    split: tuple = (0.4, 0.2, 0.2, 0.2)      # train (members) / holdout (non-members) / reference (attacker) / test
    seed: int = 42

    # --- data transformer (CTGAN-style mode-specific normalisation) ---
    gmm_components: int = 10
    gmm_fit_rows: int = 50_000               # rows used to FIT each Gaussian mixture (all rows are transformed)

    # --- generators ---
    generators: tuple = ("gaussian_copula", "tvae", "ctgan")
    snapshot_epochs: tuple = (25, 100, 300)  # privacy-utility trade-off over training length
    tvae_epochs: int = 300
    tvae_batch: int = 500
    tvae_lr: float = 1e-3
    tvae_dims: tuple = (128, 128)
    tvae_latent: int = 128
    ctgan_epochs: int = 300
    ctgan_batch: int = 500
    ctgan_pac: int = 10
    ctgan_g_dims: tuple = (256, 256)
    ctgan_d_dims: tuple = (256, 256)
    ctgan_embedding: int = 128
    ctgan_lr: float = 2e-4
    ctgan_gp: float = 10.0

    # --- privacy / utility evaluation ---
    n_attack: int = 10_000                   # members + the same number of non-members
    knn_k: int = 5
    xgb_rounds: int = 300

    # --- outputs + checkpoints (private GCS bucket, auto-created) ---
    work_dir: str = "/kaggle/working/synth"
    cache_dir: str = "/tmp/synth_cache"
    project_id: str = ""
    bucket: str = ""
    bucket_location: str = "US"
    gcs_prefix: str = "mimic-synthetic-ehr-privacy"
    run_name: str = "main"
    local_store: str = ""
    ckpt_every_min: float = 5.0
    device: str = ""

    def datasets(self) -> dict:
        return {"hosp": (self.hosp_dataset, ["mimiciv_3_1_hosp", "mimiciv_hosp", "mimiciv_2_2_hosp"], "admissions"),
                "icu": (self.icu_dataset, ["mimiciv_3_1_icu", "mimiciv_icu", "mimiciv_2_2_icu"], "icustays"),
                "derived": (self.derived_dataset, ["mimiciv_3_1_derived", "mimiciv_derived", "mimiciv_2_2_derived"],
                            "icustay_detail")}

    def to_dict(self):
        return asdict(self)

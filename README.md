# Synthetic EHR + Membership Inference — MIMIC-IV 🔐

![repo health](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/TasnimPuc/bd-rooftop-solar-calculator/main/.github/health/badge.json)

Synthetic data is often presented as "safe to share". This repo measures that claim. It trains three generators
(**Gaussian copula, TVAE, CTGAN**) on a MIMIC-IV ICU table and checks two things:

1. **Utility:** does a model trained on synthetic patients still work on real ones?
2. **Privacy:** can an attacker holding the synthetic data tell **who was in the training data**?

It also tracks how this **privacy–utility trade-off changes with longer training**.

## Data
All adult ICU stays in MIMIC-IV (BigQuery, mimic-code `derived` concepts), one row per stay, ~30 mixed-type columns:
sex, ICU unit, admission type, age, first-day vitals and labs, SOFA, GCS, urine output, weight, ICU LOS and in-hospital
death. Missing values are kept and modelled.

**Split by patient:** train 40% (*members*: the only data the generators see) · holdout 20% (*non-members*) ·
reference 20% (the attacker's population sample) · test 20% (utility).

## Generators
All three are written in plain PyTorch, so training can be checkpointed and resumed.

- **Gaussian copula:** empirical marginals plus Gaussian dependence. A fast baseline.
- **TVAE:** variational autoencoder for tables (Xu et al., NeurIPS 2019).
- **CTGAN:** conditional WGAN-GP with mode-specific normalisation (Bayesian GMM), training-by-sampling and a PacGAN
  discriminator (Xu et al., NeurIPS 2019).

TVAE and CTGAN are evaluated after 25, 100 and 300 epochs.

## Evaluation
| | Metric |
|---|---|
| **Privacy** | Membership-inference AUC for two attacks: distance to closest synthetic record, and a kNN density-ratio attack in the style of DOMIAS (van Breugel et al., 2023). Also TPR at 1% FPR, the share of synthetic rows closer to training than to unseen patients (DCR), and the exact-copy rate |
| **Utility** | TSTR: XGBoost for in-hospital death trained on synthetic data and tested on real patients, compared with TRTR |
| **Fidelity** | KS per continuous column, TVD per categorical column, correlation difference, missing-rate difference, and the AUC of a real-vs-synthetic detector |
| **Anchor** | "Copy of training data": releasing the real records. The attacks must catch this, and the tests check that they do |

## Run on Kaggle (~30–60 min on one T4)
1. Import `notebooks/kaggle_run.ipynb`. Set Accelerator **GPU T4** and Internet **On**.
2. Add-ons → **Google Cloud Services**: attach the account that has PhysioNet BigQuery access and tick **BigQuery** +
   **Cloud Storage**.
3. Set `project_id` in the Config cell, then **Run All**. At the end, unzip `results_for_github.zip` here as `results/`.

### Fast and resumable
- **BigQuery runs once.** The real table is exported as Parquet into a private, auto-created bucket
  (`gs://<project_id>-mimic-ckpt/mimic-synthetic-ehr-privacy/`). The fitted transformer is cached there too.
- **Training continues where it stopped.** Networks, optimizers, RNG and the *position inside the epoch* are saved
  every few minutes, and snapshots are saved at the listed epochs. The batch sampling of every step depends only on
  (seed, epoch, step), so a resumed run gives the same model as an uninterrupted one (tested).

## Outputs
`results/REPORT.md` with privacy, utility and fidelity tables, the trade-off plot and KS per column. `tvae.pth` and
`ctgan.pth` (with the transformer) are written to `/kaggle/working/synth/model/` and your bucket. **No synthetic rows
and no weights are published.** A generator can leak its training data, which is exactly what this repo measures.

## Local tests / CI
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
python -m pytest -q            # real SQL on DuckDB, transformer round-trip, CTGAN mid-epoch resume = exact,
                               # attacks must detect a copy of the training data, full pipeline + second session
python tools/build_notebook.py # regenerate the Kaggle notebook after editing src/
```

## Data, privacy and licence
- **MIMIC-IV:** Johnson A. et al., *Scientific Data* 10, 1 (2023). This is credentialed PhysioNet data: you need your
  own credentialing, CITI training and a signed DUA.
- This repository contains **code and aggregate metrics only**. No data is sent to any online LLM API.
- Code: MIT licence.

**Limitation:** no differential-privacy guarantee is claimed. Passing these attacks does not prove a release is safe:
stronger attacks, for example shadow models or attackers with partial records, could do better.

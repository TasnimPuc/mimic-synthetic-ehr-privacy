"""End-to-end on synthetic MIMIC-IV-shaped tables: real SQL on DuckDB, transformer round-trip, all generators with
snapshots, membership-inference sanity (a copy of the training data MUST be detected), and exact resume."""
import duckdb
import numpy as np
import pandas as pd
import pytest
import torch

from src import cohort, generators as gen
from src.bq import DuckDBSource
from src.config import Config
from src.store import LocalStore
from src.transformer import DataTransformer


def _tables(n=2400, seed=0):
    r = np.random.default_rng(seed)
    sid = np.arange(n) + 30_000_000
    subj = (np.arange(n) // 2) + 10_000_000                       # some patients have 2 stays
    hadm = np.arange(n) + 20_000_000
    age = r.integers(18, 92, n).astype(float)
    sofa = np.clip(r.poisson(4, n) + (age > 70) * 2, 0, 24)
    death = (r.random(n) < 1 / (1 + np.exp(-(-3.5 + 0.3 * sofa)))).astype(int)
    det = pd.DataFrame({"subject_id": subj, "hadm_id": hadm, "stay_id": sid, "gender": r.choice(["F", "M"], n),
                        "admission_age": age, "hospital_expire_flag": death, "los_icu": r.gamma(2, 1.5, n)})
    det.loc[:9, "admission_age"] = 16                                  # minors -> excluded
    icu = pd.DataFrame({"stay_id": sid, "first_careunit": r.choice(["MICU", "SICU", "CVICU", "Neuro SICU"], n)})
    adm = pd.DataFrame({"hadm_id": hadm, "admission_type": r.choice(["EW EMER.", "URGENT", "ELECTIVE"], n)})
    vit = pd.DataFrame({"stay_id": sid, **{c: r.normal(80, 15, n) for c in cohort._V}})
    lab = pd.DataFrame({"stay_id": sid, **{c: np.where(r.random(n) < .1, np.nan, r.lognormal(1, .4, n)) for c in cohort._L}})
    lab["creatinine_max"] = np.round(lab.creatinine_max, 1)
    return {"derived": dict(icustay_detail=det, first_day_vitalsign=vit, first_day_lab=lab,
                            first_day_sofa=pd.DataFrame({"stay_id": sid, "sofa": sofa}),
                            first_day_gcs=pd.DataFrame({"stay_id": sid, "gcs_min": r.integers(3, 16, n)}),
                            first_day_urine_output=pd.DataFrame({"stay_id": sid, "urineoutput": r.gamma(3, 500, n)}),
                            first_day_weight=pd.DataFrame({"stay_id": sid, "weight": r.normal(80, 15, n)})),
            "icu": dict(icustays=icu), "hosp": dict(admissions=adm)}


def _source(store):
    con = duckdb.connect()
    for schema, ts in _tables().items():
        con.execute(f"CREATE SCHEMA {schema}")
        for name, df in ts.items():
            con.register("tmp_df", df)
            con.execute(f"CREATE TABLE {schema}.{name} AS SELECT * FROM tmp_df")
            con.unregister("tmp_df")
    return DuckDBSource(con, {"derived": "derived", "icu": "icu", "hosp": "hosp"}, store)


def _cfg(tmp, work="o", **kw):
    base = dict(work_dir=str(tmp / work), cache_dir=str(tmp / f"cache_{work}"), local_store=str(tmp / "bucket"),
                gmm_components=4, gmm_fit_rows=2000, snapshot_epochs=(2, 4), tvae_epochs=4, ctgan_epochs=4,
                tvae_batch=100, ctgan_batch=100, tvae_dims=(32, 32), tvae_latent=16, ctgan_g_dims=(32, 32),
                ctgan_d_dims=(32, 32), ctgan_embedding=16, n_attack=300, xgb_rounds=30, device="cpu")
    base.update(kw)
    return Config(**base)


def test_sql_and_transformer_roundtrip(tmp_path):
    cfg = _cfg(tmp_path)
    df = cohort.clean(_source(LocalStore(cfg.local_store, cfg.gcs_prefix)).df(cohort.sql(cfg)))
    assert len(df) == 2400 - 10 and df.stay_id.is_unique
    parts = cohort.split(df, cfg)
    assert sum(len(v) for v in parts.values()) == len(df)
    tr = DataTransformer(4, 2000, 0).fit(parts["train"], cohort.CATEGORICAL, cohort.CONTINUOUS)
    X = tr.transform(parts["train"])
    assert X.shape[1] == tr.dim and np.isfinite(X).all()
    back = tr.inverse(X)
    for c in cohort.CATEGORICAL:
        assert (back[c].to_numpy() == parts["train"][c].astype(str).to_numpy()).all()
    for c in ("admission_age", "sofa"):
        assert np.allclose(back[c], parts["train"][c], atol=1.0)           # integer columns round-trip
    assert (back.creatinine_max.isna() == parts["train"].creatinine_max.isna()).all()   # missingness kept


def test_ctgan_mid_epoch_resume_is_exact(tmp_path):
    cfg = _cfg(tmp_path, ctgan_batch=50)
    df = cohort.clean(_source(LocalStore(cfg.local_store, cfg.gcs_prefix)).df(cohort.sql(cfg)))
    train = cohort.split(df, cfg)["train"]
    tr = DataTransformer(4, 2000, 0).fit(train, cohort.CATEGORICAL, cohort.CONTINUOUS)
    Xtr = tr.transform(train)
    X = torch.from_numpy(Xtr)
    cs = gen.CondSampler(tr, Xtr)

    class Crash(Exception):
        pass

    def make(bucket, crash_at=None):
        torch.manual_seed(0)
        nets = gen.ctgan_nets(cfg, tr.dim, cs.dim)
        opts = {"G": torch.optim.Adam(nets["G"].parameters(), 2e-4, betas=(.5, .9)),
                "D": torch.optim.Adam(nets["D"].parameters(), 2e-4, betas=(.5, .9))}

        def fn(ep, s):
            if crash_at == (ep, s):
                raise Crash
            return gen.ctgan_step(nets, opts, X, np.random.default_rng([0, ep, s]), cs, tr.spans, cfg, torch.device("cpu"))
        ck = gen.Checkpointer(LocalStore(tmp_path / bucket), "k", tmp_path / f"l_{bucket}_{crash_at is None}")
        return nets, opts, fn, ck
    nets, opts, fn, ck = make("a")
    gen.train_resumable("ref", nets, opts, 3, 6, fn, ck, (2,), every_min=0)
    nets2, opts2, fn2, ck2 = make("b", crash_at=(1, 3))
    with pytest.raises(Crash):
        gen.train_resumable("x", nets2, opts2, 3, 6, fn2, ck2, (2,), every_min=0)
    nets3, opts3, fn3, ck3 = make("b")                                       # new session, same bucket
    gen.train_resumable("x", nets3, opts3, 3, 6, fn3, ck3, (2,), every_min=0)
    for a, b in zip(nets["G"].state_dict().values(), nets3["G"].state_dict().values()):
        assert torch.allclose(a.float(), b.float(), atol=1e-5)


def test_pipeline_privacy_sanity_and_resume(tmp_path):
    from src.pipeline import run
    cfg = _cfg(tmp_path)
    s = run(cfg, source=_source(LocalStore(cfg.local_store, cfg.gcs_prefix)))
    r = pd.DataFrame(s["results"])
    copy = r[r.generator == "Copy of training data"].iloc[0]
    assert copy.exact_match_rate == 1.0 and copy.mia_auc_dcr > 0.95             # attack catches a plain copy
    assert {"Gaussian copula", "TVAE", "CTGAN"} <= set(r.generator)
    assert set(r[r.generator == "CTGAN"].epochs) == {2, 4}
    syn = r[r.generator != "Copy of training data"]
    assert (syn.mia_auc_dcr < copy.mia_auc_dcr).all() and (syn.exact_match_rate < 0.5).all()
    assert "Privacy" in (tmp_path / "o" / "report" / "REPORT.md").read_text()
    s2 = run(_cfg(tmp_path, "o2"), source=_source(LocalStore(cfg.local_store, cfg.gcs_prefix)))
    r2 = pd.DataFrame(s2["results"])
    assert np.allclose(r.tstr_auroc.to_numpy(), r2.tstr_auroc.to_numpy(), equal_nan=True)
    assert np.allclose(r.mia_auc_dcr.to_numpy(), r2.mia_auc_dcr.to_numpy())


def test_notebook_steps(tmp_path):
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    from nbsteps import exec_steps
    cfg = _cfg(tmp_path, generators=("gaussian_copula", "tvae"))
    ns = exec_steps(root / "src" / "pipeline.py", cfg, source=_source(LocalStore(cfg.local_store, cfg.gcs_prefix)))
    assert ns["result"]["stays"] > 2000

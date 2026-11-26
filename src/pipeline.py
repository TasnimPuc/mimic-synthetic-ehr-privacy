"""BigQuery (MIMIC-IV ICU stays, full) -> 4-way patient split -> data transformer -> Gaussian copula / TVAE / CTGAN
(resumable, snapshots) -> membership inference + DCR, TSTR utility, fidelity per snapshot -> report + .pth (bucket only)."""
from __future__ import annotations

import hashlib
import json
import logging
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import cohort, evaluate, generators as gen
from .bq import BigQuerySource, materialize, read
from .config import Config
from .metrics import md
from .trainer import Checkpointer
from .transformer import DataTransformer

log = logging.getLogger("synth")


def run(cfg: Config, source=None) -> dict:
    t0 = time.time()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    for noisy in ("google", "urllib3", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    out = Path(cfg.work_dir)
    for sub in ("figures", "model", "report", "tables"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    from .store import make_store
    store = make_store(cfg)
    src = source or BigQuerySource(cfg, store, cfg.datasets())
    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    log.info("device: %s | bucket: %s", device, store.uri())

    # %% Real table from BigQuery | All adult ICU stays in MIMIC-IV, one row each: demographics, unit, admission type, first-day vitals/labs/SOFA/GCS/urine/weight, ICU LOS and in-hospital death. Cached as Parquet in your bucket.
    # show: pd.Series({"ICU stays": len(df), "columns": len(cohort.CATEGORICAL + cohort.CONTINUOUS), "in-hospital death": f"{(df.hospital_expire_flag == '1').mean():.1%}"})
    df = cohort.clean(read(materialize(src, store, "synth_table", cohort.sql(cfg), cfg.cache_dir)))

    # %% Patient split + data transformer | train = members (generators see only these) · holdout = non-members · reference = the attacker's population sample · test = utility. The CTGAN-style transformer is cached in the bucket.
    # show: pd.Series({k: len(v) for k, v in parts.items()})
    parts = cohort.split(df, cfg)
    train = parts["train"]
    cat, cont = cohort.CATEGORICAL, cohort.CONTINUOUS
    fp = hashlib.sha1(json.dumps([len(train), float(train[cont].sum().sum()), cfg.seed, cfg.gmm_components,
                                  cfg.gmm_fit_rows]).encode()).hexdigest()[:8]
    key = lambda name: f"ckpt/{cfg.run_name}-{fp}/{name}"
    tf_local = out / "ckpt" / "transformer.pkl"
    tf_local.parent.mkdir(parents=True, exist_ok=True)
    if not tf_local.exists():
        store.get(f"{key('prep')}/transformer.pkl", tf_local)
    if tf_local.exists():
        tr = pickle.loads(tf_local.read_bytes())
        log.info("transformer loaded from bucket")
    else:
        tr = DataTransformer(cfg.gmm_components, cfg.gmm_fit_rows, cfg.seed).fit(train, cat, cont)
        tf_local.write_bytes(pickle.dumps(tr))
        store.put(tf_local, f"{key('prep')}/transformer.pkl")
    Xtr = tr.transform(train, seed=cfg.seed)
    X = torch.from_numpy(Xtr).to(device)
    enc = evaluate.Encoder().fit(train, cat, cont)
    synth = {}

    # %% Gaussian copula (baseline) | Empirical marginals + Gaussian dependence — fast, no neural network.
    # show: pd.Series({"synthetic rows": len(synth["Gaussian copula"][None])}) if "Gaussian copula" in synth else "skipped"
    if "gaussian_copula" in cfg.generators:
        gc = gen.GaussianCopula().fit(train, cat, cont, cfg.seed)
        synth["Gaussian copula"] = {None: gc.sample(len(train), cfg.seed)}

    # %% TVAE (resumable mid-epoch) | Variational autoencoder for tables (Xu et al., 2019). Snapshots after the listed epochs show how privacy changes with longer training.
    # show: pd.DataFrame(st_tvae.history).tail(5) if st_tvae else "skipped"
    st_tvae, snaps = None, sorted(set(cfg.snapshot_epochs))
    if "tvae" in cfg.generators:
        torch.manual_seed(cfg.seed)
        nets = {k: m.to(device) for k, m in gen.tvae_nets(cfg, tr.dim).items()}
        opts = {"vae": torch.optim.Adam(list(nets["enc"].parameters()) + list(nets["dec"].parameters()),
                                        lr=cfg.tvae_lr, weight_decay=1e-5)}
        n, bs = len(Xtr), cfg.tvae_batch
        spe = max(1, n // bs)
        perms = {}

        def tvae_fn(ep, s):
            if ep not in perms:
                perms.clear()
                perms[ep] = torch.from_numpy(np.random.default_rng([cfg.seed, ep]).permutation(n)).to(device)
            return gen.tvae_step(nets, opts, X, perms[ep][s * bs:(s + 1) * bs], tr.spans)
        ck_tvae = Checkpointer(store, key("tvae"), out / "ckpt" / "tvae")
        st_tvae = gen.train_resumable("tvae", nets, opts, cfg.tvae_epochs, spe, tvae_fn, ck_tvae, snaps, cfg.ckpt_every_min)
        synth["TVAE"] = {}
        for e in [x for x in snaps if x <= cfg.tvae_epochs] + ([cfg.tvae_epochs] if cfg.tvae_epochs not in snaps else []):
            if gen.load_snapshot(nets, ck_tvae, e):
                nets["dec"].eval()
                synth["TVAE"][e] = tr.inverse(gen.tvae_sample(nets, len(train), tr.spans, device, cfg.seed, cfg.tvae_latent))
        tvae_nets = nets

    # %% CTGAN (resumable mid-epoch) | Conditional WGAN-GP with mode-specific normalisation and training-by-sampling (Xu et al., 2019); PacGAN discriminator.
    # show: pd.DataFrame(st_ctgan.history).tail(5) if st_ctgan else "skipped"
    st_ctgan = None
    if "ctgan" in cfg.generators:
        torch.manual_seed(cfg.seed)
        cs = gen.CondSampler(tr, Xtr)
        nets = {k: m.to(device) for k, m in gen.ctgan_nets(cfg, tr.dim, cs.dim).items()}
        opts = {"G": torch.optim.Adam(nets["G"].parameters(), lr=cfg.ctgan_lr, betas=(0.5, 0.9), weight_decay=1e-6),
                "D": torch.optim.Adam(nets["D"].parameters(), lr=cfg.ctgan_lr, betas=(0.5, 0.9), weight_decay=1e-6)}
        spe = max(1, len(Xtr) // cfg.ctgan_batch)

        def ctgan_fn(ep, s):
            return gen.ctgan_step(nets, opts, X, np.random.default_rng([cfg.seed, ep, s]), cs, tr.spans, cfg, device)
        ck_ctgan = Checkpointer(store, key("ctgan"), out / "ckpt" / "ctgan")
        st_ctgan = gen.train_resumable("ctgan", nets, opts, cfg.ctgan_epochs, spe, ctgan_fn, ck_ctgan, snaps,
                                       cfg.ckpt_every_min)
        synth["CTGAN"] = {}
        for e in [x for x in snaps if x <= cfg.ctgan_epochs] + ([cfg.ctgan_epochs] if cfg.ctgan_epochs not in snaps else []):
            if gen.load_snapshot(nets, ck_ctgan, e):
                synth["CTGAN"][e] = tr.inverse(gen.ctgan_sample(nets, len(train), tr.spans, cs, Xtr, cfg, device, cfg.seed))
        ctgan_nets = nets

    # %% Privacy, utility, fidelity | For every generator and snapshot. Anchor: a plain copy of the training data (worst-case privacy). Utility = AUROC for in-hospital death, trained on synthetic and tested on real patients.
    # show: res
    trtr = evaluate.utility(train, parts["test"], cat, cont, cfg, device)
    rows, ks = [], {}
    anchors = {"Copy of training data": {None: train.copy()}}
    for g, snapsd in {**synth, **anchors}.items():
        for e, sdf in snapsd.items():
            r = dict(generator=g, epochs=e if e is not None else np.nan)
            r.update(evaluate.privacy(enc, train, parts["holdout"], parts["reference"], sdf, cfg, device))
            r["tstr_auroc"] = evaluate.utility(sdf, parts["test"], cat, cont, cfg, device)
            f = evaluate.fidelity(parts["reference"], sdf, enc, cat, cont, cfg, device)
            if e == max(snapsd) or e is None:
                ks[g] = f.pop("ks_by_column")
            else:
                f.pop("ks_by_column")
            r.update(f)
            rows.append(r)
            log.info("%s %s: MIA AUC %.3f/%.3f, TSTR %.3f", g, e, r["mia_auc_dcr"], r["mia_auc_density"], r["tstr_auroc"])
    res = pd.DataFrame(rows)
    res.to_csv(out / "tables" / "privacy_utility.csv", index=False)
    evaluate.plot_tradeoff(res[res.generator != "Copy of training data"], trtr, out / "figures" / "privacy_utility.png")
    evaluate.plot_ks({k: v for k, v in ks.items() if k != "Copy of training data"}, out / "figures" / "ks_per_column.png")

    # %% Export + report | Generator weights (`.pth`) go to /kaggle/working and your private bucket only. Synthetic rows are NOT saved or published (they can leak — that is what this project measures).
    # show: pd.Series(summary["models"])
    md_dir, files = out / "model", []
    if st_tvae is not None:
        torch.save({"state_dict": {k: m.state_dict() for k, m in tvae_nets.items()}, "transformer": pickle.dumps(tr),
                    "latent": cfg.tvae_latent, "dims": list(cfg.tvae_dims)}, md_dir / "tvae.pth")
        files.append("tvae.pth")
    if st_ctgan is not None:
        torch.save({"state_dict": {k: m.state_dict() for k, m in ctgan_nets.items()}, "transformer": pickle.dumps(tr),
                    "embedding": cfg.ctgan_embedding, "g_dims": list(cfg.ctgan_g_dims), "d_dims": list(cfg.ctgan_d_dims),
                    "pac": cfg.ctgan_pac}, md_dir / "ctgan.pth")
        files.append("ctgan.pth")
    summary = dict(stays=len(df), parts={k: len(v) for k, v in parts.items()}, columns=len(cat + cont), trtr_auroc=trtr,
                   results=res.to_dict("records"), runtime_min=round((time.time() - t0) / 60, 1), config=cfg.to_dict(),
                   models={f: str(md_dir / f) for f in files})
    (out / "metrics.json").write_text(json.dumps(summary, indent=1, default=float))
    from .report import build as build_report
    build_report(out, res, summary)
    store.put_dir(out / "report", f"runs/{cfg.run_name}/report")
    store.put_dir(md_dir, f"runs/{cfg.run_name}/model")
    log.info("DONE in %.1f min", summary["runtime_min"])
    return summary

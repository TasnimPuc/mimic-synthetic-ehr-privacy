"""Privacy (membership inference, distance to closest record), utility (train-on-synthetic, test-on-real) and
fidelity (marginals, correlations, real-vs-synthetic detection) of a synthetic table.

Membership inference: the attacker holds the synthetic data plus a population sample (`reference` split) and must
tell training patients (members) from unseen patients (holdout, non-members). Two attacks:
  * DCR attack      - members tend to have a synthetic record unusually close to them;
  * density attack  - kNN version of DOMIAS (van Breugel et al., 2023): synthetic density around the target relative to
                      the population density. Reported: AUC (0.5 = no leak) and TPR at 1% FPR.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve


class Encoder:
    """Numeric view for distances: standardised continuous (+ missing flags) and one-hot categoricals (train stats)."""

    def fit(self, df, cat, cont):
        self.cat, self.cont = cat, cont
        self.med = df[cont].median()
        self.mu = df[cont].fillna(self.med).mean()
        self.sd = df[cont].fillna(self.med).std().replace(0, 1)
        self.cats = {c: sorted(df[c].astype(str).unique()) for c in cat}
        return self

    def __call__(self, df) -> np.ndarray:
        num = ((df[self.cont].fillna(self.med) - self.mu) / self.sd).clip(-6, 6).to_numpy(np.float32)
        miss = df[self.cont].isna().to_numpy(np.float32)
        oh = [pd.get_dummies(pd.Categorical(df[c].astype(str), categories=self.cats[c])).to_numpy(np.float32)
              for c in self.cat]
        return np.concatenate([num, miss] + oh, 1)


@torch.no_grad()
def knn_dist(Q: np.ndarray, B: np.ndarray, k: int, device, chunk: int = 1024) -> np.ndarray:
    """Distance from every row of Q to its k-th nearest row of B (Euclidean), chunked on the GPU.
    float64, so that exact copies really give distance 0 (float32 matrix-multiply distances do not)."""
    b = torch.from_numpy(B).double().to(device)
    out = []
    for s in range(0, len(Q), chunk):
        q = torch.from_numpy(Q[s:s + chunk]).double().to(device)
        d = torch.cdist(q, b)
        out.append(d.topk(k, dim=1, largest=False).values[:, -1].cpu().numpy())
    return np.concatenate(out)


def _tpr_at(y, s, fpr=0.01):
    f, t, _ = roc_curve(y, s)
    return float(np.interp(fpr, f, t))


def privacy(enc, train, holdout, reference, syn, cfg, device) -> dict:
    rng = np.random.default_rng(cfg.seed)
    n = min(cfg.n_attack, len(holdout), len(train))
    mem = train.iloc[rng.choice(len(train), n, replace=False)]
    non = holdout.iloc[rng.choice(len(holdout), n, replace=False)]
    T = enc(pd.concat([mem, non]))
    y = np.r_[np.ones(n), np.zeros(n)]
    S, R = enc(syn), enc(reference)
    d_syn1 = knn_dist(T, S, 1, device)
    dk_syn, dk_ref = knn_dist(T, S, cfg.knn_k, device), knn_dist(T, R, cfg.knn_k, device)
    s_dcr, s_den = -d_syn1, np.log(dk_ref + 1e-6) - np.log(dk_syn + 1e-6)
    # distance to closest record: synthetic -> train vs synthetic -> holdout (same size)
    Tr = enc(train.iloc[rng.choice(len(train), len(holdout), replace=False)]) if len(train) > len(holdout) else enc(train)
    H = enc(holdout)
    k = min(len(syn), 20_000)
    Sk = S[rng.choice(len(S), k, replace=False)]
    d_tr, d_ho = knn_dist(Sk, Tr, 1, device), knn_dist(Sk, H, 1, device)
    d_full = knn_dist(Sk, enc(train), 1, device)                     # exact copies: against the WHOLE training set
    return dict(mia_auc_dcr=roc_auc_score(y, s_dcr), mia_auc_density=roc_auc_score(y, s_den),
                mia_tpr_at_1pct_fpr=max(_tpr_at(y, s_dcr), _tpr_at(y, s_den)),
                dcr_closer_to_train=float(np.mean(d_tr < d_ho)), dcr_median=float(np.median(d_tr)),
                exact_match_rate=float(np.mean(d_full < 1e-6)))


def _xgb_frame(df, cat, cont, cats_ref):
    X = df[cont].copy()
    for c in cat:
        X[c] = pd.Categorical(df[c].astype(str), categories=cats_ref[c]).codes.astype(float)
    return X.astype(float)


def utility(train_like: pd.DataFrame, test: pd.DataFrame, cat, cont, cfg, device) -> float:
    """Train XGBoost on `train_like` to predict the outcome, AUROC on the real test set."""
    import xgboost as xgb
    y_col = cfg.outcome
    feats_cat = [c for c in cat if c != y_col]
    feats_cont = [c for c in cont if not c.startswith("los")]          # length of stay is known only at discharge
    cats_ref = {c: sorted(set(test[c].astype(str)) | set(train_like[c].astype(str))) for c in feats_cat}
    ytr = (train_like[y_col].astype(str) == "1").astype(int).to_numpy()
    yte = (test[y_col].astype(str) == "1").astype(int).to_numpy()
    if ytr.sum() in (0, len(ytr)) or yte.sum() in (0, len(yte)):
        return float("nan")
    m = xgb.XGBClassifier(n_estimators=cfg.xgb_rounds, max_depth=5, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, tree_method="hist", random_state=cfg.seed,
                          device="cuda" if device.type == "cuda" else "cpu")
    m.fit(_xgb_frame(train_like, feats_cat, feats_cont, cats_ref), ytr)
    return float(roc_auc_score(yte, m.predict_proba(_xgb_frame(test, feats_cat, feats_cont, cats_ref))[:, 1]))


def fidelity(real: pd.DataFrame, syn: pd.DataFrame, enc, cat, cont, cfg, device) -> dict:
    import xgboost as xgb
    from scipy.stats import ks_2samp
    ks = {c: ks_2samp(real[c].dropna(), syn[c].dropna()).statistic for c in cont
          if real[c].notna().any() and syn[c].notna().any()}
    tvd = {}
    for c in cat:
        a = real[c].astype(str).value_counts(normalize=True)
        b = syn[c].astype(str).value_counts(normalize=True)
        tvd[c] = 0.5 * a.subtract(b, fill_value=0).abs().sum()
    miss = float(np.mean([abs(real[c].isna().mean() - syn[c].isna().mean()) for c in cont]))
    cr = np.nan_to_num(np.corrcoef(enc(real)[:, :len(cont)], rowvar=False))
    cs = np.nan_to_num(np.corrcoef(enc(syn)[:, :len(cont)], rowvar=False))
    iu = np.triu_indices(len(cont), 1)
    # detection: can a classifier tell real from synthetic? (0.5 = indistinguishable)
    n = min(len(real), len(syn))
    rng = np.random.default_rng(cfg.seed)
    X = np.concatenate([enc(real.iloc[rng.choice(len(real), n, replace=False)]),
                        enc(syn.iloc[rng.choice(len(syn), n, replace=False)])])
    y = np.r_[np.zeros(n), np.ones(n)]
    perm = rng.permutation(len(y))
    tr, te = perm[: len(y) // 2], perm[len(y) // 2:]
    m = xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, tree_method="hist", random_state=cfg.seed,
                          device="cuda" if device.type == "cuda" else "cpu").fit(X[tr], y[tr])
    det = roc_auc_score(y[te], m.predict_proba(X[te])[:, 1])
    return dict(ks_mean=float(np.mean(list(ks.values()))), tvd_mean=float(np.mean(list(tvd.values()))),
                missing_rate_diff=miss, corr_diff=float(np.abs(cr[iu] - cs[iu]).mean()), detection_auc=float(det),
                ks_by_column=ks)


def plot_tradeoff(res: pd.DataFrame, trtr: float, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for g, d in res.groupby("generator", sort=False):
        d = d.sort_values("epochs")
        x = d[["mia_auc_dcr", "mia_auc_density"]].max(axis=1)
        ax.plot(x, d.tstr_auroc, "o-", label=g)
        for xi, yi, e in zip(x, d.tstr_auroc, d.epochs):
            if e == e:
                ax.annotate(f"{int(e)} ep", (xi, yi), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.axhline(trtr, ls="--", c="k", lw=.8, label="real training data (TRTR)")
    ax.axvline(0.5, ls=":", c="grey", lw=.8)
    ax.set(xlabel="membership-inference AUC (stronger attack; 0.5 = no leak)",
           ylabel="utility: AUROC train-synthetic / test-real", title="Privacy–utility trade-off")
    ax.legend(fontsize=7)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ks(ks: dict, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not ks:
        return
    df = pd.DataFrame(ks).T
    fig, ax = plt.subplots(figsize=(8, max(4.0, 0.12 * len(df) * max(1, df.shape[1]) + 1.5)))
    df.sort_values(df.columns[0]).plot.barh(ax=ax, width=.8)
    ax.set(xlabel="KS statistic real vs synthetic (lower = closer)", title="Marginal fidelity per column")
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(fontsize=7)
    ax.grid(alpha=.3, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

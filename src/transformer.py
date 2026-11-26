"""CTGAN-style data transformer (Xu et al., NeurIPS 2019).

Continuous column -> mode-specific normalisation: a Bayesian Gaussian mixture finds the modes; each value becomes
(scalar in [-1, 1] inside its mode, one-hot of the mode). Missing values get an extra 2-category "missing" column.
Categorical column -> one-hot. `spans` describes the output layout for the networks: ("tanh", 1) | ("softmax", k).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


class DataTransformer:
    def __init__(self, n_components=10, fit_rows=50_000, seed=0):
        self.k, self.fit_rows, self.seed = n_components, fit_rows, seed

    def fit(self, df: pd.DataFrame, categorical, continuous):
        from sklearn.mixture import BayesianGaussianMixture
        rng = np.random.default_rng(self.seed)
        self.cat, self.cont, self.cols, self.spans, self.meta = list(categorical), list(continuous), [], [], {}
        for c in self.cont:
            x = df[c].to_numpy(float)
            ok = ~np.isnan(x)
            v = x[ok]
            fit_v = v if len(v) <= self.fit_rows else rng.choice(v, self.fit_rows, replace=False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gm = BayesianGaussianMixture(n_components=min(self.k, max(1, len(np.unique(fit_v)))),
                                             weight_concentration_prior_type="dirichlet_process",
                                             weight_concentration_prior=0.001, max_iter=200, n_init=1,
                                             random_state=self.seed).fit(fit_v.reshape(-1, 1))
            valid = gm.weights_ > 0.005
            if not valid.any():
                valid[np.argmax(gm.weights_)] = True
            self.meta[c] = dict(gm=gm, valid=valid, means=gm.means_.ravel()[valid],
                                stds=np.sqrt(gm.covariances_.ravel())[valid].clip(1e-6),
                                lo=float(v.min()), hi=float(v.max()), has_nan=bool((~ok).any()),
                                integer=bool(np.allclose(v, np.round(v))))
            self.cols.append((c, "cont"))
            self.spans += [("tanh", 1), ("softmax", int(valid.sum()))]
            if self.meta[c]["has_nan"]:
                self.cols.append((c, "missing"))
                self.spans.append(("softmax", 2))
        for c in self.cat:
            cats = sorted(df[c].astype(str).unique())
            self.meta[c] = dict(cats=cats, freq=df[c].astype(str).value_counts().reindex(cats).fillna(0).to_numpy())
            self.cols.append((c, "cat"))
            self.spans.append(("softmax", len(cats)))
        self.dim = sum(s for _, s in self.spans)
        # position of each categorical column's one-hot block (for the CTGAN conditional vector)
        pos, self.cat_pos = 0, {}
        for c, kind in self.cols:
            if kind == "cont":
                pos += 1 + int(self.meta[c]["valid"].sum())
            elif kind == "missing":
                pos += 2
            else:
                self.cat_pos[c] = (pos, len(self.meta[c]["cats"]))
                pos += len(self.meta[c]["cats"])
        return self

    def transform(self, df: pd.DataFrame, seed=0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        out = []
        for c, kind in self.cols:
            m = self.meta[c]
            if kind == "cont":
                x = df[c].to_numpy(float)
                ok = ~np.isnan(x)
                xf = np.where(ok, x, np.nanmedian(x) if ok.any() else 0.0)
                p = m["gm"].predict_proba(xf.reshape(-1, 1))[:, m["valid"]] + 1e-9
                p /= p.sum(1, keepdims=True)
                mode = (p.cumsum(1) > rng.random((len(p), 1))).argmax(1)            # sample the mode (as CTGAN)
                a = np.clip((xf - m["means"][mode]) / (4 * m["stds"][mode]), -0.99, 0.99)
                oh = np.zeros((len(x), len(m["means"])), np.float32)
                oh[np.arange(len(x)), mode] = 1
                out += [a.reshape(-1, 1), oh]
            elif kind == "missing":
                miss = np.isnan(df[c].to_numpy(float))
                out.append(np.stack([~miss, miss], 1).astype(np.float32))
            else:
                idx = pd.Categorical(df[c].astype(str), categories=m["cats"]).codes
                oh = np.zeros((len(df), len(m["cats"])), np.float32)
                oh[np.arange(len(df))[idx >= 0], idx[idx >= 0]] = 1
                out.append(oh)
        return np.concatenate(out, 1).astype(np.float32)

    def inverse(self, X: np.ndarray) -> pd.DataFrame:
        res, pos = {}, 0
        for c, kind in self.cols:
            m = self.meta[c]
            if kind == "cont":
                a = np.clip(X[:, pos], -1, 1)
                mode = X[:, pos + 1: pos + 1 + len(m["means"])].argmax(1)
                v = np.clip(a * 4 * m["stds"][mode] + m["means"][mode], m["lo"], m["hi"])
                res[c] = np.round(v) if m["integer"] else v
                pos += 1 + len(m["means"])
            elif kind == "missing":
                res[c] = np.where(X[:, pos + 1] > X[:, pos], np.nan, res[c])
                pos += 2
            else:
                res[c] = np.array(m["cats"])[X[:, pos: pos + len(m["cats"])].argmax(1)]
                pos += len(m["cats"])
        return pd.DataFrame(res)[self.cat + self.cont]

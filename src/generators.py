"""Synthetic tabular generators: Gaussian copula (baseline), TVAE and CTGAN (Xu et al., NeurIPS 2019), written in
plain PyTorch so that training can be checkpointed and resumed mid-epoch.

Resume is exact: networks, optimizers, the global torch RNG, epoch and step are saved every few minutes; the row
sampling of each step uses its own numpy generator seeded by (seed, epoch, step). `snapshot_epochs` keep copies of
the weights after those epochs to study privacy vs training length.
"""
from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .trainer import Checkpointer, _rng_state, _set_rng

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- Gaussian copula
class GaussianCopula:
    """Empirical marginals + Gaussian dependence. Categoricals use frequency-ordered intervals on [0, 1]."""

    def fit(self, df: pd.DataFrame, categorical, continuous, seed=0):
        from scipy.stats import norm
        rng = np.random.default_rng(seed)
        self.cat, self.cont, self.cols = list(categorical), list(continuous), list(categorical) + list(continuous)
        U, self.marg = [], {}
        for c in self.cols:
            if c in self.cat:
                vc = df[c].astype(str).value_counts(normalize=True)
                cum = np.r_[0, vc.cumsum().to_numpy()]
                lo = pd.Series(cum[:-1], vc.index)[df[c].astype(str)].to_numpy()
                hi = pd.Series(cum[1:], vc.index)[df[c].astype(str)].to_numpy()
                U.append(lo + (hi - lo) * rng.random(len(df)))
                self.marg[c] = ("cat", vc.index.to_numpy(), cum)
            else:
                x = df[c].to_numpy(float)
                miss = np.isnan(x)
                q = np.sort(x[~miss])
                xf = np.where(miss, np.nan, x)
                u = (np.searchsorted(q, xf, side="right") - rng.random(len(x))) / max(len(q), 1)
                u = np.where(miss, rng.random(len(x)), u)                 # missing: independent noise
                U.append(u)
                self.marg[c] = ("cont", q, float(miss.mean()))
        Z = norm.ppf(np.clip(np.column_stack(U), 1e-6, 1 - 1e-6))
        self.corr = np.corrcoef(Z, rowvar=False)
        self.corr = np.nan_to_num(self.corr) + 1e-6 * np.eye(len(self.cols))
        return self

    def sample(self, n, seed=0) -> pd.DataFrame:
        from scipy.stats import norm
        rng = np.random.default_rng(seed)
        U = norm.cdf(rng.multivariate_normal(np.zeros(len(self.cols)), self.corr, n, method="eigh"))
        out = {}
        for j, c in enumerate(self.cols):
            kind, a, b = self.marg[c]
            if kind == "cat":
                out[c] = a[np.clip(np.searchsorted(b, U[:, j], side="right") - 1, 0, len(a) - 1)]
            else:
                v = a[np.clip((U[:, j] * len(a)).astype(int), 0, len(a) - 1)] if len(a) else np.full(n, np.nan)
                v = np.where(rng.random(n) < b, np.nan, v)                      # independent missingness
                out[c] = v
        return pd.DataFrame(out)[self.cat + self.cont]


# ----------------------------------------------------------------------------- output activation helpers
def _apply_act(raw, spans, tau=0.2, hard=False):
    outs, p = [], 0
    for kind, k in spans:
        x = raw[:, p:p + k]
        outs.append(torch.tanh(x) if kind == "tanh" else
                    (F.gumbel_softmax(x, tau=tau, hard=hard) if not hard else F.one_hot(x.argmax(1), k).float()))
        p += k
    return torch.cat(outs, 1)


# ----------------------------------------------------------------------------- TVAE
class _Enc(nn.Module):
    def __init__(self, d, dims, z):
        super().__init__()
        layers = []
        for h in dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.net, self.mu, self.lv = nn.Sequential(*layers), nn.Linear(d, z), nn.Linear(d, z)

    def forward(self, x):
        h = self.net(x)
        return self.mu(h), self.lv(h)


class _Dec(nn.Module):
    def __init__(self, z, dims, d):
        super().__init__()
        layers = []
        for h in dims:
            layers += [nn.Linear(z, h), nn.ReLU()]
            z = h
        self.net = nn.Sequential(*layers, nn.Linear(z, d))
        self.sigma = nn.Parameter(torch.ones(d) * 0.1)

    def forward(self, z):
        return self.net(z)


def tvae_nets(cfg, dim):
    return {"enc": _Enc(dim, cfg.tvae_dims, cfg.tvae_latent), "dec": _Dec(cfg.tvae_latent, cfg.tvae_dims[::-1], dim)}


def tvae_step(nets, opts, X, idx, spans):
    enc, dec = nets["enc"], nets["dec"]
    x = X[idx]
    mu, lv = enc(x)
    z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
    rec = dec(z)
    sig = dec.sigma
    loss, p = 0.0, 0
    for kind, k in spans:
        if kind == "tanh":
            s = sig[p].clamp(0.01, 1.0)
            loss = loss + (((x[:, p] - torch.tanh(rec[:, p])) ** 2) / 2 / s ** 2).sum() + torch.log(s) * len(x)
        else:
            loss = loss + F.cross_entropy(rec[:, p:p + k], x[:, p:p + k].argmax(1), reduction="sum")
        p += k
    kld = -0.5 * torch.sum(1 + lv - mu ** 2 - lv.exp())
    total = (2 * loss + kld) / len(x)
    opts["vae"].zero_grad(set_to_none=True)
    total.backward()
    opts["vae"].step()
    with torch.no_grad():
        dec.sigma.data.clamp_(0.01, 1.0)
    return {"loss": float(total.detach())}


@torch.no_grad()
def tvae_sample(nets, n, spans, device, seed=0, latent=128):
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = []
    for s in range(0, n, 10_000):
        z = torch.randn(min(10_000, n - s), latent, generator=g).to(device)
        out.append(_apply_act(nets["dec"](z), spans, hard=True).cpu().numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------- CTGAN
class _Residual(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.fc, self.bn = nn.Linear(i, o), nn.BatchNorm1d(o)

    def forward(self, x):
        return torch.cat([F.relu(self.bn(self.fc(x))), x], 1)


class _Gen(nn.Module):
    def __init__(self, z, dims, d):
        super().__init__()
        layers, i = [], z
        for h in dims:
            layers.append(_Residual(i, h))
            i += h
        self.net = nn.Sequential(*layers, nn.Linear(i, d))

    def forward(self, x):
        return self.net(x)


class _Disc(nn.Module):
    def __init__(self, d, dims, pac):
        super().__init__()
        layers, i = [], d * pac
        for h in dims:
            layers += [nn.Linear(i, h), nn.LeakyReLU(0.2), nn.Dropout(0.5)]
            i = h
        self.net, self.pac, self.d = nn.Sequential(*layers, nn.Linear(i, 1)), pac, d

    def forward(self, x):
        return self.net(x.view(-1, self.d * self.pac))


class CondSampler:
    """Training-by-sampling: pick a categorical column, a category (∝ log frequency), then a row having it."""

    def __init__(self, tr, X: np.ndarray):
        self.blocks = [tr.cat_pos[c] for c in tr.cat]
        self.dim = sum(k for _, k in self.blocks)
        self.offsets = np.cumsum([0] + [k for _, k in self.blocks])[:-1]
        self.rows = []
        for (p, k) in self.blocks:
            codes = X[:, p:p + k].argmax(1)
            self.rows.append([np.flatnonzero(codes == j) for j in range(k)])
        self.logp = []
        for (p, k) in self.blocks:
            f = np.log(X[:, p:p + k].sum(0) + 1)
            self.logp.append(f / f.sum())

    def sample(self, rng, n):
        col = rng.integers(0, len(self.blocks), n)
        cat, rows = np.zeros(n, np.int64), np.zeros(n, np.int64)
        for c in range(len(self.blocks)):                    # vectorised per column / category
            m = np.flatnonzero(col == c)
            if not len(m):
                continue
            cat[m] = np.minimum((np.cumsum(self.logp[c])[None, :] < rng.random((len(m), 1))).sum(1),
                                len(self.logp[c]) - 1)
            for k in np.unique(cat[m]):
                idx = m[cat[m] == k]
                pool = self.rows[c][k]
                rows[idx] = pool[rng.integers(0, len(pool), len(idx))] if len(pool) else 0
        cond = np.zeros((n, self.dim), np.float32)
        cond[np.arange(n), self.offsets[col] + cat] = 1
        return cond, col, cat, rows

    def sample_original(self, rng, n, X):
        """Conditions with the real data's category frequencies (used for sampling synthetic rows)."""
        col = rng.integers(0, len(self.blocks), n)
        r = rng.integers(0, len(X), n)
        cond = np.zeros((n, self.dim), np.float32)
        for c in range(len(self.blocks)):
            m = col == c
            p, k = self.blocks[c]
            cond[np.flatnonzero(m), self.offsets[c] + X[r[m], p:p + k].argmax(1)] = 1
        return cond


def ctgan_nets(cfg, dim, cond_dim):
    return {"G": _Gen(cfg.ctgan_embedding + cond_dim, cfg.ctgan_g_dims, dim),
            "D": _Disc(dim + cond_dim, cfg.ctgan_d_dims, cfg.ctgan_pac)}


def ctgan_step(nets, opts, X, rng, cs: CondSampler, spans, cfg, device):
    G, D = nets["G"], nets["D"]
    n = cfg.ctgan_batch
    blocks = cs.blocks
    # --- discriminator
    cond, col, cat, rows = cs.sample(rng, n)
    c = torch.from_numpy(cond).to(device)
    z = torch.randn(n, cfg.ctgan_embedding, device=device)
    fake = _apply_act(G(torch.cat([z, c], 1)), spans)
    real = X[torch.from_numpy(rows).to(device)]
    d_real, d_fake = D(torch.cat([real, c], 1)), D(torch.cat([fake.detach(), c], 1))
    a = torch.rand(n // cfg.ctgan_pac, 1, 1, device=device).repeat(1, cfg.ctgan_pac, real.shape[1] + c.shape[1])
    a = a.view(-1, real.shape[1] + c.shape[1])
    inter = (a * torch.cat([real, c], 1) + (1 - a) * torch.cat([fake.detach(), c], 1)).requires_grad_(True)
    grad = torch.autograd.grad(D(inter).sum(), inter, create_graph=True)[0]
    gp = ((grad.view(-1, cfg.ctgan_pac * inter.shape[1]).norm(2, dim=1) - 1) ** 2).mean() * cfg.ctgan_gp
    loss_d = -(d_real.mean() - d_fake.mean()) + gp
    opts["D"].zero_grad(set_to_none=True)
    loss_d.backward()
    opts["D"].step()
    # --- generator
    cond, col, cat, _ = cs.sample(rng, n)
    c = torch.from_numpy(cond).to(device)
    z = torch.randn(n, cfg.ctgan_embedding, device=device)
    raw = G(torch.cat([z, c], 1))
    fake = _apply_act(raw, spans)
    ce = 0.0
    for j, (p, k) in enumerate(blocks):                     # generator must respect the condition
        m = torch.from_numpy(col == j).to(device)
        if m.any():
            ce = ce + F.cross_entropy(raw[m, p:p + k], torch.from_numpy(cat[col == j]).long().to(device),
                                      reduction="sum")
    loss_g = -D(torch.cat([fake, c], 1)).mean() + ce / n
    opts["G"].zero_grad(set_to_none=True)
    loss_g.backward()
    opts["G"].step()
    return {"loss_d": float(loss_d.detach()), "loss_g": float(loss_g.detach())}


@torch.no_grad()
def ctgan_sample(nets, n, spans, cs: CondSampler, Xtr: np.ndarray, cfg, device, seed=0):
    G = nets["G"]
    G.eval()
    rng = np.random.default_rng(seed)
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = []
    for s in range(0, n, 10_000):
        m = min(10_000, n - s)
        c = torch.from_numpy(cs.sample_original(rng, m, Xtr)).to(device)
        z = torch.randn(m, cfg.ctgan_embedding, generator=g).to(device)
        out.append(_apply_act(G(torch.cat([z, c], 1)), spans, hard=True).cpu().numpy())
    G.train()
    return np.concatenate(out)


# ----------------------------------------------------------------------------- resumable loop
@dataclass
class GenState:
    epoch: int = 0
    step: int = 0
    acc: dict = field(default_factory=dict)
    n: int = 0
    history: list = field(default_factory=list)
    done: bool = False


def train_resumable(name, nets, opts, epochs, steps_per_epoch, step_fn, ckpt: Checkpointer, snapshots, every_min):
    """step_fn(epoch, step) -> dict of losses. Saves `last.pt` mid-epoch and `snap_e{E}.pt` at snapshot epochs."""
    st = GenState()
    last = ckpt.load("last.pt")
    if last is not None:
        for k, m in nets.items():
            m.load_state_dict(last["nets"][k])
        for k, o in opts.items():
            o.load_state_dict(last["opts"][k])
        st = GenState(**last["state"])
        _set_rng(last["rng"])
        log.info("[%s] RESUME from bucket checkpoint: epoch %d, step %d/%d", name, st.epoch + 1, st.step, steps_per_epoch)

    def save():
        ckpt.save({"nets": {k: m.state_dict() for k, m in nets.items()},
                   "opts": {k: o.state_dict() for k, o in opts.items()}, "state": asdict(st), "rng": _rng_state()},
                  "last.pt")
    t_save, t0 = time.time(), time.time()
    while not st.done and st.epoch < epochs:
        for m in nets.values():
            m.train()
        for s in range(st.step, steps_per_epoch):
            losses = step_fn(st.epoch, s)
            for k, v in losses.items():
                st.acc[k] = st.acc.get(k, 0.0) + v
            st.step, st.n = s + 1, st.n + 1
            if time.time() - t_save > every_min * 60:
                save()
                t_save = time.time()
        st.history.append({"epoch": st.epoch + 1, **{k: v / max(st.n, 1) for k, v in st.acc.items()}})
        st.epoch, st.step, st.acc, st.n = st.epoch + 1, 0, {}, 0
        if st.epoch in snapshots or st.epoch == epochs:
            ckpt.save({"nets": {k: m.state_dict() for k, m in nets.items()}, "epoch": st.epoch}, f"snap_e{st.epoch}.pt")
        if st.epoch % 10 == 0 or st.epoch == epochs:
            log.info("[%s] epoch %d/%d %s (%.1f min)", name, st.epoch, epochs,
                     {k: round(v, 4) for k, v in st.history[-1].items() if k != "epoch"}, (time.time() - t0) / 60)
            save()
            t_save = time.time()
    st.done = True
    save()
    return st


def load_snapshot(nets, ckpt: Checkpointer, epoch):
    s = ckpt.load(f"snap_e{epoch}.pt")
    if s is None:
        return False
    for k, m in nets.items():
        m.load_state_dict(s["nets"][k])
    return True

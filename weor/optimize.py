"""
optimize.py - optimisation, designed experiments and machine-learning proxies on top of the simulator.

A design vector is a dict {variable: value}. Variables:
    any numeric field of Strategy (vrr, liq_factor, c_poly, slug, wag_ratio, wag_cycle, spacing, ...)
    w:<injector>   injection weight          p:<producer>   liquid-rate multiplier
"""
from __future__ import annotations

import multiprocessing as mp
import os
import pickle
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from typing import Dict, List

import numpy as np

from . import hm
from .economics import Econ, cashflow
from .strategies import Strategy, end_of_history, end_of_truth, run_strategy

INT_VARS = {"slug", "chase", "wag_cycle", "cyclic", "flowdir", "infill", "infill_inj", "delay", "gas_stop", "hlen"}

VAR_INFO = {   # default range, AZ label, EN label
    "vrr": (0.6, 1.4, "Voidage replacement", "Voidage replacement"),
    "liq_factor": (0.8, 1.8, "Liquid-rate factor", "Liquid-rate factor"),
    "c_poly": (0.4, 2.2, "Polymer conc., kg/m³", "Polymer conc., kg/m³"),
    "c_surf": (1.0, 8.0, "Surfactant conc., kg/m³", "Surfactant conc., kg/m³"),
    "c_alk": (3.0, 15.0, "Alkali conc., kg/m³", "Alkali conc., kg/m³"),
    "slug": (12, 144, "Slug length, months", "Slug length, months"),
    "chase": (0, 72, "Polymer drive, months", "Polymer drive, months"),
    "wag_ratio": (0.5, 3.0, "WAG ratio (water:gas)", "WAG ratio (water:gas)"),
    "wag_cycle": (2, 24, "WAG tsikli, ay", "WAG cycle, months"),
    "taper": (0.0, 0.5, "Taper, 1/year", "Taper, 1/year"),
    "gas_stop": (36, 240, "End of gas injection, months", "End of gas injection, months"),
    "salt": (0.5, 8.0, "Water salinity, g/l", "Water salinity, g/l"),
    "t_inj": (80.0, 140.0, "Water temperature, °C", "Water temperature, °C"),
    "spacing": (300.0, 650.0, "Well spacing, m", "Well spacing, m"),
    "infill": (0, 12, "Infill producers", "Infill producers"),
    "infill_inj": (0, 6, "Yeni vurucu quyular", "Infill injectors"),
    "delay": (0, 60, "Start delay, months", "Start delay, months"),
    "gor_limit": (300.0, 2500.0, "GOR limit, m³/m³", "GOR limit, m³/m³"),
    "wct_limit": (0.90, 0.99, "Water-cut limit", "Water-cut limit"),
    "cyclic": (1, 12, "Half-cycle, months", "Half-cycle, months"),
    "flowdir": (1, 24, "Direction half-cycle, months", "Direction half-cycle, months"),
    "gel_rrf": (2.0, 20.0, "Gel resistance factor", "Gel resistance factor"),
}


def apply_vector(st: Strategy, x: Dict[str, float]) -> Strategy:
    d, w, p = {}, dict(st.weights), dict(st.pweights)
    for k, v in x.items():
        if k.startswith("w:"):
            w[k[2:]] = float(max(v, 0))
        elif k.startswith("p:"):
            p[k[2:]] = float(max(v, 0))
        else:
            d[k] = int(round(v)) if k in INT_VARS else float(v)
    return replace(st, weights=w, pweights=p, **d)


# ------------------------------------------------------------------ parallel evaluation
_RST = {}
_HM = {}
CACHE = os.path.join(tempfile.gettempdir(), "weor_cache")


def _params(key, member):
    if key not in _HM:
        _HM[key] = hm.load_hm(key)
    H = _HM[key]
    return H["post"][member]


def get_restart(key, member):
    """Restart image at the end of history; member -1 is the reference reservoir. Cached on disk."""
    if (key, member) in _RST:
        return _RST[key, member]
    os.makedirs(CACHE, exist_ok=True)
    c = hm.get_case(key)
    src = os.path.join(hm.DATA, key, "hm.npz")
    stamp = int(os.path.getmtime(src)) if os.path.exists(src) else 0
    fn = os.path.join(CACHE, f"{key}_{member}_{stamp}.pkl")
    if os.path.exists(fn):
        with open(fn, "rb") as f:
            blob = f.read()
    else:
        blob = (end_of_truth(c) if member < 0 else end_of_history(c, _params(key, member)))[0]
        tmp = fn + f".{os.getpid()}"
        with open(tmp, "wb") as f:
            f.write(blob)
        os.replace(tmp, fn)
    if len(_RST) > 6:
        _RST.clear()
    _RST[key, member] = blob
    return blob


def simulate(key, member, st: Strategy, snaps=False, plan_member=None):
    """Forecast of one strategy. `plan_member`: the wells are planned on that model's remaining oil
    (the operator knows only the calibrated model, also when the plan is tested on another one)."""
    c = hm.get_case(key)
    so = None
    if plan_member is not None and plan_member != member:
        so = pickle.loads(get_restart(key, plan_member))[0]["st"].so
    prm = _params(key, member if member >= 0 else (plan_member or 0))
    return run_strategy(c, prm, st, restart=get_restart(key, member), snaps=snaps, truth=member < 0, so_plan=so)


def slim(r):
    """Small picklable summary of a run."""
    return dict(name=r.name, t=r.t, qo=r.f("qo"), qw=r.f("qw"), qg=r.f("qg"), wi=r.f("wi"), gi=r.f("gi"), si=r.f("si"), pavg=r.pavg,
                np=r.cum["qo"], stoiip=r.stoiip, meta={k: v for k, v in r.meta.items() if k != "wells"})


def _job(key, member, sd, econ, plan):
    st = Strategy.from_dict(sd)
    try:
        r = simulate(key, member, st, plan_member=plan)
        e = Econ(**econ) if econ else Econ()
        out = slim(r)
        out["NPV"] = cashflow(r, e)["NPV"]
        out["dNp"] = float(r.cum["qo"][-1] - r.meta["cum0"]["qo"])
        out["RF"] = float(r.rf[-1])
        out["chem"] = float(r.chem[-1].sum())
        return out
    except Exception as ex:      # a failed design must not stop the study
        return dict(error=repr(ex))


def batch(key, jobs, econ=None, workers=None, progress=None, plan=None, stop=None):
    """jobs: list of (member, Strategy). Returns results in order."""
    workers = workers or max(1, min(os.cpu_count() or 1, 8))
    ed = econ.to_dict() if isinstance(econ, Econ) else econ
    out = [None] * len(jobs)
    with ProcessPoolExecutor(min(workers, max(len(jobs), 1)), mp_context=mp.get_context("spawn")) as ex:
        mem = sorted({m for m, _ in jobs} | ({plan} if plan is not None else set()))
        list(ex.map(_warm, [(key, m) for m in mem]))
        fut = {ex.submit(_job, key, m, asdict(s), ed, plan): i for i, (m, s) in enumerate(jobs)}
        for n, f in enumerate(as_completed(fut)):
            out[fut[f]] = f.result()
            if progress:
                progress((n + 1) / len(jobs))
            if stop and stop():
                for q in fut:
                    q.cancel()
                break
    return out


def _warm(a):
    get_restart(*a)
    return 0


# ------------------------------------------------------------------ designs and proxies
def lhs(n, d, rng):
    u = (rng.permuted(np.tile(np.arange(n), (d, 1)), axis=1).T + rng.random((n, d))) / n
    return u


class Proxy:
    """Gaussian-process proxy with input scaling, leave-one-out check and global sensitivities."""

    def __init__(self, names, lo, hi):
        self.names, self.lo, self.hi = list(names), np.asarray(lo, float), np.asarray(hi, float)
        self.X, self.y = np.zeros((0, len(names))), np.zeros(0)

    def u(self, X):
        return (np.asarray(X, float) - self.lo) / np.maximum(self.hi - self.lo, 1e-12)

    def fit(self, X, y):
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.gaussian_process import GaussianProcessRegressor as GP
        from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern, WhiteKernel as Wk
        import warnings
        self.X, self.y = np.asarray(X, float), np.asarray(y, float)
        d = self.X.shape[1]
        k = C(1.0, (1e-2, 1e3)) * Matern(np.full(d, 0.8), (0.08, 60.0), nu=2.5) + Wk(1e-3, (1e-6, 0.3))
        self.gp = GP(k, normalize_y=True, n_restarts_optimizer=3, random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.gp.fit(self.u(self.X), self.y)
        return self

    def predict(self, X, std=False):
        return self.gp.predict(self.u(X), return_std=std)

    def loo(self):
        """Exact leave-one-out predictions for fixed hyper-parameters; returns (pred, Q2)."""
        K = self.gp.kernel_(self.u(self.X))
        Ki = np.linalg.inv(K)
        ys = (self.y - self.y.mean()) / max(self.y.std(), 1e-12)
        mu = ys - Ki @ ys / np.diag(Ki)
        p = mu * self.y.std() + self.y.mean()
        return p, float(1 - ((p - self.y) ** 2).sum() / max(((self.y - self.y.mean()) ** 2).sum(), 1e-12))

    def sobol(self, n=2048, seed=0):
        """First-order and total Sobol indices of the proxy (Saltelli / Jansen estimators)."""
        rng = np.random.default_rng(seed)
        d = len(self.names)
        A, B = rng.random((n, d)), rng.random((n, d))
        f = lambda U: self.gp.predict(U)
        fa, fb = f(A), f(B)
        V = np.var(np.r_[fa, fb]) + 1e-15
        S, T = np.zeros(d), np.zeros(d)
        for i in range(d):
            C = A.copy(); C[:, i] = B[:, i]
            fc = f(C)
            S[i] = np.mean(fb * (fc - fa)) / V
            T[i] = 0.5 * np.mean((fa - fc) ** 2) / V
        return np.clip(S, 0, 1), np.clip(T, 0, 1.5)

    def propose(self, q, rng, maximise=True):
        """Batch of q points by expected improvement with the kriging-believer rule."""
        from scipy.stats import norm
        X, y = self.X.copy(), self.y.copy()
        P = Proxy(self.names, self.lo, self.hi)
        P.gp = self.gp
        out = []
        import copy
        gp = copy.deepcopy(self.gp)
        gp.optimizer = None
        gp.kernel = gp.kernel_
        s = 1 if maximise else -1
        for _ in range(q):
            U = np.vstack([rng.random((4000, len(self.lo))),
                           np.clip(self.u(X[np.argmax(s * y)]) + 0.10 * rng.standard_normal((2000, len(self.lo))), 0, 1)])
            m, sd = gp.predict(U, return_std=True)
            z = (s * m - (s * y).max()) / np.maximum(sd, 1e-12)
            ei = sd * (z * norm.cdf(z) + norm.pdf(z))
            b = int(np.argmax(ei))
            x = self.lo + U[b] * (self.hi - self.lo)
            out.append(x)
            X = np.vstack([X, x]); y = np.r_[y, m[b]]
            gp.fit(self.u(X), y)
        return np.array(out)


def study(key, member, base: Strategy, ranges: Dict[str, tuple], n0=24, rounds=3, q=8, objective="NPV", econ=None, seed=0, workers=None,
          progress=None):
    """Latin-hypercube design followed by surrogate-based (expected improvement) refinement."""
    rng = np.random.default_rng(seed)
    names = list(ranges)
    lo = np.array([ranges[k][0] for k in names], float); hi = np.array([ranges[k][1] for k in names], float)
    X = lo + lhs(n0, len(names), rng) * (hi - lo)
    tot = n0 + rounds * q
    done = [0]
    res, Xs = [], np.zeros((0, len(names)))
    px = Proxy(names, lo, hi)
    for rd in range(rounds + 1):
        jobs = [(member, apply_vector(base, dict(zip(names, x)))) for x in X]
        cb = (lambda f, n=len(jobs): progress((done[0] + f * n) / tot)) if progress else None
        R = batch(key, jobs, econ, workers, cb)
        done[0] += len(jobs)
        ok = [i for i, r in enumerate(R) if r and "error" not in r]
        Xs = np.vstack([Xs, X[ok]]); res += [dict(R[i], round=rd) for i in ok]
        y = np.array([r[objective] for r in res])
        px.fit(Xs, y)
        if rd < rounds:
            X = px.propose(q, rng)
    b = int(np.argmax(y))
    return dict(names=names, lo=lo, hi=hi, X=Xs, y=y, res=res, best=dict(zip(names, map(float, Xs[b]))), best_i=b, objective=objective)


def enopt(key, members, base: Strategy, ranges: Dict[str, tuple], iters=6, ne=16, sigma=0.12, step=0.35, econ=None, objective="NPV", seed=0,
          workers=None, progress=None, log=None, checkpoint=None):
    """Ensemble-based optimisation (Chen, Oliver & Zhang 2009). With several members every perturbed
    control vector is evaluated on a different geological model (robust optimisation).
    checkpoint: file that keeps the state after every iteration, so an interrupted run resumes."""
    rng = np.random.default_rng(seed)
    names = list(ranges)
    lo = np.array([ranges[k][0] for k in names], float); hi = np.array([ranges[k][1] for k in names], float)
    cur = apply_vector(base, {})
    def start(k):
        if k.startswith("w:"):
            return cur.weights.get(k[2:], 1.0)
        if k.startswith("p:"):
            return cur.pweights.get(k[2:], 1.0)
        return getattr(cur, k)
    u = np.clip((np.array([start(k) for k in names], float) - lo) / (hi - lo), 0, 1)
    members = list(members)
    chk = members[:min(len(members), 4)]
    ev = lambda us, ms, cb=None: np.array([r.get(objective, np.nan) for r in batch(
        key, [(m, apply_vector(base, dict(zip(names, lo + x * (hi - lo))))) for x, m in zip(us, ms)], econ, workers, cb)])
    if checkpoint and os.path.exists(checkpoint):
        with open(checkpoint, "rb") as f:
            hist, u, step, sigma, rng = pickle.load(f)
    else:
        J0 = np.nanmean(ev([u] * len(chk), chk))
        hist = [(0, J0, u.copy())]
        if log:
            log(f"0 {J0:.2f}")
    for it in range(len(hist) - 1, iters):
        ms = [members[i % len(members)] for i in rng.permutation(ne)]
        U = np.clip(u + sigma * rng.standard_normal((ne, len(u))), 0, 1)
        J = ev(U, ms)
        ref = hist[-1][1]
        if len(members) > 1:       # remove the level of each geological model
            for m in set(ms):
                s = [i for i, q in enumerate(ms) if q == m]
                if len(s) > 1:
                    J[s] -= np.nanmean(J[s]) - ref
        ok = np.isfinite(J)
        dU, dJ = U[ok] - U[ok].mean(0), J[ok] - J[ok].mean()
        g = dU.T @ dJ / max(ok.sum() - 1, 1)          # = C_u * gradient
        g = g / max(np.abs(g).max(), 1e-15)
        cand = [np.clip(u + a * g, 0, 1) for a in (step, step / 2, step / 5)]
        Jc = ev([c for c in cand for _ in chk], chk * 3).reshape(3, -1).mean(1)
        b = int(np.nanargmax(Jc))
        if Jc[b] > hist[-1][1]:
            u = cand[b]
            hist.append((it + 1, float(Jc[b]), u.copy()))
        else:
            step *= 0.5; sigma *= 0.7
            hist.append((it + 1, hist[-1][1], u.copy()))
        if checkpoint:
            with open(checkpoint, "wb") as f:
                pickle.dump((hist, u, step, sigma, rng), f)
        if log:
            log(f"{it+1} {hist[-1][1]:.2f}")
        if progress:
            progress((it + 1) / iters)
    x = lo + u * (hi - lo)
    return dict(names=names, lo=lo, hi=hi, x=x, best=dict(zip(names, map(float, x))), hist=[(a, float(b)) for a, b, _ in hist],
                path=np.array([lo + c * (hi - lo) for _, _, c in hist]))

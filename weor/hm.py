"""
hm.py - history matching with the Ensemble Smoother with Multiple Data Assimilation (ES-MDA),
Emerick & Reynolds (2013), with distance-based localisation (Gaspari-Cohn).

Uncertain parameters: ln k and porosity of every active cell, fault transmissibilities, kv/kh,
relative-permeability end points and exponents, aquifer size and productivity.
Data: quarterly water cut, GOR and flowing bottom-hole pressure. The last `n_blind` months are never used.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List

import numpy as np

from .case import Case, DATA, Observations, Params, clip_scalars, P

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

_CASE: Dict[str, Case] = {}


def get_case(key) -> Case:
    if key.startswith("projects/"):
        from .project import folder, load_case
        sl = key.split("/", 1)[1]
        t = tuple(os.path.getmtime(os.path.join(folder(sl), f)) for f in ("project.json", "run.json", "history.npz"))
        if key not in _CASE or _CASE[key][0] != t:
            _CASE[key] = (t, load_case(sl))
        return _CASE[key][1]
    if key not in _CASE:
        c = Case(key)
        fn = os.path.join(DATA, key, "obs.npz")
        if os.path.exists(fn):
            c.obs = Observations.load(fn)
        c.logs(); c.ntg()
        _CASE[key] = c
    return _CASE[key]


SERIES = ["qo", "qw", "wct", "gor", "bhp"]


def run_member(key, prm: Params):
    c = get_case(key)
    try:
        m, r = c.run_history(prm)
        out = dict(qo=r.rate["qo"], qw=r.rate["qw"], wct=r.wwct(), gor=r.wgor(), bhp=r.bhp, pavg=r.pavg, cumo=r.cum["qo"],
                   stoiip=r.stoiip)
        ok = np.isfinite(r.pavg).all()
        return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()} if ok else None
    except Exception:
        return None


def run_ensemble(key, members: List[Params], workers=None, progress=None):
    workers = workers or max(1, min(os.cpu_count() or 1, 8))
    out = [None] * len(members)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        fut = {ex.submit(run_member, key, m): i for i, m in enumerate(members)}
        for n, f in enumerate(as_completed(fut)):
            out[fut[f]] = f.result()
            if progress:
                progress((n + 1) / len(members))
    return out


def quarterly(a, nq):
    """Mean of the available points in each quarter; nan when none."""
    b = a[:nq * 3].reshape(nq, 3, -1)
    n = np.isfinite(b).sum(1)
    return np.where(n > 0, np.nansum(b, 1) / np.maximum(n, 1), np.nan), n


def data_vector(c: Case, inflate=1.0, every=1):
    """Observations, error std, (type, quarter, well) index of the calibration period.
    `every`: use only each n-th quarter (1 = quarterly, 2 = half-yearly, 4 = yearly data)."""
    o = c.obs
    nq = (c.cs.n_hist - c.cs.n_blind) // 3
    d, s, ix = [], [], []
    for t, (arr, name) in enumerate(((o.wct, "wct"), (o.gor, "gor"), (o.bhp, "bhp"))):
        q, n = quarterly(np.where(np.isfinite(arr), arr, np.nan), nq)
        for (i, j) in np.argwhere(np.isfinite(q)):
            if (i + 1) % every:
                continue
            v = q[i, j]
            d.append(v)
            s.append({"wct": 0.045, "gor": 0.10 * v, "bhp": 5.0}[name] * inflate)
            ix.append((t, i, j))
    return np.array(d), np.array(s), np.array(ix), nq


def predict_vector(c: Case, sim, ix, nq):
    qs = []
    for a, o in ((sim["wct"], c.obs.wct), (sim["gor"], c.obs.gor), (sim["bhp"], c.obs.bhp)):
        v = np.where(np.isfinite(a), a, 0)
        m = np.where(np.isfinite(o), v, np.nan)
        qs.append(quarterly(m, nq)[0])
    return np.array([qs[t][i, j] for t, i, j in ix])


def gaspari_cohn(r):
    r = np.abs(r)
    a = -0.25 * r ** 5 + 0.5 * r ** 4 + 0.625 * r ** 3 - 5 / 3 * r ** 2 + 1
    with np.errstate(divide="ignore", invalid="ignore"):
        b = r ** 5 / 12 - 0.5 * r ** 4 + 0.625 * r ** 3 + 5 / 3 * r ** 2 - 5 * r + 4 - 2 / (3 * r)
    return np.where(r <= 1, a, np.where(r < 2, b, 0.0))


def esmda(key, ne=100, na=4, inflate=1.6, radius=1100.0, seed=1, workers=None, progress=None, log=print, every=1, on_iter=None, start=None):
    """Returns prior and posterior parameters and simulated histories.
    `inflate` multiplies the assumed measurement error (larger = looser match); `on_iter(it, sims, J)` sees every iteration;
    `start`: (parameters, simulated histories) of an ensemble that was already run."""
    c = get_case(key)
    rng = np.random.default_rng(seed)
    ens = list(start[0]) if start else [c.prior(seed * 1000 + i) for i in range(ne)]
    prior = ens
    d, sd, ix, nq = data_vector(c, inflate, every)
    names = list(ens[0].s)
    x, y = c.grid.xc[c.grid.ijk[:, 0], c.grid.ijk[:, 1]], c.grid.yc[c.grid.ijk[:, 0], c.grid.ijk[:, 1]]
    wxy = np.array([[c.grid.xc[w.ij], c.grid.yc[w.ij]] for w in c.wells])
    rho_w = gaspari_cohn(np.hypot(x[:, None] - wxy[:, 0], y[:, None] - wxy[:, 1]) / radius)
    hist, prior_sim = [], None
    for it in range(na + 1):
        cb = (lambda f, it=it: progress((it + f) / (na + 1), it)) if progress else None
        sims = list(start[1]) if start and it == 0 else run_ensemble(key, ens, workers, cb)
        good = [i for i, s in enumerate(sims) if s is not None]
        ens = [ens[i] for i in good]; sims = [sims[i] for i in good]
        D = np.array([predict_vector(c, s, ix, nq) for s in sims]).T        # nd x ne
        mis = (((D - d[:, None]) / (sd[:, None] / inflate)) ** 2)
        J = mis.mean(0)
        hist.append(dict(J=J, by=[mis[ix[:, 0] == t].mean() for t in range(3)]))
        log(f"iteration {it}: members {len(ens)}, normalised mismatch median {np.median(J):.2f}, min {J.min():.2f}, "
            f"wct/gor/bhp " + " / ".join(f"{x:.2f}" for x in hist[-1]["by"]))
        if on_iter:
            on_iter(it, sims, J)
        if it == 0:
            prior, prior_sim = ens, sims
        if it == na:
            break
        n = len(ens)
        al = float(na)
        dD = (D - D.mean(1, keepdims=True)) / sd[:, None] / np.sqrt(n - 1)
        U, S, Vt = np.linalg.svd(dD, full_matrices=False)
        k = int(np.searchsorted(np.cumsum(S ** 2) / (S ** 2).sum(), 0.995)) + 1
        U, S, Vt = U[:, :k], S[:k], Vt[:k]
        E = (d[:, None] + np.sqrt(al) * sd[:, None] * rng.standard_normal((len(d), n)) - D) / sd[:, None]
        W = (Vt.T * (S / (S ** 2 + al)))            # ne x k
        # scalars: global update
        A = np.array([[e.s[q] for e in ens] for q in names])
        dA = (A - A.mean(1, keepdims=True)) / np.sqrt(n - 1)
        A = A + dA @ W @ (U.T @ E)
        # fields: localised update, grouped by the well that owns the data
        new = {}
        for f in ("lnk", "poro"):
            M = np.array([getattr(e, f) for e in ens]).T
            dM = (M - M.mean(1, keepdims=True)) / np.sqrt(n - 1)
            K = dM @ W                               # nm x k
            for w in range(len(c.wells)):
                sel = ix[:, 2] == w
                if sel.any():
                    r = rho_w[:, w]
                    q = r > 0
                    M[q] += r[q, None] * (K[q] @ (U[sel].T @ E[sel]))
            new[f] = M
        ens = [Params(np.clip(new["lnk"][:, i], -3, 9), np.clip(new["poro"][:, i], 0.04, 0.37),
                      clip_scalars(dict(zip(names, A[:, i])))) for i in range(n)]
    return dict(prior=prior, prior_sim=prior_sim, post=ens, post_sim=sims, J=[h["J"] for h in hist],
                by=[h["by"] for h in hist], d=d, sd=sd / inflate, ix=ix)


# ------------------------------------------------------------------ storage
def save_hm(key, H, keep=100):
    fn = os.path.join(DATA, key, "hm.npz")
    out = {}
    for tag in ("prior", "post"):
        P_ = H[tag][:keep]
        out[tag + "_lnk"] = np.array([p.lnk for p in P_], dtype=np.float16)
        out[tag + "_poro"] = np.array([p.poro for p in P_], dtype=np.float16)
        out[tag + "_s"] = np.array([[p.s[k] for k in P_[0].s] for p in P_])
        S = H[tag + "_sim"][:keep]
        for k in ("wct", "gor", "bhp", "qo"):
            out[f"{tag}_sim_{k}"] = np.array([s[k] for s in S], dtype=np.float16 if k != "qo" else np.float32)
        for k in ("pavg", "cumo", "stoiip"):
            out[f"{tag}_sim_{k}"] = np.array([s[k] for s in S], dtype=np.float32)
    out["names"] = np.array(list(H["post"][0].s))
    n = max(len(j) for j in H["J"])
    out["J"] = np.array([np.pad(j, (0, n - len(j)), constant_values=np.nan) for j in H["J"]])
    out["by"] = np.array(H["by"])
    np.savez_compressed(fn, **out)


def load_hm(key):
    fn = os.path.join(DATA, key, "hm.npz")
    if not os.path.exists(fn):
        return None
    with np.load(fn) as z:
        d = {k: z[k] for k in z.files}
    names = [str(x) for x in d["names"]]
    for tag in ("prior", "post"):
        d[tag] = [Params(d[tag + "_lnk"][i].astype(float), d[tag + "_poro"][i].astype(float), dict(zip(names, map(float, d[tag + "_s"][i]))))
                  for i in range(len(d[tag + "_s"]))]
    d["names"] = names
    return d


def save_stages(key, stages):
    """Simulated histories of the intermediate ES-MDA iterations: {iteration: sims}. They give real models of every match quality."""
    out = {}
    for it, S in stages.items():
        for k in ("wct", "gor", "bhp", "qo"):
            out[f"{it}_{k}"] = np.array([s[k] for s in S], dtype=np.float16 if k != "qo" else np.float32)
        for k in ("pavg", "cumo"):
            out[f"{it}_{k}"] = np.array([s[k] for s in S], dtype=np.float32)
    np.savez_compressed(os.path.join(DATA, key, "stages.npz"), **out)


def load_stages(key):
    fn = os.path.join(DATA, key, "stages.npz")
    if not os.path.exists(fn):
        return {}
    out = {}
    with np.load(fn) as z:
        for n in z.files:
            it, _, k = n.partition("_")
            out.setdefault(int(it), {})[k] = z[n]
    return out


def best_member(H):
    """Posterior member with the lowest mismatch in the calibration period."""
    J = H["J"][-1]
    return int(np.nanargmin(J[:len(H["post"])]))


def match_quality(c: Case, sims_wct, sims_gor, sims_bhp):
    """RMSE of the ensemble median and P10-P90 coverage, calibration and blind periods."""
    nb = c.cs.n_hist - c.cs.n_blind
    rows = []
    rng = np.random.default_rng(0)
    for nm, s, o in (("wct", sims_wct, c.obs.wct), ("gor", sims_gor, c.obs.gor), ("bhp", sims_bhp, c.obs.bhp)):
        s = np.where(np.isfinite(s), s, np.nan).astype(float)
        # predictive distribution of a measurement = model spread + measurement error
        e0 = rng.standard_normal(s.shape)
        noisy = s + e0 * {"wct": 0.025, "gor": 0.07 * np.nan_to_num(s), "bhp": 4.0}[nm]
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                med, lo, hi = np.nanmedian(s, 0), np.nanpercentile(noisy, 10, 0), np.nanpercentile(noisy, 90, 0)
        for per, sl in (("cal", slice(0, nb)), ("blind", slice(nb, None))):
            e = med[sl] - o[sl]
            ok = np.isfinite(e)
            cov = ((o[sl] >= lo[sl]) & (o[sl] <= hi[sl]))[ok].mean()
            rel = np.sqrt(np.mean((e[ok] / np.maximum(o[sl][ok], 1e-6)) ** 2)) if nm == "gor" else np.nan
            rows.append(dict(var=nm, period=per, rmse=float(np.sqrt(np.mean(e[ok] ** 2))), rel=float(rel), bias=float(np.mean(e[ok])),
                             cover=float(cov), n=int(ok.sum())))
    return rows

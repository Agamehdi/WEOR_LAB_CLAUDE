"""
diagnostics.py - reservoir-engineering analysis of a run or of measured data:
flow diagnostics (time of flight, injector-producer allocation, Lorenz), streamlines,
capacitance-resistance model, decline curves, Chan and Hall plots, sweep decomposition.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit, nnls
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from .model import I, Model, P, Result


# ------------------------------------------------------------------ flow diagnostics
def flow_diagnostics(m: Model, flux, roles=None):
    """Steady-flux tracer and time-of-flight equations (upwind, one solve per injector)."""
    n = m.n
    c1, c2, v = m.g.c1, m.g.c2, flux[:, 1]
    up, dn = np.where(v >= 0, c1, c2), np.where(v >= 0, c2, c1)
    q = np.abs(v)
    div = np.bincount(dn, q, n) - np.bincount(up, q, n)      # net inflow; >0 sink, <0 source
    sink, src = np.maximum(div, 0), np.maximum(-div, 0)
    out = np.bincount(up, q, n) + sink
    eps = 1e-9 * max(q.max(), 1e-12)
    A = coo_matrix((np.r_[out + eps, -q], (np.r_[np.arange(n), dn], np.r_[np.arange(n), up])), shape=(n, n)).tocsc()
    lu = splu(A)
    owner = {}
    names = m.names
    inj, prod = [], []
    for k, w in enumerate(m.wells):
        cells = m.w.cell[m.w.ptr[k]:m.w.ptr[k + 1]]
        kind = roles.get(w.name, w.kind) if roles else w.kind
        if kind == I and src[cells].sum() > 1e-3:
            inj.append((names[k], cells))
        elif kind == P and sink[cells].sum() > 1e-3:
            prod.append((names[k], cells))
    C = np.zeros((n, len(inj)))
    for a, (_, cells) in enumerate(inj):
        b = np.zeros(n)
        b[cells] = src[cells]
        C[:, a] = lu.solve(b)
    C = np.clip(C, 0, 1)
    alloc = np.zeros((len(inj), len(prod)))
    ptot = np.zeros(len(prod))
    for b, (_, cells) in enumerate(prod):
        alloc[:, b] = (sink[cells, None] * C[cells]).sum(0)
        ptot[b] = sink[cells].sum()
    tof = lu.solve(m.pvref)
    B = coo_matrix((np.r_[np.bincount(dn, q, n) + src + eps, -q], (np.r_[np.arange(n), up], np.r_[np.arange(n), dn])), shape=(n, n)).tocsc()
    tofb = splu(B).solve(m.pvref)
    inside = C.sum(1) > 0.05
    # F-Phi curve from total travel time
    tt = np.maximum(tof + tofb, 1e-3)[inside]
    pv = m.pvref[inside]
    o = np.argsort(tt)
    phi = np.r_[0, np.cumsum(pv[o])]
    f = np.r_[0, np.cumsum(pv[o] / tt[o])]
    phi, f = phi / phi[-1], f / f[-1]
    lor = float(2 * (np.trapezoid(f, phi) - 0.5))
    return dict(inj=[a for a, _ in inj], prod=[b for b, _ in prod], alloc=alloc, ptot=ptot, tof=tof, tofb=tofb, C=C, phi=phi, F=f, lorenz=lor)


def streamlines(m: Model, flux, n_lines=260, roles=None, max_steps=400, seed=0):
    """Pollock tracing in index space from injector faces. Across faults the line follows the largest flux."""
    g = m.grid
    nx, ny, nz = g.nx, g.ny, g.nz
    F = np.zeros((m.n, 6))                       # outflow through I- I+ J- J+ K- K+
    nxt = -np.ones((m.n, 6), dtype=int)
    big = np.zeros((m.n, 6))
    v = flux[:, 1]
    for a, b, d, q in zip(m.g.c1, m.g.c2, g.cdir, v):
        F[a, 2 * d + 1] += q
        F[b, 2 * d] -= q
        if abs(q) > big[a, 2 * d + 1]:
            big[a, 2 * d + 1] = abs(q); nxt[a, 2 * d + 1] = b
        if abs(q) > big[b, 2 * d]:
            big[b, 2 * d] = abs(q); nxt[b, 2 * d] = a
    rng = np.random.default_rng(seed)
    seeds, wt = [], []
    pc = set()
    for k, w in enumerate(m.wells):
        kind = roles.get(w.name, w.kind) if roles else w.kind
        cells = m.w.cell[m.w.ptr[k]:m.w.ptr[k + 1]]
        if kind == I:
            for c in cells:
                for f in range(4):
                    if F[c, f] > 0 and nxt[c, f] >= 0:
                        seeds.append((c, f)); wt.append(F[c, f])
        elif kind == P:
            pc.update(cells.tolist())
    if not seeds:
        return []
    wt = np.array(wt) / np.sum(wt)
    pick = rng.choice(len(seeds), size=n_lines, p=wt)
    zc = g.zc
    out = []
    for s in pick:
        c, f = seeds[s]
        u = rng.random(3)
        ax, sd = f // 2, f % 2
        c = nxt[c, f]
        u[ax] = 0.0 if sd == 1 else 1.0
        pts, tt, t = [], [], 0.0
        for _ in range(max_steps):
            i, j, k = g.ijk[c]
            def xyz(u):
                a, b = u[0], u[1]
                bil = lambda q: (q[0, 0] * (1 - a) * (1 - b) + q[1, 0] * a * (1 - b) + q[0, 1] * (1 - a) * b + q[1, 1] * a * b)
                z0, z1 = bil(zc[i, j, k]), bil(zc[i, j, k + 1])
                return bil(g.cx[i, j]), bil(g.cy[i, j]), z0 + (z1 - z0) * u[2]
            pts.append(xyz(u)); tt.append(t)
            if c in pc:
                break
            pv = m.pvref[c]
            best, bf = 1e30, -1
            vel = []
            for d in range(3):
                v0, v1 = -F[c, 2 * d] / pv, F[c, 2 * d + 1] / pv      # + direction velocities at both faces
                gr = v1 - v0
                vu = v0 + gr * u[d]
                vel.append((v0, gr, vu))
                if abs(vu) < 1e-15:
                    continue
                tgt = 1.0 if vu > 0 else 0.0
                vt = v1 if vu > 0 else v0
                if vt * vu <= 0:
                    continue
                dt = (tgt - u[d]) / vu if abs(gr) < 1e-12 * abs(vu) + 1e-18 else np.log(vt / vu) / gr
                if 0 <= dt < best:
                    best, bf = dt, 2 * d + (1 if vu > 0 else 0)
            if bf < 0 or nxt[c, bf] < 0:
                break
            for d in range(3):
                v0, gr, vu = vel[d]
                u[d] = u[d] + vu * best if abs(gr) < 1e-15 else u[d] + vu * (np.exp(np.clip(gr * best, -50, 50)) - 1) / gr
            u = np.clip(u, 0, 1)
            t += best
            u[bf // 2] = 0.0 if bf % 2 else 1.0
            c = nxt[c, bf]
        if len(pts) > 2:
            out.append((np.array(pts), np.array(tt)))
    return out


# ------------------------------------------------------------------ data-driven models
def crm(t, liq, inj, bhp, smooth=3):
    """Producer-based capacitance-resistance model with bottom-hole pressure term (CRMP).

    liq [nt, np], inj [nt, ni], bhp [nt, np] (nan allowed). For every producer the time constant is
    scanned and the gains are found by non-negative least squares."""
    dt = np.diff(t)
    npd, ni = liq.shape[1], inj.shape[1]
    Fm, tau, r2, fit = np.zeros((ni, npd)), np.zeros(npd), np.full(npd, np.nan), np.full(liq.shape, np.nan)
    J = np.zeros(npd)
    for j in range(npd):
        q = liq[:, j]
        p = bhp[:, j].copy()
        on = q > 1
        ok = np.isfinite(p)
        if on.sum() < 24 or ok.sum() < 12:
            continue
        p = np.interp(t, t[ok], p[ok])
        k0 = int(np.argmax(on))
        rows = np.arange(k0 + 1, len(t))
        rows = rows[on[rows] & on[rows - 1]]
        best = None
        for ta in np.geomspace(5, 1500, 28):
            e = np.exp(-dt[rows - 1] / ta)
            y = q[rows] - e * q[rows - 1]
            A = np.column_stack([(1 - e)[:, None] * inj[rows], -(1 - e) * ta * (p[rows] - p[rows - 1]) / dt[rows - 1], (1 - e)])
            sc = np.maximum(np.abs(A).max(0), 1e-12)
            # weak ridge keeps poorly observed injectors near zero
            lam = 0.02 * np.sqrt(len(y))
            x, _ = nnls(np.vstack([A / sc, lam * np.eye(A.shape[1])]), np.r_[y, np.zeros(A.shape[1])])
            x = x / sc
            res = ((A @ x - y) ** 2).sum()
            if best is None or res < best[0]:
                best = (res, ta, x, A @ x + e * q[rows - 1], rows)
        res, tau[j], x, yh, rows = best
        Fm[:, j], J[j] = x[:ni], x[ni]
        fit[rows, j] = yh
        r2[j] = 1 - ((q[rows] - yh) ** 2).sum() / max(((q[rows] - q[rows].mean()) ** 2).sum(), 1e-9)
    s = Fm.sum(1)
    Fm = np.where(s[:, None] > 1, Fm / np.maximum(s[:, None], 1e-9), Fm)
    return dict(f=Fm, tau=tau, r2=r2, fit=fit, J=J)


def arps(t, qi, D, b):
    return qi / (1 + b * D * t) ** (1 / b)


def decline(t, q, window=36):
    """Arps hyperbolic fit of the last `window` points; t in days."""
    ok = np.isfinite(q) & (q > 0)
    t, q = t[ok][-window:], q[ok][-window:]
    # months with wells shut in are not decline: drop points more than 12 % under the running 80th percentile
    ref = np.array([np.percentile(q[max(0, i - 7):i + 8], 80) for i in range(len(q))])
    if (q > 0.88 * ref).sum() >= 12:
        t, q = t[q > 0.88 * ref], q[q > 0.88 * ref]
    x = t - t[0]
    try:
        p, cov = curve_fit(arps, x, q, p0=[q[0], 3e-4, 0.5], bounds=([0, 1e-7, 0.01], [10 * q.max(), 0.05, 1.0]), maxfev=20000)
    except Exception:
        return None
    return dict(qi=p[0], D=p[1], b=p[2], t0=t[0], r2=1 - ((arps(x, *p) - q) ** 2).sum() / max(((q - q.mean()) ** 2).sum(), 1e-9))


def chan(t, qo, qw):
    """Water-oil ratio and its time derivative for the Chan diagnostic plot."""
    ok = (qo > 0.5) & (qw > 0)
    if ok.sum() < 8:
        return None
    tt = t[ok] - t[ok][0] + 30
    w = qw[ok] / qo[ok]
    lw = np.log(np.maximum(w, 1e-5)); lt = np.log(tt)
    k = 5
    d = np.full(len(w), np.nan)
    for i in range(k, len(w) - k):
        c = np.polyfit(tt[i - k:i + k + 1], w[i - k:i + k + 1], 1)
        d[i] = c[0]
    return tt, w, np.where(d > 0, d, np.nan)


def hall(t, wi, bhp, pres):
    """Hall integral (bar.day) against cumulative injection."""
    ok = np.isfinite(bhp) & (wi > 1)
    if ok.sum() < 6:
        return None
    b = np.interp(t, t[ok], bhp[ok])
    dt = np.diff(np.r_[t[0] - (t[1] - t[0]), t])
    on = wi > 1
    H = np.cumsum(np.where(on, (b - pres) * dt, 0))
    W = np.cumsum(wi * dt)
    dH = np.gradient(H, np.maximum(W, 1e-9), edge_order=1) * W
    return W[on], H[on]


def sweep(so0, so, pv, bo_ratio=1.0, thr=0.04):
    """Recovery split into volumetric sweep and displacement efficiency (by oil saturation)."""
    oil0 = so0 * pv
    tot = oil0.sum()
    con = (so0 - so) > thr
    Ev = oil0[con].sum() / tot
    Ed = ((so0 - so) * pv)[con].sum() / max(oil0[con].sum(), 1e-9)
    return dict(Ev=float(Ev), Ed=float(Ed), E=float(((so0 - so) * pv).sum() / tot))


def dykstra_parsons(k):
    k = np.sort(np.asarray(k))[::-1]
    p = (np.arange(len(k)) + 0.5) / len(k)
    from scipy.stats import norm
    c = np.polyfit(norm.ppf(p), np.log(k), 1)
    return float(1 - np.exp(c[0]))


def lorenz_static(k, phi, h):
    o = np.argsort(-(k / phi))
    F = np.r_[0, np.cumsum((k * h)[o])]; C = np.r_[0, np.cumsum((phi * h)[o])]
    F, C = F / F[-1], C / C[-1]
    return C, F, float(2 * (np.trapezoid(F, C) - 0.5))

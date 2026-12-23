"""
validation.py - analytical checks of the simulator (each returns curves, a metric and a criterion).

The comparison with the independent simulator OPM Flow is stored in data/opm_check.npz and is
re-created with tools/opm_check.py.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.special import erfc

from . import engine as E
from .fluids import Fluid, RockFluid, oil_props
from .geology import FieldSpec, Grid, LayerSpec, Rock
from .model import Aquifer, I, Model, P, WellDef


class BoxGrid(Grid):
    """Flat box used by the one-dimensional checks."""

    def _zcorn(self, seed):
        nx, ny, nz = self.nx, self.ny, self.nz
        z = np.zeros((nx, ny, nz + 1, 2, 2))
        z[:, :, 0] = self.spec.crest
        for k, lay in enumerate(self.spec.layers):
            z[:, :, k + 1] = z[:, :, k] + lay.h
        self.zc = z
        self.ztop = z[:, :, 0]
        self.cx = np.zeros((nx, ny, 2, 2)); self.cy = np.zeros((nx, ny, 2, 2))
        for a in (0, 1):
            for b in (0, 1):
                self.cx[:, :, a, b] = self.X[a:nx + a, b:ny + b]
                self.cy[:, :, a, b] = self.Y[a:nx + a, b:ny + b]


def tube(n=200, dx=5.0, A=(20.0, 10.0), k=500.0, phi=0.2, fluid=None, rf=None):
    fs = FieldSpec(nx=n, ny=1, dx=dx, dy=A[0], crest=2000, owc=2600, pi=300 + 600 * 0.08, margin=0, faults=[],
                   layers=[LayerSpec("L", "L", A[1], phi, k, 1.0)])
    g = BoxGrid(fs)
    one = np.ones(g.n)
    fl = fluid or Fluid(rsi=60, temp=78, pref=300, co=1e-6, cw=1e-6, cr=1e-7)
    r = rf or RockFluid(pc_entry=0.0, swc_slope=0.0, land=0)
    w = [WellDef("I", [(0, 0, 0)], I), WellDef("P", [(n - 1, 0, 0)], P)]
    m = Model(g, Rock(phi * one, k * one, one, 1.0, 1.0), fl, r, w, aquifer=Aquifer(0, 0))
    m.x = (np.arange(n) + 0.5) * dx
    m.Lx, m.PV = n * dx, float(m.pvref.sum())
    return m


def _run(m, q, pvi, conc=None, Tinj=None, gas=False, thermal=False, cfl=0.45, nstep=40, bhp=250.0):
    c = m.start()
    t = pvi * m.PV / q
    kw = dict(conc=conc or dict(salt=m.fluid.salinity))
    if Tinj is not None:
        kw["Tinj"] = Tinj
    if gas:
        Bs = np.interp(300 / 2, np.arange(len(m.tab)), m.tab[:, 5])
        m.set("I", on=1, kind=I, qw=0, qg=0, qs=q / Bs, bhplim=2000, **kw)
    else:
        m.set("I", on=1, kind=I, qw=q / m.fp[2], bhplim=2000, **kw)
    m.set("P", on=1, kind=P, target=1e6, bhplim=bhp)
    for s in np.linspace(t / nstep, t, nstep):
        m.step(c, s, dtmax=t / 50, cfl=cfl, thermal=thermal, tol=1e-6)
    return c, t


def ff_curve(rf, muw, muo, n=4001):
    s = np.linspace(rf.swc, 1 - rf.sorw, n)
    x = (s - rf.swc) / (1 - rf.swc - rf.sorw)
    kw, ko = rf.krwe * x ** rf.nw, rf.kroe * (1 - x) ** rf.now
    return s, (kw / muw) / (kw / muw + ko / muo)


def buckley_leverett():
    m = tube()
    c, t = _run(m, 20.0, 0.25)
    p = c["st"].p.mean()
    bo, muo = oil_props(m.tab, m.fp, m.rsi, p)
    s, f = ff_curve(m.rf, m.fp[4], float(muo))
    slope = (f - f[0]) / np.maximum(s - s[0], 1e-9)
    i = int(np.argmax(slope[1:]) + 1)
    df = np.gradient(f, s)
    sx = np.concatenate([s[i:][::-1], [s[0], s[0]]])
    xx = np.concatenate([(df[i:] * 0.25)[::-1], [slope[i] * 0.25, 1.0]]) * m.Lx
    xf = slope[i] * 0.25 * m.Lx
    sim = c["st"].sw.copy()
    ana = np.interp(m.x, xx, sx)
    err = float(np.mean(np.abs(sim - ana)))
    return dict(id="bl", az="Buckley–Leverett water front", en="Buckley–Leverett water front", x=m.x, sim=sim, ax=xx, ana=sx,
                xl="x, m", yl="Sw", metric=err, crit=0.02, unit="mean |ΔSw|", ok=err < 0.02,
                note=f"front {xf:.0f} m")


def polymer_front():
    rf = RockFluid(pc_entry=0.0, swc_slope=0.0, land=0, rrf=1.0, ipv=0.0, sal_exp=0.0, p_ads=0.06, p_ads_b=50.0)
    m = tube(n=300, dx=5.0, rf=rf, fluid=Fluid(rsi=60, temp=78, pref=300, co=1e-6, cw=1e-6, cr=1e-7, visc_mult=4.0))
    cp = 1.0
    pvi = 0.35
    c, t = _run(m, 20.0, pvi, conc=dict(salt=m.fluid.salinity, poly=cp), cfl=0.35)
    p = c["st"].p.mean()
    _, muo = oil_props(m.tab, m.fp, m.rsi, p)
    mult = 1 + rf.fh1 * cp + rf.fh2 * cp ** 2 + rf.fh3 * cp ** 3
    s, f = ff_curve(rf, m.fp[4], float(muo))
    _, fp = ff_curve(rf, m.fp[4] * mult, float(muo))
    D = rf.p_ads * rf.p_ads_b * cp / (1 + rf.p_ads_b * cp) * m.vb[0] / m.pvref[0] / cp * m.fp[2]
    # polymer shock: tangent from (-D, 0) to the polymer fractional-flow curve
    q = fp / (s + D)
    i = int(np.argmax(q)); vp = q[i]
    # oil bank: same velocity on the water curve
    j = int(np.argmin(np.abs(f - vp * (s + D))[: np.searchsorted(s, s[i])]))
    v1 = (f[j] - f[0]) / (s[j] - s[0])
    d = np.gradient(fp, s)
    xx = np.concatenate([(d[i:] * pvi)[::-1], [vp * pvi, v1 * pvi, v1 * pvi, 1]]) * m.Lx
    sx = np.concatenate([s[i:][::-1], [s[j], s[j], s[0], s[0]]])
    xx = np.maximum.accumulate(xx + np.arange(len(xx)) * 1e-9)
    ana = np.interp(m.x, xx, sx)
    sim = c["st"].sw.copy()
    err = float(np.mean(np.abs(sim - ana)))
    return dict(id="poly", az="Polymer flood: two fronts and oil bank", en="Polymer flood: two fronts and oil bank", x=m.x, sim=sim, ax=xx,
                ana=sx, xl="x, m", yl="Sw", metric=err, crit=0.025, unit="mean |ΔSw|", ok=err < 0.025, note=f"μp/μw = {mult:.1f}")


def heat_front():
    rf = RockFluid(pc_entry=0.0, swc_slope=0.0, land=0, sorw=0.0, swc=0.0, nw=1.0, krwe=1.0)
    m = tube(n=200, dx=2.0, A=(20, 10), rf=rf)
    m.N0[:, 0] = m.pvref * np.exp(m.fp[6] * (m.p0 - m.fp[5])) / (m.fp[2] * np.exp(-m.fp[3] * (m.p0 - m.fp[5])))
    m.N0[:, 1:] = 0
    m.sw0[:] = 1; m.so0[:] = 0
    m.M0[:, E.SALT] = m.N0[:, 0] * m.fluid.salinity
    T0, Ti = m.fluid.temp, m.fluid.temp + 40
    q = 20.0
    c, t = _run(m, q, 1.6, Tinj=Ti, thermal=True, nstep=60)
    Cw = m.fp[9] / m.fp[2] * 4.1
    phi = 0.2
    MR = 2100.0 * (1 - phi) + phi * Cw
    u = q / 200.0
    vT = u * Cw / MR
    lam, kap, h = 150.0, 0.075, 10.0
    xx = np.linspace(0.5, m.Lx, 400)
    tau = t - xx / vT
    th = np.where(tau > 0, erfc(lam * xx / (h * Cw * u * np.sqrt(kap * np.maximum(tau, 1e-9)))), 0)
    sim = c["st"].T.copy()
    ana = T0 + (Ti - T0) * th
    err = float(np.mean(np.abs(sim - np.interp(m.x, xx, ana))) / (Ti - T0))
    return dict(id="heat", az="Hot water: Lauwerier solution with heat loss", en="Hot water: Lauwerier solution with heat loss",
                x=m.x, sim=sim, ax=xx, ana=ana, xl="x, m", yl="T, °C", metric=err, crit=0.03, unit="mean |ΔT|/ΔT₀", ok=err < 0.03, note="")


def miscible_front():
    om = 0.6
    rf = RockFluid(pc_entry=0.0, swc_slope=0.0, land=0, omega=om, sorm=0.0)
    m = tube(n=300, dx=5.0, rf=rf, fluid=Fluid(rsi=60, temp=78, pref=300, co=1e-6, cw=1e-6, cr=1e-7, mmp=200))
    m.g.T[:] *= 40            # small pressure drop keeps the solvent density nearly constant
    m.w.WI[:] *= 40; m.WI0[:] *= 40
    pvi = 0.25
    Swc = rf.swc
    c, t = _run(m, 20.0, pvi, gas=True, cfl=0.35, bhp=300.0)
    p = float(c["st"].p.mean())
    _, muo = oil_props(m.tab, m.fp, m.rsi, p)
    mus = float(np.interp(p / 2, np.arange(len(m.tab)), m.tab[:, 6]))
    K = (float(muo) / mus) ** (1 - om)
    s = np.linspace(0, 1, 2001)
    d = K / (1 + (K - 1) * s) ** 2
    inj = float(c["acc"][6] * np.interp(p / 2, np.arange(len(m.tab)), m.tab[:, 5]))
    xx = d[::-1] * inj / (m.PV * (1 - Swc)) * m.Lx
    sx = s[::-1]
    sim = c["st"].ss / (1 - c["st"].sw)
    ana = np.interp(m.x, xx, sx, right=0.0, left=1.0)
    err = float(np.mean(np.abs(sim - ana)))
    return dict(id="misc", az="Miscible CO₂: Todd–Longstaff profile", en="Miscible CO₂: Todd–Longstaff profile", x=m.x, sim=sim,
                ax=np.concatenate([xx, [m.Lx]]), ana=np.concatenate([sx, [0]]), xl="x, m", yl="CO₂ fraction", metric=err, crit=0.03, unit="mean |ΔS|",
                ok=err < 0.03, note=f"K = {K:.1f}")


def tracer_front():
    """Low-salinity bank: salt front behind the water front, conservation of salt."""
    m = tube()
    c, t = _run(m, 20.0, 0.4, conc=dict(salt=1.0))
    s = c["st"]
    tot = s.M[:, E.SALT].sum() + c["wacc"][1, 10 + E.SALT] - c["wacc"][0, 4] * 1.0
    err = float(abs(tot / m.M0[:, E.SALT].sum() - 1))
    x = s.M[:, E.SALT] / s.N[:, 0]
    return dict(id="salt", az="Salt balance (low-salinity water)", en="Salt balance (low-salinity water)", x=m.x, sim=x, ax=m.x, ana=None, xl="x, m",
                yl="g/l", metric=err, crit=1e-6, unit="relative error", ok=err < 1e-6, note="")


CHECKS = [buckley_leverett, polymer_front, miscible_front, heat_front, tracer_front]


def run_all():
    return [f() for f in CHECKS]

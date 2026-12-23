"""
case.py - the synthetic field study: reference ("true") reservoir, field operations, noisy
observations and the uncertain simulation model that is calibrated to them.

Workflow (twin experiment, as in the PUNQ-S3 and Brugge benchmark studies)
    1. A reference reservoir with sinuous channels and its own rock-fluid parameters is generated.
    2. It is produced with a realistic field plan. Rates, water cut, GOR and BHP are 'measured' with
       random noise, gauge bias, shut-ins and missing points. These are the observations.
    3. The engineer's model never sees the reference. It only knows the logs at the wells, the
       structure and the observations. Channels are absent from its geostatistics, so a perfect
       match is impossible by construction.
"""
from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional

import numpy as np

from .fluids import Fluid, RockFluid
from .geology import FieldSpec, Grid, Rock, make_rock, preset, well_logs
from .model import Aquifer, I, Model, P, WellDef

MONTH = 30.4375
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


@dataclass
class CaseSpec:
    key: str
    start: str = "2012-01-01"
    n_hist: int = 168                # months of history
    n_blind: int = 24                # last months withheld from calibration
    n_prod: int = 14
    n_inj: int = 6
    seed: int = 11
    q_liq: float = 185.0             # plateau liquid rate per producer
    q_inj: float = 420.0
    inj_start: int = 26              # month of first injection
    bhp_prod: float = 95.0
    bhp_inj: float = 400.0
    vrr: float = 0.95
    drill_every: int = 3


def case_setup(key: str):
    """Field specification, fluid, engineer's prior rock-fluid data and the hidden reference values."""
    fs = preset(key)
    if key == "anticline":
        cs = CaseSpec(key)
        fl = Fluid(api=26, rsi=90, temp=fs.temp, pref=fs.pi, visc_mult=1.9, mmp=205)
        rf = RockFluid()
        aq = Aquifer(28, 45)
        truth = dict(rf=dict(sorw=0.245, krwe=0.37, nw=2.35, now=2.45, sorg=0.17), aq=(20, 32), fault=(0.012, 0.22, 0.10),
                     kvkh=0.055)
    elif key == "heavy":
        cs = CaseSpec(key, n_prod=16, n_inj=6, q_liq=75, q_inj=190, bhp_prod=28, bhp_inj=205, inj_start=30, seed=23)
        fl = Fluid(api=20, rsi=17, gas_sg=0.65, temp=fs.temp, pref=fs.pi, visc_mult=1.15, mmp=190, salinity=35)
        rf = RockFluid(pc_entry=0.07, sorw=0.30, krwe=0.25, nw=2.4, now=2.2)
        aq = Aquifer(20, 25)
        truth = dict(rf=dict(sorw=0.28, krwe=0.29, nw=2.25, now=2.3), aq=(14, 18), fault=(0.03, 0.35), kvkh=0.06)
    else:
        cs = CaseSpec(key, n_prod=13, n_inj=6, q_liq=210, q_inj=480, bhp_prod=130, bhp_inj=460, inj_start=22, seed=31)
        fl = Fluid(api=33, rsi=150, gas_sg=0.72, temp=fs.temp, pref=fs.pi, visc_mult=1.1, mmp=245, salinity=90)
        rf = RockFluid(pc_entry=0.15, sorw=0.25, krwe=0.35)
        aq = Aquifer(15, 40)
        truth = dict(rf=dict(sorw=0.23, krwe=0.40, nw=2.4, now=2.5), aq=(11, 28), fault=(0.02, 0.09), kvkh=0.05)
    return fs, cs, fl, rf, aq, truth


def column_cells(grid: Grid, i, j, kind, oil_margin=4.0):
    owc = grid.spec.owc
    out = []
    for k in range(grid.nz):
        if grid.idx[i, j, k] < 0 or grid.spec.layers[k].ntg < 0.4:
            continue
        d = grid.depth[i, j, k]
        if kind == P and (d > owc - oil_margin or (grid.spec.goc > 0 and d < grid.spec.goc + 6)):
            continue
        out.append((i, j, k))
    return out


def oil_column(grid: Grid):
    """Oil-bearing net pore thickness per column (geometry only)."""
    k = np.array([l.poro * l.ntg for l in grid.spec.layers])[None, None, :]
    m = grid.active & (grid.depth < grid.spec.owc - 3)
    if grid.spec.goc > 0:
        m &= grid.depth > grid.spec.goc + 3
    return (grid.dz * k * m).sum(2)


def place_history_wells(grid: Grid, cs: CaseSpec) -> List[WellDef]:
    """Producers by greedy spacing on the oil column, injectors around the contact."""
    rng = np.random.default_rng(cs.seed)
    h = oil_column(grid)
    x, y = grid.xc, grid.yc
    fdist = np.full(x.shape, 1e9)
    for f, nd in grid.fault_lines:
        if f.axis == "x":
            t = (np.arange(grid.ny) + .5) / grid.ny
            d = np.abs(np.arange(grid.nx)[:, None] + 0.5 - nd) + 0 * t[None]
        else:
            t = (np.arange(grid.nx) + .5) / grid.nx
            d = np.abs(np.arange(grid.ny)[None, :] + 0.5 - nd) + np.where((t < f.start) | (t > f.end), 99, 0)[:, None]
        fdist = np.minimum(fdist, d)
    ok = fdist > 1.0
    score = h * (1 + 0.10 * rng.standard_normal(h.shape)) * ok
    pts = []
    Rmin = 0.60 * np.sqrt((h > 0.35 * h.max()).sum() * grid.spec.dx * grid.spec.dy / cs.n_prod) * 1.5
    while len(pts) < cs.n_prod and Rmin > 150:
        s = np.where(h > 0.30 * h.max(), score, 0).copy()
        pts = []
        while len(pts) < cs.n_prod and s.max() > 0:
            i, j = np.unravel_index(np.argmax(s), s.shape)
            pts.append((int(i), int(j)))
            s[(x - x[i, j]) ** 2 + (y - y[i, j]) ** 2 < Rmin ** 2] = 0
        Rmin *= 0.96
    wells = [WellDef(f"P-{n+1}", column_cells(grid, i, j, P), P, skin=float(np.round(rng.uniform(1.0, 5.0), 1)))
             for n, (i, j) in enumerate(pts)]
    # injectors: just below the contact at the top reservoir level, evenly spread in azimuth
    owc = grid.spec.owc
    mid = grid.depth[:, :, 1]
    ring = (mid > owc - 26) & (mid < owc + 4) & grid.active[:, :, 0] & ok
    px, py = np.mean([x[p] for p in pts]), np.mean([y[p] for p in pts])
    az = np.arctan2((y - py) * 1.9, x - px)
    inj = []
    for n in range(cs.n_inj):
        a0 = -np.pi + (n + 0.35) * 2 * np.pi / cs.n_inj
        d = np.abs(np.angle(np.exp(1j * (az - a0))))
        c = np.where(ring, d + 0.02 * np.abs(mid - owc + 10), 1e9)
        for (i, j) in pts + inj:
            c = np.where((x - x[i, j]) ** 2 + (y - y[i, j]) ** 2 < 300 ** 2, 1e9, c)
        i, j = np.unravel_index(np.argmin(c), c.shape)
        inj.append((int(i), int(j)))
        wells.append(WellDef(f"I-{n+1}", column_cells(grid, i, j, I), I, skin=float(np.round(rng.uniform(0, 3), 1))))
    return wells


def operations(cs: CaseSpec, wells: List[WellDef]):
    """Field plan of the history period: per month and well (on, target)."""
    rng = np.random.default_rng(cs.seed + 5)
    n = cs.n_hist
    plan = {}
    npd = 0
    for w in wells:
        on = np.zeros(n, bool)
        q = np.zeros(n)
        if w.kind == P:
            s = npd * cs.drill_every
            npd += 1
            on[s:] = True
            lvl = cs.q_liq * rng.uniform(0.75, 1.25)
            t = np.arange(n) - s
            # choke changes every year or so, liquid rate raised as water cut develops
            steps = np.repeat(rng.normal(1.0, 0.09, n // 11 + 2), 11)[:n]
            q = lvl * steps * (1 + 0.45 * np.clip((t - 50) / 80, 0, 1))
            for m in rng.choice(np.arange(s + 8, n), size=max(1, (n - s) // 45), replace=False):
                on[m:m + int(rng.integers(1, 3))] = False
        else:
            k = int(w.name.split("-")[1]) - 1
            s = cs.inj_start + 4 * k
            on[s:] = True
            steps = np.repeat(rng.normal(1.0, 0.10, n // 9 + 2), 9)[:n]
            t = np.arange(n) - s
            q = cs.q_inj * rng.uniform(0.85, 1.15) * steps * (0.75 + 0.45 * np.clip(t / 60, 0, 1))
            for m in rng.choice(np.arange(s + 8, n), size=2, replace=False):
                on[m:m + 1] = False
        plan[w.name] = dict(on=on, q=np.where(on, q, 0))
    return plan


@dataclass
class Observations:
    """Synthetic measurements. Arrays are month x well; nan = no measurement."""
    t: np.ndarray
    wells: List[str]
    liq: np.ndarray          # allocated liquid rate (used as control)
    inj: np.ndarray
    qo: np.ndarray
    qw: np.ndarray
    wct: np.ndarray
    gor: np.ndarray
    bhp: np.ndarray
    sig: Dict[str, float]

    def save(self, fn):
        np.savez_compressed(fn, t=self.t, wells=np.array(self.wells), liq=self.liq, inj=self.inj, qo=self.qo, qw=self.qw,
                            wct=self.wct, gor=self.gor, bhp=self.bhp,
                            sig=np.array([self.sig["wct"], self.sig["gor"], self.sig["bhp"]]))

    @staticmethod
    def load(fn):
        with np.load(fn) as z:
            d = {k: z[k] for k in z.files}
        s = d.pop("sig")
        return Observations(sig=dict(wct=float(s[0]), gor=float(s[1]), bhp=float(s[2])),
                            wells=[str(x) for x in d.pop("wells")], **d)


class Case:
    """Everything needed to run the engineer's model of one synthetic field."""

    def __init__(self, key="anticline"):
        self.key = key
        self.fs, self.cs, self.fluid, self.rf, self.aq, self._truth = case_setup(key)
        self.grid = Grid(self.fs)
        self.wells = place_history_wells(self.grid, self.cs)
        self.times = np.arange(1, self.cs.n_hist + 1) * MONTH
        self.obs: Optional[Observations] = None
        self._logs = None

    # ---- hidden reference
    def truth_rock(self) -> Rock:
        r = make_rock(self.grid, 1000 + self.cs.seed, channels=True)
        r.kvkh = self._truth["kvkh"]
        return r

    def truth_model(self, wells=None, fluid=None) -> Model:
        T = self._truth
        return Model(self.grid, self.truth_rock(), fluid or self.fluid, replace(self.rf, **T["rf"]), wells or self.wells,
                     fault_mult=T["fault"], aquifer=Aquifer(*T["aq"]))

    def logs(self):
        """Well logs: the only direct rock information available to the engineer."""
        if self._logs is None:
            cols = [w.ij for w in self.wells]
            self._logs = well_logs(self.grid, self.truth_rock(), cols, noise=0.12, seed=self.cs.seed + 9)
        return self._logs

    def prior_rock(self, seed) -> Rock:
        """Geostatistical realisation without channels, conditioned to the logs."""
        return make_rock(self.grid, 5000 + seed, channels=False, logs=self.logs())

    def date(self, days):
        d0 = dt.datetime.fromisoformat(self.cs.start)
        return [d0 + dt.timedelta(days=float(x)) for x in np.atleast_1d(days)]

    # ---- history controls
    def history_control(self, liq, inj, on=None):
        cs = self.cs
        names = [w.name for w in self.wells]
        kinds = [w.kind for w in self.wells]

        def ctl(m, i, t, c):
            for q, (n, k) in enumerate(zip(names, kinds)):
                if k == P:
                    m.set(n, on=liq[i, q] > 0.1, target=liq[i, q], bhplim=cs.bhp_prod)
                else:
                    m.set(n, on=inj[i, q] > 0.1, qw=inj[i, q], bhplim=cs.bhp_inj, conc=dict(salt=INJ_SALT))
        return ctl

    def run_truth(self, **kw):
        plan = operations(self.cs, self.wells)
        liq = np.stack([plan[w.name]["q"] * (w.kind == P) for w in self.wells], 1)
        inj = np.stack([plan[w.name]["q"] * (w.kind == I) for w in self.wells], 1)
        m = self.truth_model()
        return m, m.run(self.times, self.history_control(liq, inj), name="reference", **kw)

    def make_observations(self, res) -> Observations:
        rng = np.random.default_rng(self.cs.seed + 77)
        nt, nw = res.bhp.shape
        kp = np.array([w.kind == P for w in self.wells])
        liq = res.rate["qo"] + res.rate["qw"]
        inj = res.rate["wi"].copy()
        wct = res.wwct(); gor = res.wgor()
        sig = dict(wct=0.025, gor=0.07, bhp=3.5)
        ar = np.zeros((nt, nw))          # weakly correlated errors look like real test data
        e = rng.standard_normal((nt, nw))
        for q in range(1, nt):
            ar[q] = 0.45 * ar[q - 1] + 0.89 * e[q]
        cm = np.zeros(nt)                # drift of the field separator and of the allocation, common to all wells
        rf = np.random.default_rng(self.cs.seed + 78)
        for q in range(1, nt):
            cm[q] = 0.90 * cm[q - 1] + 0.436 * rf.standard_normal()
        ar = ar + 0.55 * cm[:, None]
        w = np.clip(wct + sig["wct"] * ar * np.sqrt(np.clip(wct, 0.02, 1) * np.clip(1.15 - wct, 0.05, 1)) * 2.1, 0, 0.995)
        g = gor * np.exp(sig["gor"] * rng.standard_normal((nt, nw)))
        bias = rng.normal(0, 1.8, nw)
        b = res.bhp + bias + sig["bhp"] * rng.standard_normal((nt, nw)) * 0.8
        out = rng.random((nt, nw)) < 0.012
        b = np.where(out, b + rng.normal(0, 14, (nt, nw)), b)
        lq = liq * (1 + 0.02 * rng.standard_normal((nt, nw)))
        lq = np.where(kp[None] & (liq > 0.1), lq, 0)
        qo, qw = lq * (1 - w), lq * w
        miss = lambda f: rng.random((nt, nw)) < f
        w = np.where(miss(0.12) | ~kp[None] | (lq <= 0), np.nan, w)
        g = np.where(miss(0.35) | ~kp[None] | (lq <= 0), np.nan, g)
        b = np.where(miss(0.45) | ((lq <= 0) & kp[None]) | ((inj <= 0) & ~kp[None]), np.nan, b)
        inj = np.where(kp[None], 0, inj * (1 + 0.015 * rng.standard_normal((nt, nw))))
        return Observations(res.t, [x.name for x in self.wells], lq, np.maximum(inj, 0), np.where(lq > 0, qo, 0),
                            np.where(lq > 0, np.nan_to_num(qw), 0), w, g, b, sig)

    # ---- the engineer's model
    def model(self, params: "Params", wells=None, fluid: Optional[Fluid] = None, rf_over: Optional[dict] = None) -> Model:
        p = params
        rock = Rock(np.clip(p.poro, 0.04, 0.37), np.clip(np.exp(p.lnk), 0.05, 8000), self.ntg(), 10 ** p.s["kvkh"], self.fs.kykx)
        rf = replace(self.rf, sorw=p.s["sorw"], krwe=p.s["krwe"], nw=p.s["nw"], now=p.s["now"], sorg=p.s["sorg"])
        if rf_over:
            rf = replace(rf, **rf_over)
        return Model(self.grid, rock, fluid or self.fluid, rf, wells or self.wells,
                     fault_mult=[10 ** p.s[f"f{i}"] for i in range(len(self.fs.faults))],
                     aquifer=Aquifer(10 ** p.s["aqs"], 10 ** p.s["aqj"]))

    def ntg(self):
        if getattr(self, "_ntg", None) is None:
            self._ntg = np.mean([self.prior_rock(900 + q).ntg for q in range(4)], 0)
        return self._ntg

    def prior(self, seed) -> "Params":
        rng = np.random.default_rng(70000 + seed)
        r = self.prior_rock(seed)
        n = rng.standard_normal
        f = [np.log10(x.mult) for x in self.fs.faults]
        # order of faults follows the grid's fault list
        order = [self.fs.faults.index(ff) for ff, _ in self.grid.fault_lines]
        s = dict(kvkh=np.log10(self.fs.kvkh) + 0.22 * n(), sorw=self.rf.sorw + 0.03 * n(), krwe=self.rf.krwe + 0.05 * n(),
                 nw=self.rf.nw + 0.3 * n(), now=self.rf.now + 0.25 * n(), sorg=self.rf.sorg + 0.025 * n(),
                 aqs=np.log10(self.aq.size) + 0.18 * n(), aqj=np.log10(self.aq.pi) + 0.2 * n())
        for q, o in enumerate(order):
            s[f"f{q}"] = f[o] + 0.45 * n()
        lyr = 0.22 * n(self.grid.nz)
        return Params(np.log(r.kx) + lyr[self.grid.ijk[:, 2]], r.poro.copy(), clip_scalars(s))

    def run_history(self, params, **kw):
        m = self.model(params)
        r = m.run(self.times, self.history_control(self.obs.liq, self.obs.inj), name=kw.pop("name", "model"), **kw)
        return m, r


INJ_SALT = 13.0   # sea-water salinity of the Caspian, g/l
LIMITS = dict(kvkh=(-2.2, -0.3), sorw=(0.12, 0.42), krwe=(0.12, 0.7), nw=(1.5, 4.2), now=(1.4, 3.6), sorg=(0.06, 0.28),
              aqs=(0.0, 2.3), aqj=(0.0, 2.7))


def clip_scalars(s):
    return {k: float(np.clip(v, *LIMITS.get(k, (-4.0, 0.0)))) for k, v in s.items()}


@dataclass
class Params:
    """Uncertain parameters of one ensemble member."""
    lnk: np.ndarray
    poro: np.ndarray
    s: Dict[str, float]

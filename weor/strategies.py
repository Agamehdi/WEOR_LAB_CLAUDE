"""
strategies.py - forecast scenarios: well patterns, injection management and EOR fluid programmes.

A Strategy is a plain dataclass (JSON-serialisable). `run_strategy` drills / converts the wells of the
pattern, restarts from the end of history and operates the field month by month:

    voidage   : total injection follows the reservoir volume produced in the previous month (VRR target)
    fluids    : water chemistry, gas, solvent, WAG cycles, slugs and temperature follow the programme
    control   : cyclic injection, flow-direction change, zonal (smart) completions, economic limits
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from typing import Dict, List, Optional

import numpy as np

from .case import Case, INJ_SALT, MONTH, Params, column_cells
from .fluids import Fluid
from .model import I, Model, P, Result, WellDef

YEAR = 12


@dataclass
class Strategy:
    name: str = "Base case"
    name_en: str = "Base case"
    group: str = "wf"                    # wf | eor
    years: int = 20
    # ---- pattern
    pattern: str = "existing"            # existing none peripheral line fivespot inv9 sevenspot crestal
    spacing: float = 500.0               # distance between pattern rows, m
    infill: int = 0                      # infill producers at the largest remaining mobile oil
    infill_inj: int = 0
    horizontal: bool = False             # horizontal infill producers
    hlen: int = 5                        # horizontal length in cells
    # ---- rates
    vrr: float = 1.0
    liq_factor: float = 1.15             # producer liquid rate relative to the end of history
    q_new: float = 150.0                 # liquid rate of new producers, m3/d
    max_inj: float = 900.0               # m3/d per injector (reservoir volume)
    field_liq: float = 0.0               # 0 = no field limit
    bhp_prod: float = 0.0                # 0 = as in history
    bhp_inj: float = 0.0
    wct_limit: float = 0.98
    qo_min: float = 1.0
    gor_limit: float = 900.0             # sm3/sm3, gas + solvent: wells above it are choked
    # ---- injection management
    cyclic: int = 0                      # half-cycle in months (0 = continuous)
    flowdir: int = 0                     # half-cycle of alternating injector groups, months
    smart: bool = False                  # inflow control: shut watered-out zones, balance injection profile
    gel: bool = False                    # profile-control treatment of thief layers at the injectors
    gel_rrf: float = 8.0
    weights: Dict[str, float] = field(default_factory=dict)     # injector weights (optimisation)
    pweights: Dict[str, float] = field(default_factory=dict)    # producer multipliers (optimisation)
    # ---- fluid programme
    method: str = "water"                # water lowsal polymer surfactant sp asp hotwater gas solvent wag swag fawag
    solvent: str = "co2"
    delay: int = 0                       # months after the start of the forecast
    slug: int = 48                       # months of the main slug
    chase: int = 36                      # months of polymer drive behind chemical slugs
    c_poly: float = 1.2                  # kg/m3
    c_surf: float = 5.0
    c_alk: float = 10.0
    salt: float = 1.0                    # low-salinity water, g/l
    t_inj: float = 95.0                  # hot water, degC at the sand face
    wag_cycle: int = 6                   # months of a full water+gas cycle
    wag_ratio: float = 1.0               # water : gas, reservoir volumes
    taper: float = 0.0                   # growth of the WAG ratio per year
    wag_gas: str = "co2"                 # hc co2 n2 ch4
    wag_water: str = "water"             # water lowsal polymer
    gas_stop: int = 0                    # months of gas supply (0 = whole forecast)

    def to_json(self):
        return json.dumps(asdict(self), ensure_ascii=False, indent=1)

    @staticmethod
    def from_dict(d):
        f = Strategy.__dataclass_fields__
        return Strategy(**{k: v for k, v in d.items() if k in f})

    @property
    def is_solvent(self):
        return self.method == "solvent" or (self.method in ("wag", "swag", "fawag") and self.wag_gas != "hc")

    @property
    def thermal(self):
        return self.method == "hotwater"


# ------------------------------------------------------------------ well placement
def remaining_oil_map(m: Model, so, sorw=None):
    """Mobile oil thickness (m of oil at reservoir conditions) and an opportunity index per column."""
    g = m.grid
    sor = m.rf.sorw if sorw is None else sorw
    mob = np.maximum(so - sor, 0) * m.pvref / np.broadcast_to(g.area[:, :, None], g.active.shape)[g.active]
    kh = m.rock.kx * m.dz * m.rock.ntg
    M = np.nansum(g.full(mob, 0.0), 2)
    K = np.nansum(g.full(kh, 0.0), 2)
    return M, M * np.sqrt(np.maximum(K, 0) / max(np.median(K[K > 0]), 1e-9))


def _box(a, r=1):
    p = np.pad(a, r, mode="edge")
    return sum(p[r + i:p.shape[0] - r + i, r + j:p.shape[1] - r + j] for i in range(-r, r + 1) for j in range(-r, r + 1)) / (2 * r + 1) ** 2


def pattern_nodes(grid, kind, a):
    """Lattice of (x, y, role) covering the field."""
    s = grid.spec
    Lx, Ly = s.nx * s.dx, s.ny * s.dy
    cx, cy = Lx / 2, Ly / 2
    nx, ny = int(Lx / a) + 2, int(Ly / a) + 2
    out = []
    for i in range(-nx, nx + 1):
        for j in range(-ny, ny + 1):
            if kind == "fivespot":            # staggered lattice, producers and injectors alternate
                x, y, r = i * a, j * a, (I if (i + j) % 2 else P)
            elif kind == "inv9":              # one injector per eight producers of the 2a x 2a cell
                x, y, r = i * a, j * a, (I if i % 2 == 0 and j % 2 == 0 else P)
            elif kind == "line":              # alternate rows across the structure
                x, y, r = i * a, (j + 0.5 * (i % 2)) * a, (I if i % 2 else P)
            elif kind == "ninespot":          # three injectors per producer
                x, y, r = i * a, j * a, (P if i % 2 == 0 and j % 2 == 0 else I)
            elif kind == "dline":             # rows of injectors facing rows of producers
                x, y, r = i * a, j * a, (I if i % 2 else P)
            elif kind in ("sevenspot", "norm7"):         # hexagonal, injectors at the centres (4-spot inverted: ratio 1:2)
                x, y = (i + 0.5 * (j % 2)) * a, j * a * np.sqrt(3) / 2
                q = i - (j - (j % 2)) // 2
                r = I if (q - j) % 3 == 0 else P
                r = -r if kind == "norm7" else r
            else:
                raise KeyError(kind)
            if abs(x) < Lx / 2 and abs(y) < Ly / 2:
                out.append((cx + x, cy + y, r))
    return out


def nearest(grid, x, y):
    d = (grid.xc - x) ** 2 + (grid.yc - y) ** 2
    i, j = np.unravel_index(np.argmin(d), d.shape)
    return int(i), int(j)


def build_wells(case: Case, m0: Model, so, st: Strategy, watered=None):
    """Well list of the forecast and role of every well (P, I or 0 = shut)."""
    g = case.grid
    M, opp = remaining_oil_map(m0, so)
    wells = [replace(w) for w in getattr(case, "fwells", case.wells)]
    role = {w.name: w.kind for w in wells}
    np_, ni_ = [0], [0]

    def add(i, j, kind, cells=None, direction="z"):
        c = cells or column_cells(g, i, j, kind)
        if not c:
            return None
        cnt = np_ if kind == P else ni_
        cnt[0] += 1
        w = WellDef(("NP-" if kind == P else "NI-") + str(cnt[0]), c, kind, skin=0.0, direction=direction, new=True)
        wells.append(w)
        role[w.name] = kind
        return w

    if st.pattern == "none":
        for w in wells:
            if w.kind == I:
                role[w.name] = 0
    elif st.pattern in LATTICES:
        good = _box(M) > 0.22 * np.percentile(M[M > 0], 90)
        used = set()
        for w in wells:                      # edge injectors of the history stay in service only as aquifer support
            if w.kind == I:
                role[w.name] = 0
        for (x, y, r) in pattern_nodes(g, st.pattern, st.spacing):
            i, j = nearest(g, x, y)
            if not good[i, j] or not column_cells(g, i, j, P):
                continue
            best, bd = None, 0.48 * st.spacing
            for w in wells:
                if w.name in used or w.new or w.kind != P and r == P:
                    continue
                d = np.hypot(g.xc[w.ij] - g.xc[i, j], g.yc[w.ij] - g.yc[i, j])
                if d < bd:
                    best, bd = w, d
            if best is not None:
                used.add(best.name)
                role[best.name] = r
            else:
                w = add(i, j, r, column_cells(g, i, j, P) if r == I else None)
                if w:
                    used.add(w.name)
        for w in wells:                      # old producers next to a pattern injector are shut
            if not w.new and w.kind == P and w.name not in used:
                d = [np.hypot(g.xc[w.ij] - g.xc[v.ij], g.yc[w.ij] - g.yc[v.ij]) for v in wells if role[v.name] == I]
                if d and min(d) < 0.5 * st.spacing:
                    role[w.name] = 0
    elif st.pattern == "crestal":            # injection along the crest, production on the flanks
        zc = {w.name: g.depth[w.cells[0]] for w in wells if w.kind == P}
        top = sorted(zc, key=zc.get)[:max(3, len(zc) // 4)]
        for w in wells:
            if w.kind == I:
                role[w.name] = 0
            elif w.name in top:
                role[w.name] = I
    elif st.pattern == "peripheral":         # denser edge row
        inj = [w for w in wells if w.kind == I]
        az = lambda i, j: np.arctan2((g.yc[i, j] - g.yc[g.nx // 2, g.ny // 2]) * 1.9, g.xc[i, j] - g.xc[g.nx // 2, g.ny // 2])
        a = np.sort([az(*w.ij) for w in inj])
        mid = g.depth[:, :, 1]
        ring = (mid > g.spec.owc - 26) & (mid < g.spec.owc + 2) & g.active[:, :, 0]
        A = np.arctan2((g.yc - g.yc[g.nx // 2, g.ny // 2]) * 1.9, g.xc - g.xc[g.nx // 2, g.ny // 2])
        for q in range(len(a)):
            b = a[q] + 0.5 * ((a[(q + 1) % len(a)] - a[q]) % (2 * np.pi))
            c = np.where(ring, np.abs(np.angle(np.exp(1j * (A - b)))), 9)
            for w in wells:
                c = np.where(np.hypot(g.xc - g.xc[w.ij], g.yc - g.yc[w.ij]) < 280, 9, c)
            i, j = np.unravel_index(np.argmin(c), c.shape)
            if c[i, j] < 0.6:
                add(int(i), int(j), I)
    # infill wells at the best remaining-oil locations
    S = _box(opp)
    def block(r):
        for w in wells:
            if role[w.name] != 0 or w.kind == P:
                S[np.hypot(g.xc - g.xc[w.ij], g.yc - g.yc[w.ij]) < r] = 0
    for kind, n in ((P, st.infill), (I, st.infill_inj)):
        for _ in range(n):
            block(330 if kind == P else 300)
            if S.max() <= 0:
                break
            i, j = map(int, np.unravel_index(np.argmax(S), S.shape))
            cells, dr = None, "z"
            if st.horizontal and kind == P:
                # along the structure axis in the layer with the largest mobile oil and permeability
                mob = g.full(np.maximum(so - m0.rf.sorw, 0) * m0.pvref * np.sqrt(m0.rock.kx), 0.0)
                h = st.hlen // 2
                seg = [(q, j) for q in range(max(0, i - h), min(g.nx, i + h + 1))]
                sc = [sum(mob[q, r, k] for q, r in seg if g.idx[q, r, k] >= 0 and g.depth[q, r, k] < g.spec.owc - 8) for k in range(g.nz)]
                k = int(np.argmax(sc))
                cells = [(q, r, k) for q, r in seg if g.idx[q, r, k] >= 0 and g.depth[q, r, k] < g.spec.owc - 8]
                dr = "x"
            if add(i, j, kind, cells, dr) is None:
                S[i, j] = 0
    return wells, role


LATTICES = ("fivespot", "inv9", "ninespot", "line", "dline", "sevenspot", "norm7")


# ------------------------------------------------------------------ operation
def voidage(m: Model, ctx, prev):
    """Reservoir volume produced per day in the previous month; `prev` = cumulative well volumes at its start."""
    if prev is None:
        return None
    s, tab = ctx["st"], m.tab
    hw = m.pvref * s.so
    pav = float((hw * s.p).sum() / hw.sum())
    q = lambda c: np.interp(pav / 2.0, np.arange(len(tab)), tab[:, c])
    d = (ctx["wacc"] - prev) / MONTH
    on = m.w.kind > 0
    qw, qo, qg, qs = d[on, 0].sum(), d[on, 1].sum(), d[on, 2].sum(), d[on, 3].sum()
    # solution GOR of the produced oil is limited by the field average
    rs = min(float(s.N[:, 2].sum() / s.N[:, 1].sum()), q(0))
    pb = np.interp(rs, tab[:, 0], np.arange(len(tab)) * 2.0)
    bo = np.interp(min(pb, pav) / 2, np.arange(len(tab)), tab[:, 1])
    return qo * bo + qw * m.fp[2] + max(qg - rs * qo, 0) * q(3) + qs * q(5)


class Operator:
    """Monthly field control during the forecast."""

    def __init__(self, case: Case, m: Model, st: Strategy, role, last_liq: Dict[str, float], t0: float):
        self.c, self.st, self.role, self.t0, self.m = case, st, role, t0, m
        cs = case.cs
        self.bp = st.bhp_prod or cs.bhp_prod
        self.bi = st.bhp_inj or cs.bhp_inj
        self.prod = [w.name for w in m.wells if role.get(w.name) == P]
        self.inj = [w.name for w in m.wells if role.get(w.name) == I]
        self.tgt = {}
        for w in m.wells:
            if role.get(w.name) == P:
                q = (last_liq.get(w.name, 0) or getattr(case, "rates", {}).get(w.name, 0)) * st.liq_factor if not w.new else st.q_new * (1.6 if w.direction != "z" else 1.0)
                self.tgt[w.name] = max(q, 5.0) * st.pweights.get(w.name, 1.0)
        # injector groups for alternating schemes: split by position along the structure
        xs = {w.name: case.grid.xc[w.ij] for w in m.wells if w.name in self.inj}
        order = sorted(xs, key=xs.get)
        self.phase = {n: q % 2 for q, n in enumerate(order)}
        self.shut = set()
        self.choke = {n: 1.0 for n in self.prod}
        self.bad = {n: 0 for n in self.prod}
        self.sched = {n: v for n, v in getattr(case, "sched", {}).items() if v[0] > t0 or np.isfinite(v[1]) or v[2] > t0 and np.isfinite(v[2])}
        self.phase = {**{w.name: q % 2 for q, w in enumerate(m.wells)}, **self.phase}
        self.log = []
        self.prev = None
        self.void = None

    def roles(self, m, t):
        """Producers and injectors in service at time t: planned drilling, shut-in and conversion dates of a project."""
        self.prod, self.inj = [], []
        for w in m.wells:
            r = self.role.get(w.name, 0)
            a, b, c = self.sched.get(w.name, (0.0, np.inf, np.inf))
            if r == P and c <= t + 1 and self.st.pattern != "none":
                r = I
            if a > t + 1 or b <= t + 1 or (r == P and c <= t + 1):
                m.set(w.name, on=0)
                continue
            (self.prod if r == P else self.inj if r == I else []).append(w.name)

    # ---- fluid programme: list of (weight, controls) streams for the month
    def stream(self, name, month):
        """(water fraction of the reservoir volume, gas kind or None, concentrations, temperature)."""
        st, k = self.st, month - self.st.delay
        base = dict(salt=INJ_SALT)
        T = self.c.fluid.temp - 12.0 if st.thermal else self.c.fluid.temp
        if k < 0 or st.method == "water":
            return 1.0, base, T
        ls = dict(salt=st.salt)
        me = st.method
        if me == "lowsal":
            return 1.0, ls, T
        if me == "hotwater":
            return 1.0, base, (st.t_inj if k < st.slug else T)
        if me == "polymer":
            return 1.0, dict(base, poly=st.c_poly) if k < st.slug else base, T
        if me in ("surfactant", "sp", "asp"):
            if k < st.slug:
                d = dict(base, surf=st.c_surf)
                if me != "surfactant":
                    d["poly"] = st.c_poly
                if me == "asp":
                    d["alk"] = st.c_alk
                return 1.0, d, T
            if me != "surfactant" and k < st.slug + st.chase:
                return 1.0, dict(base, poly=st.c_poly * (1 - 0.6 * (k - st.slug) / max(st.chase, 1))), T
            return 1.0, base, T
        if st.gas_stop and k >= st.gas_stop:
            return 1.0, base, T
        if me in ("gas", "solvent"):
            return 0.0, base, T
        wat = {"water": base, "lowsal": ls, "polymer": dict(base, poly=st.c_poly * 0.6)}[st.wag_water]
        if me == "fawag":
            wat = dict(wat, surf=0.5 * min(st.c_surf, 4.0))
        r = st.wag_ratio * (1 + st.taper * (k // 12))
        fw = r / (1 + r)
        if me == "swag":
            return fw, wat, T
        n = max(st.wag_cycle, 2)
        q = (k + self.phase[name] * (n // 2)) % n
        nw = min(max(int(round(fw * n)), 1), n - 1)
        return (1.0 if q < nw else 0.0), wat, T

    def __call__(self, m: Model, i, t, ctx):
        st = self.st
        mon = int(round((t - self.t0) / MONTH))
        w = ctx["wacc"]
        # reservoir voidage of the previous month
        s = ctx["st"]
        hw = m.pvref * s.so
        pav = float((hw * s.p).sum() / hw.sum())
        ax = pav / 2.0
        tab = m.tab
        q = lambda c: np.interp(ax, np.arange(len(tab)), tab[:, c])
        if self.sched:
            self.roles(m, t)
        void = voidage(m, ctx, self.prev)
        if void is None:
            void = sum(self.tgt[n] for n in self.prod) * 1.12
        self.prev = w.copy()
        self.void = void if self.void is None else 0.5 * self.void + 0.5 * void
        # ---- producers
        for n in self.prod:
            j = m.names.index(n)
            if n in self.shut:
                m.set(n, on=0)
                continue
            r = ctx["wrate"][j]
            liq = r[0] + r[1]
            if mon > 6 and liq > 1e-3 and (r[0] / liq > st.wct_limit or r[1] < st.qo_min):
                self.bad[n] += 1
                if self.bad[n] >= 3:
                    self.shut.add(n)
                    self.log.append((mon, n, "limit"))
                    m.set(n, on=0)
                    continue
            else:
                self.bad[n] = 0
            if st.gor_limit > 0 and mon > 0 and r[1] > 1e-3:
                g = (r[2] + r[3]) / r[1]
                self.choke[n] = float(np.clip(self.choke[n] * np.clip(st.gor_limit / g, 0.7, 1.15), 0.10, 1.0))
            m.set(n, kind=P, on=1, target=self.tgt[n] * self.choke[n], bhplim=self.bp, orat=0)
        tot = sum(self.tgt[n] for n in self.prod if n not in self.shut)
        if st.field_liq > 0 and tot > st.field_liq:
            for n in self.prod:
                if n not in self.shut:
                    m.set(n, target=self.tgt[n] * st.field_liq / tot)
        # ---- injectors
        on = {n: 1.0 for n in self.inj}
        if st.cyclic:
            on = {n: 2.0 if (mon // st.cyclic) % 2 == 0 else 0.0 for n in on}
        if st.flowdir:
            on = {n: 2.0 if (mon // st.flowdir) % 2 == self.phase[n] else 0.0 for n in on}
        wt = {n: st.weights.get(n, 1.0) * on[n] for n in self.inj}
        sw = sum(st.weights.get(n, 1.0) for n in self.inj)
        Q = st.vrr * self.void
        bw, bg, bs = m.fp[2], q(3), q(5)
        for n in self.inj:
            v = min(Q * wt[n] / sw if sw > 0 else 0.0, st.max_inj * (2.0 if (st.cyclic or st.flowdir) else 1.0))
            if v <= 1:
                m.set(n, kind=I, on=0)
                continue
            fw, conc, T = self.stream(n, mon)
            gas = v * (1 - fw)
            hc = st.method == "gas" or (st.method in ("wag", "swag", "fawag") and st.wag_gas == "hc")
            m.set(n, kind=I, on=1, qw=v * fw / bw, qg=gas / bg if hc else 0.0, qs=0.0 if hc else gas / bs, bhplim=self.bi,
                  conc=conc, Tinj=T)
        for wd in m.wells:
            if self.role.get(wd.name) == 0:
                m.set(wd.name, on=0)
        if st.gel and mon == 0:
            self.apply_gel(m, ctx)
        if st.smart and mon % 6 == 0:
            self.zonal(m, ctx)

    def apply_gel(self, m: Model, ctx):
        """Residual resistance to water in the thief layers around each injector (r < 150 m)."""
        g = m.grid
        for n in self.inj:
            i = m.names.index(n)
            sl = slice(m.w.ptr[i], m.w.ptr[i + 1])
            cells = m.w.cell[sl]
            k = m.rock.kx[cells]
            thief = cells[k > 1.35 * np.exp(np.mean(np.log(k)))]
            for c in thief:
                a, b, kk = g.ijk[c]
                for da in (-1, 0, 1):
                    for db in (-1, 0, 1):
                        if 0 <= a + da < g.nx and 0 <= b + db < g.ny:
                            q = g.idx[a + da, b + db, kk]
                            if q >= 0:
                                ctx["st"].Rk[q] = st_max(ctx["st"].Rk[q], self.st.gel_rrf if (da == 0 and db == 0) else 1 + (self.st.gel_rrf - 1) * 0.5)
            m.w.WI[sl] = np.where(np.isin(cells, thief), m.WI0[sl] / self.st.gel_rrf, m.WI0[sl])

    def zonal(self, m: Model, ctx):
        """Interval control: watered-out producer zones are closed, injection is steered to remaining oil."""
        s = ctx["st"]
        for n in self.prod:
            i = m.names.index(n)
            sl = np.arange(m.w.ptr[i], m.w.ptr[i + 1])
            c = m.w.cell[sl]
            lw = m.w.WI[sl] * 0
            # local fractional flow from the saturations around the completion
            x = np.clip((s.sw[c] - m.swc[c]) / (1 - m.swc[c] - m.rf.sorw), 0, 1)
            kw = m.rf.krwe * x ** m.rf.nw / m.fp[4]
            ko = m.rf.kroe * (1 - x) ** m.rf.now / np.interp(np.mean(s.p[c]), np.arange(len(m.tab)) * 2.0, m.tab[:, 2])
            f = kw / np.maximum(kw + ko, 1e-9)
            order = np.argsort(f)
            opn = np.ones(len(sl), dtype=np.int64)
            for q in order[max(2, len(sl) // 3):]:
                if f[q] > 0.90:
                    opn[q] = 0
            m.w.open_[sl] = opn
        for n in self.inj:
            i = m.names.index(n)
            sl = np.arange(m.w.ptr[i], m.w.ptr[i + 1])
            c = m.w.cell[sl]
            ijk = m.grid.ijk[c]
            # remaining mobile oil within 5 cells in the same layer
            rem = []
            so = np.maximum(s.so - m.rf.sorw, 0) * m.pvref
            F = m.grid.full(so, 0.0)
            for a, b, k in ijk:
                rem.append(F[max(0, a - 5):a + 6, max(0, b - 5):b + 6, k].sum())
            rem = np.array(rem) + 1e-6
            kh = m.WI0[sl]
            want, have = rem / rem.sum(), kh / kh.sum()
            m.w.WI[sl] = m.WI0[sl] * np.clip(want / have, 0.05, 1.0)


def st_max(a, b):
    return a if a > b else b


def end_of_history(case: Case, prm: Params, fluid=None):
    """Restart image at the end of history and the model that produced it."""
    m, r = case.run_history(prm)
    return m.save(m.last), m, r


def run_strategy(case: Case, prm: Params, st: Strategy, restart=None, hist=None, progress=None, snaps=True, truth=False,
                 so_plan=None) -> Result:
    """Simulate history (if no restart image is given) and the forecast of a strategy."""
    fl = replace(case.fluid, solvent=st.solvent if st.method == "solvent" else (st.wag_gas if st.is_solvent else case.fluid.solvent))
    if fl.solvent != case.fluid.solvent and st.is_solvent:
        fl = replace(fl, mmp=case.fluid.mmp + {"co2": 0, "ch4": 110, "n2": 190}[fl.solvent])
    if restart is None:
        restart, m0, hist = end_of_history(case, prm) if not truth else end_of_truth(case)
    else:
        m0 = case.truth_model() if truth else case.model(prm)
    import pickle
    ctx = pickle.loads(restart)[0]
    so = ctx["st"].so if so_plan is None else so_plan
    t0 = ctx["t"]
    wells, role = build_wells(case, m0, so, st)
    m = case.truth_model(wells, fl) if truth else case.model(prm, wells, fl)
    n6 = 6
    liq = np.where(case.obs.liq[-n6 * 2:] > 1, case.obs.liq[-n6 * 2:], np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            last = np.nan_to_num(np.nanmean(liq, 0), nan=60.0)
    last = {w: float(last[q]) for q, w in enumerate(case.obs.wells)}
    op = Operator(case, m, st, role, last, t0)
    nt = st.years * 12
    times = t0 + np.arange(1, nt + 1) * MONTH
    kw = dict(snap_times=[t0 + 12 * MONTH * y for y in range(1, st.years + 1)], keep=["p", "sw", "so", "sg", "ss", "cp", "cs", "sal", "T", "trac"]) if snaps else {}
    r = m.run(times, op, name=st.name, restart=restart, thermal=st.thermal, progress=progress, **kw)
    r.meta = dict(strategy=asdict(st), log=op.log, t0=t0, cum0=dict(qo=float(ctx["acc"][1]), qw=float(ctx["acc"][0]), wi=float(ctx["acc"][4])),
                  wells=[dict(name=w.name, i=int(w.ij[0]), j=int(w.ij[1]), kind=int(role.get(w.name, 0)), new=w.new, dir=w.direction,
                              cells=[tuple(map(int, c)) for c in w.cells]) for w in m.wells],
                  n_new=sum(w.new for w in m.wells), n_newp=sum(w.new and role[w.name] == P for w in m.wells),
                  n_newi=sum(w.new and role[w.name] == I for w in m.wells),
                  n_conv=sum((not w.new) and w.kind == P and role[w.name] == I for w in m.wells),
                  n_prod=len(op.prod), n_inj=len(op.inj), rock=float(m.vb.sum()))
    return r


def end_of_truth(case: Case):
    m = case.truth_model()
    plan_liq, plan_inj = case.obs.liq, case.obs.inj
    r = m.run(case.times, case.history_control(plan_liq, plan_inj), name="reference")
    return m.save(m.last), m, r


# ------------------------------------------------------------------ library
def library(key="anticline") -> List[Strategy]:
    S = Strategy
    big = key == "heavy"
    a = 320.0 if big else 400.0
    q = 60.0 if big else 150.0
    qi = 350.0 if big else 900.0
    k = dict(spacing=a, q_new=q, max_inj=qi)
    L = [
        S("Base: current waterflood", "Base: current waterflood", **k),
        S("No injection (depletion)", "No injection (depletion)", pattern="none", **k),
        S("Dense peripheral flood", "Dense peripheral flood", pattern="peripheral", **k),
        S("Crestal injection", "Crestal injection", pattern="crestal", **k),
        S("Line drive", "Line drive", pattern="line", **k),
        S("Five-spot", "Five-spot", pattern="fivespot", **k),
        S("Seven-spot", "Seven-spot", pattern="sevenspot", **k),
        S("Inverted nine-spot", "Inverted nine-spot", pattern="inv9", **k),
        S("Tsiklik suvurma", "Cyclic injection", cyclic=3, **k),
        S("Flow-direction change", "Flow-direction change", flowdir=6, **k),
        S("Zonal smart injection", "Zonal smart injection", smart=True, **k),
        S("Gel profile control", "Gel profile control", gel=True, **k),
        S("Infill (6 vertical)", "Infill (6 vertical)", infill=6, infill_inj=2, **k),
        S("Horizontal infill (4)", "Horizontal infill (4)", infill=4, horizontal=True, **k),
        S("Az duzlu su", "Low-salinity water", "eor", method="lowsal", **k),
        S("Polymer flood", "Polymer flood", "eor", method="polymer", slug=72, **k),
        S("Surfactant flood", "Surfactant flood", "eor", method="surfactant", **k),
        S("Surfactant-polymer", "Surfactant-polymer", "eor", method="sp", **k),
        S("Alkaline-surfactant-polymer", "Alkaline-surfactant-polymer", "eor", method="asp", c_surf=3.0, **k),
        S("Hot-water flood", "Hot-water flood", "eor", method="hotwater", slug=240, t_inj=95 if big else 130, **k),
        S("Hydrocarbon gas injection", "Hydrocarbon gas injection", "eor", method="gas", **k),
        S("Continuous CO₂", "Continuous CO₂", "eor", method="solvent", solvent="co2", **k),
        S("Nitrogen injection", "Nitrogen injection", "eor", method="solvent", solvent="n2", **k),
        S("Hydrocarbon WAG", "Hydrocarbon WAG", "eor", method="wag", wag_gas="hc", **k),
        S("WAG: CO₂", "CO₂ WAG", "eor", method="wag", wag_gas="co2", **k),
        S("WAG: CO₂, daralan (tapered)", "Tapered CO₂ WAG", "eor", method="wag", wag_gas="co2", taper=0.25, **k),
        S("Simultaneous water and gas", "Simultaneous water and gas", "eor", method="swag", wag_gas="co2", **k),
        S("Foam-assisted WAG", "Foam-assisted WAG", "eor", method="fawag", wag_gas="co2", c_surf=3.0, **k),
        S("Az duzlu su + CO₂ WAG", "Low-salinity CO₂ WAG", "eor", method="wag", wag_gas="co2", wag_water="lowsal", **k),
        S("Five-spot + polymer", "Five-spot + polymer", "eor", pattern="fivespot", method="polymer", slug=72, **k),
    ]
    return L

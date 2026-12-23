"""
model.py - ties geology, fluids and wells to the compiled simulator and stores results.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import engine as E
from .fluids import Fluid, RockFluid, build_pvt, rp_array, oil_props, DP_TAB, NP_TAB
from .geology import CDARCY, Grid, Rock

P, I = 1, -1


@dataclass
class WellDef:
    name: str
    cells: List[tuple]              # (i, j, k) from the reference completion downwards
    kind: int = P
    rw: float = 0.108
    skin: float = 0.0
    direction: str = "z"            # z vertical, x / y horizontal
    new: bool = False               # drilled in the forecast

    @property
    def ij(self):
        return self.cells[0][0], self.cells[0][1]


@dataclass
class Aquifer:
    size: float = 60.0              # aquifer water volume / hydrocarbon pore volume
    pi: float = 90.0                # productivity index, m3/day/bar (total)


FIELD_COLS = ["qw", "qo", "qg", "qs", "wi", "gi", "si"]
SNAP = ["p", "sw", "so", "sg", "ss", "cp", "cs", "sal", "T", "trac"]


@dataclass
class Result:
    name: str
    t: np.ndarray                    # report times, days (nt)
    wells: List[str]
    kind: np.ndarray                 # nt x nw
    rate: Dict[str, np.ndarray]      # period-average well rates, nt x nw
    bhp: np.ndarray                  # nt x nw (nan when shut)
    cum: Dict[str, np.ndarray]       # field cumulatives, nt
    pavg: np.ndarray
    chem: np.ndarray                 # cumulative injected poly, surf, alkali (kg), nt x 3
    wchem: np.ndarray                # produced concentrations nt x nw x 5
    stoiip: float
    snaps: Dict[str, np.ndarray] = field(default_factory=dict)
    snap_t: List[float] = field(default_factory=list)
    layer: Optional[np.ndarray] = None   # cumulative connection volumes nt x ncomp x 4
    flux: Optional[np.ndarray] = None
    stats: Dict = field(default_factory=dict)
    meta: Dict = field(default_factory=dict)

    def f(self, k):
        return self.rate[k].sum(1)

    @property
    def wct(self):
        o, w = self.f("qo"), self.f("qw")
        return w / np.maximum(o + w, 1e-9)

    @property
    def gor(self):
        return self.f("qg") / np.maximum(self.f("qo"), 1e-9)

    @property
    def rf(self):
        return self.cum["qo"] / self.stoiip

    def well(self, k, name):
        return self.rate[k][:, self.wells.index(name)]

    def wwct(self):
        o, w = self.rate["qo"], self.rate["qw"]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(o + w > 0.05, w / (o + w), np.nan)

    def wgor(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.rate["qo"] > 0.05, self.rate["qg"] / self.rate["qo"], np.nan)


class Model:
    def __init__(self, grid: Grid, rock: Rock, fluid: Fluid, rf: RockFluid, wells: Sequence[WellDef],
                 fault_mult=None, aquifer: Aquifer = Aquifer(), pv_mult: float = 1.0, tmult=None):
        self.grid, self.rock, self.fluid, self.rf, self.aquifer = grid, rock, fluid, rf, aquifer
        self.wells = list(wells)
        self.fault_mult = [f.mult for f, _ in grid.fault_lines] if fault_mult is None else list(fault_mult)
        self.pv_mult = pv_mult
        g = grid
        a = g.active
        self.n = n = g.n
        self.depth = g.depth[a]
        self.dz = g.dz[a]
        self.tab, self.fp, self.pvtinfo = build_pvt(fluid)
        self.rp = rp_array(rf)
        self.T = g.trans(rock.kx, rock.ky, rock.kz, rock.ntg, self.fault_mult)
        if tmult is not None:
            self.T = self.T * tmult
        self.vb = g.vol[a]
        self.pvref = self.vb * rock.ntg * rock.poro * pv_mult
        lk = np.log(np.maximum(rock.kx, 0.5) / rf.kref)
        self.swc = np.clip(rf.swc - rf.swc_slope * lk, 0.10, 0.45)
        self._init_state()
        self._init_aquifer()
        self._init_wells()

    # ---- equilibrium
    def _init_state(self):
        s, fl, rf = self.grid.spec, self.fluid, self.rf
        fp, tab = self.fp, self.tab
        n = self.n
        ax = np.arange(NP_TAB) * DP_TAB
        rs0 = fl.rsi
        # hydrostatic column on a fine depth axis
        zmin, zmax = self.depth.min() - 5, max(self.depth.max(), s.owc) + 5
        z = np.linspace(zmin, zmax, 800)
        dzz = z[1] - z[0]
        def column(rsi):
            p = np.zeros_like(z)
            i0 = int(np.argmin(abs(z - s.owc)))
            p[i0] = s.pi
            def rho(zz, pp):
                if zz > s.owc:
                    return fp[9] / (fp[2] * np.exp(-fp[3] * (pp - fp[5])))
                if s.goc > 0 and zz < s.goc:
                    return fp[10] / np.interp(pp, ax, tab[:, 3])
                bo, _ = oil_props(tab, fp, rsi, pp)
                return (fp[8] + rsi * fp[10]) / bo
            for i in range(i0 + 1, len(z)):
                p[i] = p[i - 1] + rho(z[i], p[i - 1]) * E.GRAV * dzz
            for i in range(i0 - 1, -1, -1):
                p[i] = p[i + 1] - rho(z[i], p[i + 1]) * E.GRAV * dzz
            return p
        pcol = column(rs0)
        if s.goc > 0:
            for _ in range(4):
                rs0 = float(np.interp(np.interp(s.goc, z, pcol), ax, tab[:, 0]))
                pcol = column(rs0)
        self.rsi = rs0
        p = np.interp(self.depth, z, pcol)
        bo, _ = oil_props(tab, fp, rs0, p)
        rho_o = (fp[8] + rs0 * fp[10]) / bo
        rho_w = fp[9] / fp[2]
        h = s.owc - self.depth
        if rf.pc_entry > 0:
            pc = np.maximum(h, 0) * (rho_w - rho_o) * E.GRAV
            se = (1 + pc / rf.pc_entry) ** -2.0
        else:
            se = np.zeros(n)
        se = np.maximum(se, 0.02) if rf.pc_entry > 0 else se
        # smooth partially flooded cells that straddle the contact
        frac = np.clip(0.5 + h / np.maximum(self.dz, 0.5), 0, 1)
        sw = self.swc + (1 - self.swc) * se
        sw = np.where(h > 0, sw, 1.0)
        sw = np.where((frac > 0) & (frac < 1), frac * np.where(h > 0, sw, self.swc + (1 - self.swc) * 0.8) + (1 - frac), sw)
        sg = np.zeros(n)
        if s.goc > 0:
            gf = np.clip(0.5 + (s.goc - self.depth) / np.maximum(self.dz, 0.5), 0, 1)
            sw = np.where(gf > 0, self.swc * gf + sw * (1 - gf), sw)
            sg = gf * (1 - sw)
        so = np.maximum(1 - sw - sg, 0)
        so[so < 1e-6] = 0
        sw = 1 - so - sg
        vp = self.pvref * np.exp(fp[6] * (p - fp[5]))
        rsv = np.full(n, rs0)
        rss = np.interp(p, ax, tab[:, 0])
        rsv = np.minimum(rsv, rss)
        bo, _ = oil_props(tab, fp, rsv, p)
        N = np.zeros((n, 4))
        N[:, 0] = vp * sw / (fp[2] * np.exp(-fp[3] * (p - fp[5])))
        N[:, 1] = vp * so / bo
        N[:, 2] = N[:, 1] * rsv + vp * sg / np.interp(p, ax, tab[:, 3])
        M = np.zeros((n, E.NT))
        M[:, E.SALT] = N[:, 0] * self.fluid.salinity
        self.p0, self.N0, self.M0 = p, N, M
        self.sw0, self.so0, self.sg0 = sw, so, sg
        self.stoiip = float(N[:, 1].sum())
        self.giip = float(N[:, 2].sum())
        self.hcpv = float((vp * (1 - sw)).sum())

    def _init_aquifer(self):
        g = self.grid
        # edge: water-filled cells on the outer rim of the active model (lateral side open)
        act = g.active
        pad = np.pad(act, ((1, 1), (1, 1), (0, 0)))
        nb = pad[2:, 1:-1].astype(int) + pad[:-2, 1:-1] + pad[1:-1, 2:] + pad[1:-1, :-2]
        rim = (nb < 4)[act] & (self.sw0 > 0.98)
        cells = np.nonzero(rim)[0]
        kh = self.rock.kx[cells] * self.dz[cells] * self.rock.ntg[cells]
        al = kh / max(kh.sum(), 1e-12)
        fp = self.fp
        datum = self.grid.spec.owc
        ct = fp[3] + fp[6]
        Wei = ct * self.aquifer.size * self.hcpv * self.grid.spec.pi / fp[2]
        J = self.aquifer.pi if self.aquifer.size > 0 else 0.0
        self.aq = E.AqT(cells.astype(np.int64), al, float(J), float(Wei), float(self.grid.spec.pi), float(datum), float(ct))

    def well_index(self, w: WellDef):
        g, r = self.grid, self.rock
        cc, wi = [], []
        for (i, j, k) in w.cells:
            c = g.idx[i, j, k]
            if c < 0:
                continue
            dx, dy, dz = np.sqrt(g.area[i, j] * g.spec.dx / g.spec.dy), np.sqrt(g.area[i, j] * g.spec.dy / g.spec.dx), g.dz[i, j, k]
            if w.direction == "z":
                k1, k2, d1, d2, L = r.kx[c], r.ky[c], dx, dy, dz * r.ntg[c]
            elif w.direction == "x":
                k1, k2, d1, d2, L = r.ky[c], r.kz[c], dy, dz, dx * r.ntg[c]
            else:
                k1, k2, d1, d2, L = r.kx[c], r.kz[c], dx, dz, dy * r.ntg[c]
            a, b = np.sqrt(k2 / k1), np.sqrt(k1 / k2)
            r0 = 0.28 * np.sqrt(a * d1 ** 2 + b * d2 ** 2) / (np.sqrt(a) + np.sqrt(b))
            cc.append(c)
            wi.append(CDARCY * 2 * np.pi * np.sqrt(k1 * k2) * L / (np.log(r0 / w.rw) + w.skin))
        return cc, wi

    def _init_wells(self):
        ptr, cell, WI, own = [0], [], [], []
        keep = []
        for w in self.wells:
            c, wi = self.well_index(w)
            if not c:
                continue
            keep.append(w)
            cell += c; WI += wi; own += [len(keep) - 1] * len(c)
            ptr.append(len(cell))
        self.wells = keep
        self.names = [w.name for w in keep]
        nw, n, g = len(keep), self.n, self.grid
        cell = np.array(cell, dtype=np.int64); own = np.array(own, dtype=np.int64)
        nd = n + nw
        ii = np.concatenate([np.arange(nd), g.c1, g.c2, n + own, cell])
        jj = np.concatenate([np.arange(nd), g.c2, g.c1, cell, n + own])
        key = ii * nd + jj
        uk = np.unique(key)
        pos = np.searchsorted(uk, key)
        nc = len(g.c1)
        rowptr = np.searchsorted(uk // nd, np.arange(nd + 1)).astype(np.int64)
        col = (uk % nd).astype(np.int64)
        sp = np.split(pos, np.cumsum([nd, nc, nc, len(cell)]))
        top = np.zeros(n); bot = np.zeros(n)
        a = g.active
        ar = np.broadcast_to(g.area[:, :, None], a.shape)
        first = a & (np.cumsum(a, 2) == 1)
        last = a & (np.cumsum(a[:, :, ::-1], 2)[:, :, ::-1] == 1)
        top[first[a]] = ar[first]; bot[last[a]] = ar[last]
        af = np.sqrt(ar[a]) * self.dz * self.rock.ntg
        self.g = E.GridT(g.c1, g.c2, self.T.copy(), self.depth, self.pvref, self.vb, self.dz, af, self.swc, top, bot,
                         rowptr, col, sp[0].astype(np.int64), sp[1].astype(np.int64), sp[2].astype(np.int64), cell)
        self.w = E.WellT(np.array(ptr, dtype=np.int64), cell, np.array(WI), np.zeros(len(cell)),
                         np.array([w.kind for w in keep], dtype=np.int64), np.zeros(nw, dtype=np.int64), np.zeros(nw),
                         np.zeros(nw), np.zeros(nw), np.zeros(nw), np.zeros(nw), np.zeros((nw, E.NT)),
                         np.full(nw, self.fluid.temp), np.zeros(nw), np.zeros(nw, dtype=np.int64),
                         np.ones(len(cell), dtype=np.int64), sp[3].astype(np.int64), sp[4].astype(np.int64),
                         np.zeros(nw, dtype=np.int64))
        self.WI0 = np.array(WI)
        self.own = own

    # ---- simulation state
    def initial_state(self):
        n = self.n
        T = np.full(n, float(self.fluid.temp))
        fp = self.fp
        ce = 2100.0 * (self.vb - self.pvref) + self.N0[:, 0] * fp[9] * 4.1 + self.N0[:, 1] * fp[8] * 2.1
        z = lambda *s: np.zeros(s)
        return E.StateT(self.p0.copy(), self.N0.copy(), self.M0.copy(), T, self.sg0.copy(), z(n, 3), self.sw0.copy(),
                        self.so0.copy(), self.sg0.copy(), z(n), z(n), z(n, 4), z(n, 2), ce, np.ones(n))

    def start(self):
        """Simulation context at time zero."""
        nd = self.n + len(self.wells)
        c = dict(t=0.0, dt=1.0, st=self.initial_state(), aqwe=np.array([0.0, self.aq.pa0]), acc=np.zeros(8),
                 wacc=np.zeros((len(self.wells), 15)), wrate=np.zeros((len(self.wells), 4)), stats=np.zeros(6),
                 flux=np.zeros((len(self.g.c1), 2)), conn=np.zeros(max(nd, 4 * len(self.own))))
        for i, w in enumerate(self.wells):
            self.w.kind[i] = w.kind
            self.w.on[i] = 0
            self.w.mode[i] = 0
            self.w.bhp[i] = self.p0[self.w.cell[self.w.ptr[i]]]
        self.w.open_[:] = 1
        self.w.head[:] = 0
        self.w.WI[:] = self.WI0
        for c0, k in zip(range(len(self.own)), self.own):
            self.w.head[c0] = 850 * E.GRAV * (self.depth[self.w.cell[c0]] - self.depth[self.w.cell[self.w.ptr[k]]])
        return c

    def save(self, c):
        """Restart image of a context (including well state)."""
        return pickle.dumps((c, {f: getattr(self.w, f).copy() for f in
                                 ("kind", "mode", "target", "bhplim", "qw", "qg", "qs", "conc", "Tinj", "bhp", "on",
                                  "open_", "head", "WI", "liqlim")}, self.names))

    def load(self, blob):
        """Restore a restart image. Wells unknown to the image (new wells) keep their defaults."""
        c, wd, names = pickle.loads(blob)
        self.start()
        pos = [self.names.index(n) for n in names]
        for f, v in wd.items():
            tgt = getattr(self.w, f)
            if f in ("open_", "head", "WI"):
                k = 0
                for n, q in zip(names, pos):
                    m = self.w.ptr[q + 1] - self.w.ptr[q]
                    tgt[self.w.ptr[q]:self.w.ptr[q + 1]] = v[k:k + m]
                    k += m
            else:
                tgt[pos] = v
        wa = np.zeros((len(self.names), c["wacc"].shape[1])); wa[pos] = c["wacc"]
        c["wacc"] = wa
        c["wrate"] = np.zeros((len(self.names), 4))
        cn = np.zeros(max(self.n + len(self.wells), 4 * len(self.own)))
        k = 0
        for q in pos:
            m = 4 * (self.w.ptr[q + 1] - self.w.ptr[q])
            cn[4 * self.w.ptr[q]:4 * self.w.ptr[q] + m] = c["conn"][k:k + m]
            k += m
        c["conn"] = cn
        return c

    def set(self, name, **kw):
        """Set a well control. Producers: target (m3/d liquid, or oil with orat=True), bhplim.
        Injectors: qw, qg, qs (surface m3/d), bhplim, conc=dict(poly,surf,alk,salt), Tinj."""
        i = self.names.index(name)
        w = self.w
        if "kind" in kw:
            if w.kind[i] != kw["kind"]:
                w.mode[i] = 0
            w.kind[i] = kw["kind"]
        if "on" in kw:
            if kw["on"] and not w.on[i]:
                w.mode[i] = 0
            w.on[i] = int(kw["on"])
        for k in ("target", "bhplim", "qw", "qg", "qs", "Tinj"):
            if k in kw:
                getattr(w, k)[i] = kw[k]
        if "orat" in kw:
            w.liqlim[i] = int(kw["orat"])
        if "conc" in kw:
            c = kw["conc"]
            w.conc[i, E.POLY] = c.get("poly", 0.0)
            w.conc[i, E.SURF] = c.get("surf", 0.0)
            w.conc[i, E.ALK] = c.get("alk", 0.0)
            w.conc[i, E.SALT] = c.get("salt", 35.0)
            w.conc[i, E.TRAC] = c.get("trac", 1.0)

    def step(self, c, t1, dtmax=30.0, cfl=0.9, thermal=False, tol=2e-4):
        nd = self.n + len(self.wells)
        if "W" not in c or c["W"][0].shape[0] != nd:
            c["W"] = tuple(np.zeros(nd) for _ in range(8)) + (c["conn"],)
            nnz = len(self.g.col)
            c["mat"] = (np.zeros(nnz), np.zeros(nnz))
        opt = np.array([1.0 if thermal else 0.0, tol, 7, 2100.0, 150.0, 0.075])
        c["dt"] = E.advance(c["t"], t1, min(c["dt"], dtmax), dtmax, cfl, self.g, c["st"], self.w, self.aq, self.tab, self.fp,
                            self.rp, c["aqwe"], opt, c["acc"], c["wacc"], c["wrate"], c["flux"], c["stats"], c["W"], c["mat"])
        c["t"] = t1
        return c

    # ---- whole-schedule run
    def run(self, times, control: Callable, name="run", restart=None, snap_every=0, snap_times=None, dtmax=30.0, cfl=0.9,
            thermal=False, progress: Optional[Callable] = None, keep=None, layers=False, tol=2e-4) -> Result:
        """`control(model, i, t, ctx)` is called at the start of every report period i."""
        c = self.load(restart) if restart is not None else self.start()
        c.pop("W", None)
        nw = len(self.wells)
        nt = len(times)
        R = {k: np.zeros((nt, nw)) for k in FIELD_COLS}
        kind = np.zeros((nt, nw), dtype=np.int8)
        bhp = np.full((nt, nw), np.nan)
        cum = {k: np.zeros(nt) for k in FIELD_COLS + ["aq"]}
        pavg = np.zeros(nt); chem = np.zeros((nt, 3)); wch = np.zeros((nt, nw, 5))
        lay = np.zeros((nt, len(self.own), 4), dtype=np.float32) if layers else None
        snaps, st_t = {k: [] for k in (keep or SNAP)}, []
        m0 = self.N0.sum(0)
        want = set(np.round(snap_times, 3)) if snap_times is not None else None
        c["flux"][:] = 0
        tflux = c["t"]
        def snap(t):
            st = c["st"]
            Nw = np.maximum(st.N[:, 0], 1e-9)
            src = dict(p=st.p, sw=st.sw, so=st.so, sg=st.sg, ss=st.ss, T=st.T)
            for k in snaps:
                if k in src:
                    v = src[k]
                elif k == "cp":
                    v = np.maximum(st.M[:, 0] - st.ads[:, 0] * self.vb, 0) / Nw
                elif k == "cs":
                    v = np.maximum(st.M[:, 1] - st.ads[:, 1] * self.vb, 0) / Nw
                elif k == "sal":
                    v = st.M[:, 3] / Nw
                else:
                    v = st.M[:, 4] / Nw
                snaps[k].append(v.astype(np.float32).copy())
            st_t.append(float(t))
        if (snap_every or want) and restart is None:
            snap(c["t"])
        for i, t in enumerate(times):
            control(self, i, c["t"], c)
            a0 = c["wacc"].copy()
            t0 = c["t"]
            self.step(c, float(t), dtmax, cfl, thermal, tol)
            d = (c["wacc"] - a0) / (t - t0)
            for q, k in enumerate(FIELD_COLS):
                R[k][i] = d[:, q]
                cum[k][i] = c["acc"][q]
            cum["aq"][i] = c["acc"][7]
            with np.errstate(divide="ignore", invalid="ignore"):
                wch[i] = np.where(d[:, :1] > 1e-6, d[:, 10:15] / np.maximum(d[:, :1], 1e-9), 0)     # column 0 is water
            kind[i] = self.w.kind * self.w.on
            on = self.w.on > 0
            bhp[i, on] = self.w.bhp[on]
            hw = self.pvref * (c["st"].so)
            pavg[i] = (hw * c["st"].p).sum() / max(hw.sum(), 1e-9)
            chem[i] = c["wacc"][:, 7:10].sum(0)
            if layers:
                lay[i] = c["conn"][:4 * len(self.own)].reshape(-1, 4)
            if (snap_every and ((i + 1) % snap_every == 0 or i == nt - 1)) or (want and round(float(t), 3) in want):
                snap(t)
            if progress is not None:
                if progress((i + 1) / nt, dict(t=t, qo=R["qo"][i].sum(), qw=R["qw"][i].sum(), p=pavg[i])) is False:
                    raise InterruptedError
        inj = np.array([cum["wi"][-1] + cum["aq"][-1], 0, cum["gi"][-1], cum["si"][-1]])
        prod = np.array([cum["qw"][-1], cum["qo"][-1], cum["qg"][-1], cum["qs"][-1]])
        mb = np.abs(m0 + inj - prod - c["st"].N.sum(0)) / np.maximum(m0 + inj, 1e-9)
        s = c["stats"]
        self.last = c
        return Result(name, np.asarray(times, float), list(self.names), kind, R, bhp, cum, pavg, chem, wch, self.stoiip,
                      {k: np.array(v) for k, v in snaps.items()} if st_t else {}, st_t, lay,
                      c["flux"] / max(c["t"] - tflux, 1e-9),
                      dict(steps=int(s[0]), lin=int(s[1]), voldiff=float(s[2]), fails=int(s[3]), rejects=int(s[4]),
                           mb=mb.tolist()))

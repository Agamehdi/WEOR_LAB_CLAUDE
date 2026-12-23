"""
geology.py - synthetic but field-like reservoir geometry and properties.

* corner-point geometry with vertical, laterally curved pillars, so that fault traces are
  oblique lines and layers are displaced (throw) across faults;
* doubly plunging, asymmetric anticline;
* transmissibilities for every overlapping pair of cells, including the non-neighbour
  connections created by fault throw;
* deltaic layering with shale breaks, Gaussian random fields and sinuous channels,
  conditioned to well logs with simple kriging.

Depth is positive downwards, metres. Permeability in mD.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

import numpy as np
from scipy.ndimage import gaussian_filter

CDARCY = 0.00852702  # m3.cP/(day.bar) per mD.m


@dataclass
class FaultSpec:
    name: str
    axis: str            # "x": trace crosses the structure (between columns); "y": along the structure
    pos: float           # relative position of the trace (0..1)
    slant: float         # lateral shift of the trace from one end to the other, in cells
    throw: float         # maximum displacement, m
    start: float = 0.0   # relative start / end of the trace
    end: float = 1.0
    down: int = 1        # which side is downthrown (+1 = higher index side)
    decay: float = 900.  # distance over which displacement dies out, m
    mult: float = 0.1    # transmissibility multiplier of the fault plane


@dataclass
class LayerSpec:
    name: str
    unit: str
    h: float             # gross thickness, m
    poro: float
    perm: float          # geometric mean permeability, mD
    ntg: float
    channel: float = 0.0  # channel fraction 0..1


@dataclass
class FieldSpec:
    name: str = "Zirve-S"
    nx: int = 52
    ny: int = 30
    dx: float = 100.0
    dy: float = 100.0
    crest: float = 2590.0
    owc: float = 2712.0
    goc: float = 0.0                 # 0 = no initial gas cap
    half_length: float = 3000.0      # structure half axes, m
    half_width: float = 1250.0
    relief: float = 175.0
    asym: float = 0.25               # steeper southern flank
    bend: float = 170.0              # sinuosity of the fold axis, m
    pi: float = 278.0                # pressure at OWC
    temp: float = 78.0               # degC
    kvkh: float = 0.08
    corr_len: float = 550.0
    corr_ratio: float = 0.55
    perm_std: float = 0.55           # std of ln k inside a layer
    phi_std: float = 0.018
    margin: float = 34.0             # water leg kept below the contact, m
    # ---- shape of the trap (the defaults reproduce the anticline)
    shape: str = "anticline"         # see SHAPES
    azimuth: float = 0.0             # rotation of the structure axis, degrees
    xc: float = 0.5                  # centre of the structure, share of the model length / width
    yc: float = 0.5
    second: float = 0.13             # height of the secondary culmination, share of the relief
    rough: float = 0.022             # gentle undulations, share of the relief
    kykx: float = 0.85               # areal permeability anisotropy
    thinning: float = 0.0            # share of the layer thickness lost from one long side to the other (wedge)
    bumps: List[Dict] = field(default_factory=list)          # local corrections of the top: x, y, dz, r (m)
    surface: List[List[float]] = field(default_factory=list) # imported top surface: x, y, depth (m)
    layers: List[LayerSpec] = field(default_factory=list)
    faults: List[FaultSpec] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        d = copy.deepcopy(d)
        d["layers"] = [LayerSpec(**x) for x in d.get("layers", [])]
        d["faults"] = [FaultSpec(**x) for x in d.get("faults", [])]
        return FieldSpec(**d)


SHAPES = {     # key: (name, description, suggested parameters)
    "anticline": ("Anticline (doubly plunging)", "Elongated fold closed in every direction", dict(asym=0.25, bend=170.0, second=0.13)),
    "dome": ("Dome", "Nearly circular four-way closure, e.g. above a salt or mud diapir", dict(asym=0.0, bend=0.0, second=0.0)),
    "twin": ("Double culmination", "Two crests along one fold, separated by a saddle", dict(asym=0.15, bend=120.0, second=0.0)),
    "monocline": ("Tilted block (monocline)", "Beds dip one way; the updip side is sealed by the model edge or a fault", dict(asym=0.0, bend=0.0, second=0.0)),
    "nose": ("Structural nose", "Fold that plunges one way and is sealed updip", dict(asym=0.1, bend=80.0, second=0.0)),
    "reef": ("Reef / flat-topped build-up", "Flat crest with steep flanks", dict(asym=0.0, bend=0.0, second=0.0)),
    "horst": ("Horst ridge", "Long flat-topped ridge with steep long flanks", dict(asym=0.0, bend=60.0, second=0.0)),
    "surface": ("Imported top surface", "Depth points (X, Y, depth) from a CSV file", dict()),
}


class GeologyError(ValueError):
    """The requested geometry cannot be built; the message says what to change."""


def grf(shape, lx, ly, rng, angle=0.0):
    """Unit-variance Gaussian random field on a 2-D grid; correlation lengths in cells."""
    pad = int(3 * max(lx, ly)) + 2
    n = (shape[0] + 2 * pad, shape[1] + 2 * pad)
    w = rng.standard_normal(n)
    f = gaussian_filter(w, (lx / 1.8, ly / 1.8), mode="wrap")
    f = f[pad:pad + shape[0], pad:pad + shape[1]]
    s = np.sqrt(1.0 / (4 * np.pi * (lx / 1.8) * (ly / 1.8))) if min(lx, ly) > 1.0 else f.std()
    return f / s


# --------------------------------------------------------------------------------------
class Grid:
    """Corner-point grid with vertical pillars. Arrays are (nx, ny, nz)."""

    def __init__(self, spec: FieldSpec, seed: int = 7):
        self.spec = spec
        self.nx, self.ny, self.nz = spec.nx, spec.ny, len(spec.layers)
        self._pillars()
        self._zcorn(seed)
        self._centres()
        self._active()
        self._connections()

    # ---- lateral geometry
    def _pillars(self):
        s, nx, ny = self.spec, self.nx, self.ny
        ii, jj = np.meshgrid(np.arange(nx + 1.0), np.arange(ny + 1.0), indexing="ij")
        tj, ti = jj / ny, ii / nx
        shift_i = np.zeros_like(ii)
        shift_j = np.zeros_like(ii)
        self.fault_lines = []
        for axis, tt, base, shift, n in (("x", tj, ii, shift_i, nx), ("y", ti, jj, shift_j, ny)):
            fs = sorted([f for f in s.faults if f.axis == axis], key=lambda f: f.pos)
            nodes = [0.0] + [float(np.clip(round(f.pos * n), 2, n - 2)) for f in fs] + [float(n)]
            for q in range(1, len(fs)):
                if nodes[q + 1] <= nodes[q]:
                    raise GeologyError(f"Faults {fs[q - 1].name} and {fs[q].name} lie on the same grid line: move one of them by at least {100 / n:.0f} %.")
            # slant of the grid lines, interpolated between the fault traces
            sl = [0.0] + [f.slant for f in fs] + [0.0]
            wave = np.interp(base, nodes, sl)
            shift += wave * (tt - 0.5) + 0.12 * wave * np.sin(2 * np.pi * tt)
            for f, nd in zip(fs, nodes[1:-1]):
                self.fault_lines.append((f, int(nd)))
        self.X = (ii + shift_i) * s.dx
        self.Y = (jj + shift_j) * s.dy
        if (np.diff(self.X, axis=0) < 0.15 * s.dx).any() or (np.diff(self.Y, axis=1) < 0.15 * s.dy).any():
            raise GeologyError("Two faults cross or squeeze the grid: reduce their angle or move them apart.")

    def structure(self, x, y):
        """Top-structure depth without faults."""
        s = self.spec
        lx, ly = s.nx * s.dx, s.ny * s.dy
        if s.shape == "surface" and len(s.surface) >= 4:
            z = self._imported(x, y)
        else:
            z = self._shape(x, y, lx, ly)
        for b in s.bumps:
            z = z + b["dz"] * np.exp(-((x - b["x"]) ** 2 + (y - b["y"]) ** 2) / max(b["r"], 1.0) ** 2)
        return z

    def _imported(self, x, y):
        from scipy.interpolate import RBFInterpolator
        p = np.array(self.spec.surface, float)
        f = RBFInterpolator(p[:, :2], p[:, 2], neighbors=min(24, len(p)), kernel="linear", smoothing=1e-3)
        q = np.c_[np.clip(np.ravel(x), p[:, 0].min(), p[:, 0].max()), np.clip(np.ravel(y), p[:, 1].min(), p[:, 1].max())]
        return f(q).reshape(np.shape(x))

    def _shape(self, x, y, lx, ly):
        s = self.spec
        xc, yc = s.xc * lx, s.yc * ly
        x0, y0 = x, y
        if s.azimuth:
            a = np.radians(s.azimuth)
            x, y = xc + (x - xc) * np.cos(a) + (y - yc) * np.sin(a), yc - (x - xc) * np.sin(a) + (y - yc) * np.cos(a)
        axis_y = yc + s.bend * np.sin(2 * np.pi * (x - xc) / (1.25 * lx))
        u = (x - xc) / s.half_length
        d = y - axis_y
        w = s.half_width * np.where(d < 0, 1 - s.asym, 1 + s.asym * 0.6)
        v = d / w
        drop = s.relief * 1.25
        if s.shape == "twin":
            e = np.exp(-1.15 * (((u + 0.55) / 0.62) ** 2 + v ** 2)) + 0.88 * np.exp(-1.15 * (((u - 0.55) / 0.55) ** 2 + (v * 1.1) ** 2))
            z = s.crest + drop * np.clip(1 - e / 1.02, 0, None)
        elif s.shape == "monocline":
            t = v + 1.0                                    # 0 at the updip edge
            z = s.crest + 0.5 * drop * np.logaddexp(0, 4 * t) / 4
        elif s.shape == "nose":
            z = s.crest + drop * (1 - np.exp(-1.15 * v ** 2)) + 0.45 * drop * np.logaddexp(0, 4 * (u + 0.6)) / 4
        elif s.shape == "reef":
            z = s.crest + drop * (1 - np.exp(-1.1 * (u ** 2 + v ** 2) ** 2.2))
        elif s.shape == "horst":
            z = s.crest + drop * (1 - np.exp(-1.1 * (np.abs(u) ** 5 + np.abs(v) ** 4)))
        else:                                              # anticline, dome
            z = s.crest + s.relief * (1 - np.exp(-1.15 * (u ** 2 + v ** 2))) * 1.25
        # a secondary culmination and gentle undulations make the closure irregular
        if s.second:
            z = z - s.second * s.relief * np.exp(-(((x - xc - 0.55 * s.half_length) / 700) ** 2 + ((y - axis_y - 120) / 480) ** 2))
        return z + s.rough * s.relief * np.sin(x0 / 520.0) * np.cos(y0 / 430.0)

    def _zcorn(self, seed):
        nx, ny, nz = self.nx, self.ny, self.nz
        rng = np.random.default_rng(seed)
        top = self.structure(self.X, self.Y)
        # cell-corner tops: [i, j, ci, cj]
        zt = np.zeros((nx, ny, 2, 2))
        for a in (0, 1):
            for b in (0, 1):
                zt[:, :, a, b] = top[a:nx + a, b:ny + b]
        cx = np.zeros_like(zt)
        cy = np.zeros_like(zt)
        for a in (0, 1):
            for b in (0, 1):
                cx[:, :, a, b] = self.X[a:nx + a, b:ny + b]
                cy[:, :, a, b] = self.Y[a:nx + a, b:ny + b]
        for f, nd in self.fault_lines:
            if f.axis == "x":
                t = np.zeros_like(zt)
                for b in (0, 1):
                    t[:, :, :, b] = ((np.arange(ny) + b) / ny)[None, :, None]
                side = np.arange(nx)[:, None, None, None] >= nd
                line = np.interp(cy.ravel(), self.Y[nd], self.X[nd]).reshape(cy.shape)
                dist = np.abs(cx - line)
            else:
                t = np.zeros_like(zt)
                for a in (0, 1):
                    t[:, :, a, :] = ((np.arange(nx) + a) / nx)[:, None, None]
                side = np.arange(ny)[None, :, None, None] >= nd
                line = np.interp(cx.ravel(), self.X[:, nd], self.Y[:, nd]).reshape(cx.shape)
                dist = np.abs(cy - line)
            side = np.broadcast_to(side if f.down > 0 else ~side, zt.shape)
            tt = np.clip((t - f.start) / max(f.end - f.start, 1e-6), 0, 1)
            prof = np.sin(np.pi * tt) ** 0.6 if (f.start > 0 or f.end < 1) else 0.72 + 0.28 * np.sin(np.pi * tt)
            prof = np.where((t < f.start) | (t > f.end), 0, prof)
            zt = zt + side * f.throw * prof * np.exp(-dist / f.decay)
        self.ztop = zt
        z = np.zeros((nx, ny, nz + 1, 2, 2))
        z[:, :, 0] = zt
        for k, lay in enumerate(self.spec.layers):
            g = grf((nx + 1, ny + 1), 9, 6, rng)
            h = lay.h * np.clip(1 + 0.13 * g, 0.55, 1.5)
            if self.spec.thinning:
                h = h * np.clip(1 - self.spec.thinning * np.linspace(0, 1, ny + 1)[None], 0.05, None)
            for a in (0, 1):
                for b in (0, 1):
                    z[:, :, k + 1, a, b] = z[:, :, k, a, b] + h[a:nx + a, b:ny + b]
        self.zc = z
        self.cx, self.cy = cx, cy

    def _centres(self):
        z = self.zc
        zm = z.mean(axis=(3, 4))
        self.depth = 0.5 * (zm[:, :, :-1] + zm[:, :, 1:])
        self.dz = zm[:, :, 1:] - zm[:, :, :-1]
        self.xc = self.cx.mean(axis=(2, 3))
        self.yc = self.cy.mean(axis=(2, 3))
        p = np.stack([self.cx, self.cy], -1)
        d1 = p[:, :, 1, 1] - p[:, :, 0, 0]
        d2 = p[:, :, 0, 1] - p[:, :, 1, 0]
        self.area = 0.5 * np.abs(d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0])
        self.vol = self.area[:, :, None] * self.dz

    def _active(self):
        act = self.depth < self.spec.owc + self.spec.margin
        act &= np.array([l.ntg > 0.02 for l in self.spec.layers])[None, None, :]
        self.active = act
        self.idx = -np.ones(act.shape, dtype=np.int64)
        order = np.argwhere(act)
        self.idx[act] = np.arange(len(order))
        self.ijk = order
        self.n = len(order)
        if self.n < 60 or (self.depth[act] < self.spec.owc).sum() < 20:
            raise GeologyError("There is almost no rock above the oil-water contact: deepen the OWC or raise the crest.")

    # ---- connection list with geometric factors
    def _connections(self):
        nx, ny, nz, idx = self.nx, self.ny, self.nz, self.idx
        C1, C2, G1, G2, DIR, FLT = [], [], [], [], [], []
        s = (np.arange(16) + 0.5) / 16
        flt_x = {nd: n for n, (f, nd) in enumerate(self.fault_lines) if f.axis == "x"}
        flt_y = {nd: n for n, (f, nd) in enumerate(self.fault_lines) if f.axis == "y"}
        for axis in (0, 1):
            ni, nj = (nx - 1, ny) if axis == 0 else (nx, ny - 1)
            for i in range(ni):
                for j in range(nj):
                    i2, j2 = (i + 1, j) if axis == 0 else (i, j + 1)
                    if axis == 0:
                        za = self.zc[i, j, :, 1, :]
                        zb = self.zc[i2, j2, :, 0, :]
                        pa = np.array([self.X[i + 1, j], self.Y[i + 1, j]])
                        pb = np.array([self.X[i + 1, j + 1], self.Y[i + 1, j + 1]])
                        fid = flt_x.get(i + 1, -1)
                    else:
                        za = self.zc[i, j, :, :, 1]
                        zb = self.zc[i2, j2, :, :, 0]
                        pa = np.array([self.X[i, j + 1], self.Y[i, j + 1]])
                        pb = np.array([self.X[i + 1, j + 1], self.Y[i + 1, j + 1]])
                        fid = flt_y.get(j + 1, -1)
                    if (idx[i, j] < 0).all() or (idx[i2, j2] < 0).all():
                        continue
                    A = za[:, 0:1] * (1 - s) + za[:, 1:2] * s     # [nz+1, ns]
                    B = zb[:, 0:1] * (1 - s) + zb[:, 1:2] * s
                    e = pb - pa
                    L = np.hypot(*e)
                    nrm = np.array([e[1], -e[0]]) / L
                    ca = np.array([self.xc[i, j], self.yc[i, j]])
                    cb = np.array([self.xc[i2, j2], self.yc[i2, j2]])
                    offset = np.abs(za - zb).max() > 0.01
                    for k in range(nz):
                        if idx[i, j, k] < 0:
                            continue
                        rng_k = range(nz) if offset else (k,)
                        for m in rng_k:
                            if idx[i2, j2, m] < 0:
                                continue
                            t = np.maximum(A[k], B[m])
                            b = np.minimum(A[k + 1], B[m + 1])
                            h = np.maximum(b - t, 0)
                            hm = h.mean()
                            if hm < 0.02:
                                continue
                            area = hm * L
                            zf = (h * 0.5 * (t + b)).sum() / h.sum()
                            sf = (h * s).sum() / h.sum()
                            pf = pa + sf * e
                            da = np.array([*(pf - ca), zf - self.depth[i, j, k]])
                            db = np.array([*(pf - cb), zf - self.depth[i2, j2, m]])
                            ga = area * abs(da[:2] @ nrm) / (da @ da)
                            gb = area * abs(db[:2] @ nrm) / (db @ db)
                            C1.append(idx[i, j, k]); C2.append(idx[i2, j2, m])
                            G1.append(ga); G2.append(gb); DIR.append(axis)
                            FLT.append(fid if offset or fid >= 0 else -1)
        a = self.active
        ii, jj, kk = np.nonzero(a[:, :, :-1] & a[:, :, 1:])
        ar = self.area[ii, jj]
        C1 += list(idx[ii, jj, kk]); C2 += list(idx[ii, jj, kk + 1])
        G1 += list(ar / (0.5 * self.dz[ii, jj, kk])); G2 += list(ar / (0.5 * self.dz[ii, jj, kk + 1]))
        DIR += [2] * len(ii); FLT += [-1] * len(ii)
        self.c1 = np.array(C1, dtype=np.int64); self.c2 = np.array(C2, dtype=np.int64)
        self.g1 = np.array(G1); self.g2 = np.array(G2)
        self.cdir = np.array(DIR, dtype=np.int64); self.cflt = np.array(FLT, dtype=np.int64)

    def trans(self, kx, ky, kz, ntg, fault_mult):
        """Harmonic two-point transmissibilities (m3.cP/day/bar); property arrays on active cells."""
        k1 = np.choose(self.cdir, [kx[self.c1] * ntg[self.c1], ky[self.c1] * ntg[self.c1], kz[self.c1]])
        k2 = np.choose(self.cdir, [kx[self.c2] * ntg[self.c2], ky[self.c2] * ntg[self.c2], kz[self.c2]])
        a, b = self.g1 * k1, self.g2 * k2
        T = CDARCY * a * b / np.maximum(a + b, 1e-30)
        m = np.ones(len(T))
        for n, fm in enumerate(fault_mult):
            m[self.cflt == n] = fm
        return T * m

    def full(self, v, fill=np.nan):
        out = np.full(self.active.shape, fill, dtype=float)
        out[self.active] = v
        return out

    def cell(self, i, j, k):
        return self.idx[i, j, k]


# --------------------------------------------------------------------------------------
def channel_map(grid: Grid, rng, n=3, width=260.0, amp=330.0):
    """0..1 indicator of sinuous channels running obliquely across the structure."""
    x, y = grid.xc, grid.yc
    out = np.zeros_like(x)
    ly = grid.ny * grid.spec.dy
    for _ in range(n):
        y0 = rng.uniform(0.12, 0.88) * ly
        slope = rng.uniform(-0.28, 0.28)
        wl = rng.uniform(1600, 3000)
        ph = rng.uniform(0, 2 * np.pi)
        a = amp * rng.uniform(0.5, 1.2)
        c = y0 + slope * (x - x.mean()) + a * np.sin(2 * np.pi * x / wl + ph) + 0.3 * a * np.sin(5.1 * np.pi * x / wl)
        w = width * rng.uniform(0.7, 1.3)
        out = np.maximum(out, np.exp(-((y - c) / w) ** 4))
    return out


def krige_correction(xw, yw, resid, x, y, lx, ly):
    """Simple kriging of residuals with a Gaussian covariance."""
    if len(xw) == 0:
        return np.zeros_like(x)
    def cov(dx, dy):
        return np.exp(-((dx / lx) ** 2 + (dy / ly) ** 2) / 1.3)
    K = cov(xw[:, None] - xw[None], yw[:, None] - yw[None]) + 1e-3 * np.eye(len(xw))
    w = np.linalg.solve(K, resid)
    return (cov(x[..., None] - xw, y[..., None] - yw) * w).sum(-1)


@dataclass
class Rock:
    """Properties on active cells."""
    poro: np.ndarray
    kx: np.ndarray
    ntg: np.ndarray
    kvkh: float = 0.08
    kykx: float = 0.85

    @property
    def ky(self):
        return self.kx * self.kykx

    @property
    def kz(self):
        # shale breaks and low net-to-gross reduce vertical communication
        return self.kx * self.kvkh * np.clip(self.ntg, 0.02, 1) ** 1.5


def make_rock(grid: Grid, seed: int, channels: bool = False, logs: Optional[Dict] = None,
              bias=None) -> Rock:
    """Unconditional or log-conditioned realisation of ln k, porosity and NTG."""
    s = grid.spec
    rng = np.random.default_rng(seed)
    lx, ly = s.corr_len / s.dx, s.corr_len * s.corr_ratio / s.dy
    shp = (grid.nx, grid.ny)
    lnk = np.zeros(grid.active.shape); phi = np.zeros_like(lnk); ntg = np.zeros_like(lnk)
    for k, lay in enumerate(s.layers):
        g1, g2, g3 = grf(shp, lx, ly, rng), grf(shp, lx, ly, rng), grf(shp, lx, ly, rng)
        lk = np.log(lay.perm) + s.perm_std * g1
        ph = lay.poro + s.phi_std * (0.75 * g1 + 0.66 * g2)
        nt = lay.ntg + 0.05 * (0.6 * g1 + 0.8 * g3)
        if channels and lay.channel > 0:
            c = channel_map(grid, rng, n=max(1, int(round(4 * lay.channel))))
            lk += 1.05 * c - 0.42 * lay.channel
            ph += 0.022 * c
            nt += 0.07 * c
        if bias is not None:
            lk += bias[k]
        if logs is not None:
            m = logs["layer"] == k
            iw, jw = logs["i"][m], logs["j"][m]
            xw, yw = grid.xc[iw, jw], grid.yc[iw, jw]
            L1, L2 = s.corr_len, s.corr_len * s.corr_ratio
            for arr, key in ((lk, "lnk"), (ph, "poro"), (nt, "ntg")):
                arr += krige_correction(xw, yw, logs[key][m] - arr[iw, jw], grid.xc, grid.yc, L1, L2)
        lnk[:, :, k], phi[:, :, k], ntg[:, :, k] = lk, ph, nt
    a = grid.active
    return Rock(np.clip(phi[a], 0.05, 0.36), np.clip(np.exp(lnk[a]), 0.05, 6000), np.clip(ntg[a], 0.05, 1.0), s.kvkh, s.kykx)


def well_logs(grid: Grid, rock: Rock, columns, noise=0.0, seed=0) -> Dict:
    """Layer-averaged 'log' data read from a model at the given (i, j) columns."""
    rng = np.random.default_rng(seed)
    I, J, K, a, b, c = [], [], [], [], [], []
    for (i, j) in columns:
        for k in range(grid.nz):
            n = grid.idx[i, j, k]
            if n < 0:
                continue
            I.append(i); J.append(j); K.append(k)
            a.append(np.log(rock.kx[n]) + noise * rng.standard_normal())
            b.append(rock.poro[n] + 0.02 * noise * rng.standard_normal())
            c.append(rock.ntg[n])
    return dict(i=np.array(I), j=np.array(J), layer=np.array(K), lnk=np.array(a), poro=np.array(b), ntg=np.array(c))


# --------------------------------------------------------------------------------------
def deltaic_layers(scale=1.0, kscale=1.0):
    L = LayerSpec
    return [
        L("A1", "A", 7.5 * scale, 0.215, 190 * kscale, 0.80, 0.5),
        L("A2", "A", 8.5 * scale, 0.235, 340 * kscale, 0.88, 0.75),
        L("A3", "A", 7.0 * scale, 0.205, 150 * kscale, 0.76, 0.35),
        L("S1", "Shale", 4.0 * scale, 0.115, 2.2 * kscale, 0.22, 0.0),
        L("B1", "B", 8.0 * scale, 0.225, 260 * kscale, 0.84, 0.6),
        L("B2", "B", 8.0 * scale, 0.200, 120 * kscale, 0.75, 0.3),
        L("S2", "Shale", 4.5 * scale, 0.110, 1.5 * kscale, 0.20, 0.0),
        L("C1", "C", 7.5 * scale, 0.210, 170 * kscale, 0.80, 0.5),
        L("C2", "C", 9.0 * scale, 0.185, 75 * kscale, 0.70, 0.2),
    ]


def preset(key: str) -> FieldSpec:
    F = FaultSpec
    if key == "anticline":
        return FieldSpec(layers=deltaic_layers(), faults=[
            F("F1", "x", 0.27, 5.0, 38.0, down=-1, mult=0.03, decay=1500),
            F("F2", "x", 0.70, -4.5, 24.0, down=1, mult=0.12, decay=1200),
            F("F3", "y", 0.60, 2.0, 15.0, start=0.32, end=0.68, down=1, mult=0.25, decay=700)])
    if key == "heavy":   # shallower, more viscous oil: polymer / hot-water candidate
        return FieldSpec(name="Dayaz-S", nx=44, ny=28, dx=80, dy=80, crest=1080, owc=1165, half_length=2100,
                         half_width=850, relief=125, pi=118, temp=46, bend=120, margin=26,
                         layers=deltaic_layers(0.85, 2.6), faults=[
                             F("F1", "x", 0.36, 4.0, 22.0, down=1, mult=0.08, decay=900),
                             F("F2", "x", 0.68, -3.0, 14.0, down=-1, mult=0.2, decay=900)])
    if key == "gascap":  # light oil with an initial gas cap and a graben
        return FieldSpec(name="Qraben-S", nx=48, ny=30, crest=2980, owc=3118, goc=3015, half_length=2700,
                         half_width=1250, pi=332, temp=92, relief=190, layers=deltaic_layers(1.05, 0.7), faults=[
                             F("F1", "x", 0.40, 3.0, 30.0, down=1, mult=0.05, decay=700),
                             F("F2", "x", 0.60, 3.0, 30.0, down=-1, mult=0.05, decay=700)])
    raise KeyError(key)

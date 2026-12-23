"""
project.py - user-defined reservoir studies.

A project is one JSON-serialisable dictionary: geology, fluids, relative permeability, wells, dates, observation
settings and forecast scenarios. `ProjectCase` turns it into the same object the rest of the package works with, so the
simulator, the ensemble tools, the viewer and the flow diagnostics run on it unchanged.

Folder of a project (data/projects/<slug>):
    project.json      the inputs being edited
    run.json          the inputs of the last history run (results always belong to this copy)
    history.npz       history run;  restart_*.pkl: state at its end;  runs/: forecasts;  hm.npz: ensemble and history match
"""
from __future__ import annotations

import copy
import csv
import datetime as dt
import hashlib
import io
import json
import multiprocessing as mp
import os
import pickle
import re
import shutil
import threading
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import fields
from typing import Dict, List

import numpy as np
from scipy.ndimage import binary_dilation

from . import store
from .case import DATA, INJ_SALT, MONTH, Case, CaseSpec, Observations, Params, case_setup, clip_scalars, column_cells, oil_column, place_history_wells
from .fluids import Fluid, RockFluid, build_pvt, dead_visc, live_visc
from .geology import FaultSpec, FieldSpec, GeologyError, Grid, LayerSpec, Rock, make_rock, well_logs
from .model import Aquifer, I, Model, P, WellDef
from .strategies import Strategy, nearest, pattern_nodes, run_strategy, voidage

ROOT = os.path.join(DATA, "projects")
TEMPLATES = {"anticline": ("Faulted anticline", "Medium oil (26 °API), nine deltaic layers, three faults"),
             "heavy": ("Shallow viscous-oil anticline", "Heavy oil (20 °API), shallow and high-permeability"),
             "gascap": ("Graben with a gas cap", "Light oil (33 °API) below an initial gas cap, two faults")}
DESIGNS = {     # key: (name, description)
    "peripheral": ("Peripheral", "Producers inside the oil zone, injectors around the oil-water contact"),
    "fivespot": ("Five-spot", "One injector per producer, staggered square lattice"),
    "inv9": ("Inverted nine-spot", "One injector per three producers"),
    "ninespot": ("Normal nine-spot", "Three injectors per producer"),
    "sevenspot": ("Inverted seven-spot", "One injector per two producers, hexagonal lattice"),
    "norm7": ("Normal seven-spot", "Two injectors per producer, hexagonal lattice"),
    "dline": ("Direct line drive", "Rows of injectors facing rows of producers"),
    "line": ("Staggered line drive", "Rows shifted by half a spacing"),
    "crestal": ("Crestal", "Injectors along the crest, producers on the flanks"),
    "edge": ("Edge line (one flank)", "Injectors along one flank only"),
    "irregular": ("Irregular", "Uneven spacing with injectors among the producers, as in many old fields")}
LATTICE = ("fivespot", "inv9", "ninespot", "sevenspot", "norm7", "dline", "line")
RATIO = dict(fivespot=1.0, inv9=1 / 3, ninespot=3.0, sevenspot=0.5, norm7=2.0, dline=1.0, line=1.0)      # injectors per producer

# observation variables: name, unit, scale from SI rates, colour key, default settings
VARS = {
    "qo": ("Oil rate", "m³/d", "oil"), "ql": ("Liquid rate", "m³/d", "liq"), "qw": ("Water rate", "m³/d", "water"), "qg": ("Gas rate", "10³ m³/d", "gas"),
    "wct": ("Water cut", "%", "water"), "gor": ("Gas–oil ratio (GOR)", "m³/m³", "gas"), "pavg": ("Average reservoir pressure", "bar", "pres"),
    "bhp": ("Bottom-hole pressure", "bar", "pres"), "wi": ("Water injection rate", "m³/d", "inj"), "cumo": ("Cumulative oil", "10⁶ m³", "oil")}
FIELD_VARS = ("qo", "ql", "qw", "qg", "wct", "gor", "pavg", "wi", "cumo")
WELL_VARS = ("qo", "ql", "qw", "qg", "wct", "gor", "bhp", "wi")
OBS0 = dict(show=True, every=2, size=6, dev=5.0, noise=2.5, shift=0.0, t0=0.0, t1=1.0, seed=1)
OBS = {"qo": {}, "ql": dict(dev=3.0, noise=1.5), "qw": dict(dev=7.0, noise=3.0), "qg": dict(dev=8.0, noise=4.0, every=3), "wct": dict(dev=4.0, noise=2.0),
       "gor": dict(dev=7.0, noise=5.0, every=3), "pavg": dict(dev=2.0, noise=0.8, every=6, size=8), "bhp": dict(dev=2.5, noise=1.5, every=3),
       "wi": dict(dev=1.5, noise=1.5), "cumo": dict(dev=1.0, noise=0.2, every=6)}


# ================================================================== dates
def date(s) -> dt.date:
    return s if isinstance(s, dt.date) and not isinstance(s, dt.datetime) else dt.date.fromisoformat(str(s)[:10])


def months(a, b):
    return int(round((date(b) - date(a)).days / MONTH))


def add_months(d, n):
    d = date(d)
    q = d.year * 12 + d.month - 1 + int(n)
    return dt.date(q // 12, q % 12 + 1, 1)


# ================================================================== specification
def template(key="anticline", name=None) -> dict:
    """Default project: geology, fluids, wells and dates of one of the reference fields."""
    fs, cs, fl, rf, aq, _ = case_setup(key)
    fs.name = name or TEMPLATES[key][0]
    grid = Grid(fs)
    s = dict(version=1, name=fs.name, template=key, note="", geology=fs.to_dict(), channels=True, seed=1000 + cs.seed, fluid=fl.to_dict(), rock=rf.to_dict(),
             aquifer=dict(size=float(aq.size), pi=float(aq.pi)),
             time=dict(start=cs.start, hist_end=str(add_months(cs.start, cs.n_hist)), pred_end=str(add_months(cs.start, cs.n_hist + 240))),
             control=dict(prod="liquid", inj="rate", vrr=0.95, variability=0.08, blind=0),
             design=dict(pattern="peripheral", n_prod=cs.n_prod, n_inj=cs.n_inj, spacing=0.0, first=0, every=cs.drill_every, inj_start=cs.inj_start, inj_every=4,
                         q_liq=float(cs.q_liq), q_inj=float(cs.q_inj), bhp_prod=float(cs.bhp_prod), bhp_inj=float(cs.bhp_inj), seed=cs.seed),
             obs={k: {**OBS0, **v} for k, v in OBS.items()}, wells=[], scenarios=[])
    s["wells"] = _table(s, grid, [(w.name, w.kind, *w.ij, w.skin) for w in place_history_wells(grid, cs)])
    return s


def _table(s, grid, pts) -> List[dict]:
    """Rows of the well table from (name, kind, i, j, skin)."""
    d, t0 = s["design"], s["time"]["start"]
    out, n = [], {P: 0, I: 0}
    for (nm, kind, i, j, skin) in pts:
        q = n[kind]; n[kind] += 1
        st = add_months(t0, d["first"] + q * d["every"] if kind == P else d["inj_start"] + q * d["inj_every"])
        out.append(dict(name=nm, type="Producer" if kind == P else "Injector", i=int(i) + 1, j=int(j) + 1, start=str(st), stop=None, convert=None,
                        rate=float(d["q_liq"] if kind == P else d["q_inj"]), bhp=float(d["bhp_prod"] if kind == P else d["bhp_inj"]), skin=float(skin), top=1, bottom=grid.nz))
    return out


def model_part(s) -> dict:
    """Everything that changes the history run (observation settings and scenarios do not)."""
    q = {k: s[k] for k in ("geology", "channels", "seed", "fluid", "rock", "aquifer", "wells")}
    q["time"] = {k: s["time"][k] for k in ("start", "hist_end")}
    q["control"] = {k: v for k, v in s["control"].items() if k != "blind"}
    q["geology"] = {k: v for k, v in q["geology"].items() if k != "name"}
    return q


def digest(x) -> str:
    return hashlib.sha1(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:12]


def stamp(s) -> str:
    return digest(model_part(s))


# ================================================================== storage
def slug(name):
    q = store.slug(re.sub(r"[^\x00-\x7f]", "", name)) or "project"
    return q[:40]


def folder(sl):
    return os.path.join(ROOT, sl)


def key_of(sl):
    return "projects/" + sl


def projects() -> Dict[str, str]:
    """{slug: name}, most recently changed first."""
    out = []
    if os.path.isdir(ROOT):
        for d in os.listdir(ROOT):
            fn = os.path.join(ROOT, d, "project.json")
            if os.path.exists(fn):
                try:
                    with open(fn, encoding="utf8") as f:
                        out.append((json.load(f)["name"], d))
                except (ValueError, KeyError):
                    continue
    return {d: n for n, d in sorted(out, key=lambda x: x[0].lower())}


def new_name(name):
    """The name itself, or with a number when a project already has it."""
    used, b, n = set(projects().values()), name, 2
    while name in used:
        name = f"{b} {n}"; n += 1
    return name


def new_slug(name):
    b, n = slug(name), 2
    s = b
    while os.path.exists(folder(s)):
        s = f"{b}_{n}"; n += 1
    return s


def write_json(fn, s):
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    tmp = f"{fn}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(s, f, ensure_ascii=False, indent=1, default=str)
    os.replace(tmp, fn)


def save(sl, s):
    write_json(os.path.join(folder(sl), "project.json"), s)


def load(sl, fn="project.json"):
    p = os.path.join(folder(sl), fn)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf8") as f:
        return upgrade(json.load(f))


def upgrade(s):
    """Fills fields that an older or hand-edited file does not have."""
    b = dict(control=dict(prod="liquid", inj="rate", vrr=0.95, variability=0.08, blind=0), channels=True, seed=1011, note="", scenarios=[], wells=[],
             aquifer=dict(size=25.0, pi=40.0), obs={})
    for k, v in b.items():
        s.setdefault(k, copy.deepcopy(v))
    for k in ("geology", "fluid", "rock", "time"):
        if k not in s:
            raise ValueError(f"This is not a WEOR Lab project: “{k}” is missing.")
    for k, v in b["control"].items():
        s["control"].setdefault(k, v)
    s["obs"] = {k: {**OBS0, **v, **s["obs"].get(k, {})} for k, v in OBS.items()}
    known = lambda cls, d: {k: v for k, v in d.items() if k in {f.name for f in fields(cls)}}
    s["geology"] = FieldSpec.from_dict(known(FieldSpec, s["geology"])).to_dict()
    s["fluid"], s["rock"] = Fluid(**known(Fluid, s["fluid"])).to_dict(), RockFluid(**known(RockFluid, s["rock"])).to_dict()
    return s


def delete(sl):
    p = folder(sl)
    if sl and os.path.dirname(os.path.abspath(p)) == os.path.abspath(ROOT) and os.path.exists(os.path.join(p, "project.json")):
        shutil.rmtree(p)


# ================================================================== building blocks
_GRIDS: Dict[str, Grid] = {}


def grid_of(geology: dict) -> Grid:
    g = {k: v for k, v in geology.items() if k not in ("name", "pi", "temp", "kvkh", "kykx", "corr_len", "corr_ratio", "perm_std", "phi_std")}
    for q in g["layers"]:
        q = dict(q)
    h = digest(g)
    if h not in _GRIDS:
        fs = FieldSpec.from_dict(geology)
        if not fs.layers:
            raise GeologyError("Add at least one layer.")
        if all(l.ntg <= 0.02 for l in fs.layers):
            raise GeologyError("Every layer has a net-to-gross of zero: there is no reservoir rock.")
        G = Grid(fs)
        while len(_GRIDS) > 5:
            _GRIDS.pop(next(iter(_GRIDS)))
        _GRIDS[h] = G
    G = copy.copy(_GRIDS[h])
    G.spec = FieldSpec.from_dict(geology)          # pressure, heterogeneity ... may differ
    _relink(G)
    return G


def _relink(G):
    f = {x.name: x for x in G.spec.faults}
    G.fault_lines = [(f.get(a.name, a), nd) for a, nd in G.fault_lines]


def rock_of(s, grid) -> Rock:
    return make_rock(grid, int(s["seed"]), channels=bool(s["channels"]))


def fluid_of(s) -> Fluid:
    f = dict(s["fluid"])
    f["temp"], f["pref"] = s["geology"]["temp"], s["geology"]["pi"]
    return Fluid(**f)


def rel_day(s, d):
    return np.inf if not d else (date(d) - date(s["time"]["start"])).days


def wells_of(s, grid):
    """(well definitions, messages about rows that cannot be used)."""
    out, msg, seen = [], [], set()
    for n, w in enumerate(s["wells"]):
        nm = str(w.get("name") or "").strip()
        if not nm:
            msg.append(f"Row {n + 1}: the well has no name and is skipped."); continue
        if nm in seen:
            msg.append(f"{nm}: the name is used twice; the second well is skipped."); continue
        i, j = int(w["i"]) - 1, int(w["j"]) - 1
        if not (0 <= i < grid.nx and 0 <= j < grid.ny):
            msg.append(f"{nm}: I = {i + 1}, J = {j + 1} is outside the grid ({grid.nx} × {grid.ny}); the well is skipped."); continue
        kind = P if str(w["type"]).lower().startswith("p") else I
        a, b = int(w.get("top") or 1) - 1, int(w.get("bottom") or grid.nz)
        c = [q for q in column_cells(grid, i, j, kind) if a <= q[2] < b]
        if not c:
            msg.append(f"{nm}: no {'oil-bearing' if kind == P else 'reservoir'} interval at I = {i + 1}, J = {j + 1}, layers {a + 1}–{b}; the well is skipped."); continue
        seen.add(nm)
        out.append(WellDef(nm, c, kind, skin=float(w.get("skin") or 0)))
    return out, msg


def check(s, grid=None) -> List[tuple]:
    """Plausibility messages: (level, text) with level "error" or "warning"."""
    out = []
    g, fl = s["geology"], fluid_of(s)
    _, _, info = build_pvt(fl)
    if g["goc"] > 0 and g["goc"] >= g["owc"]:
        out.append(("error", "The gas-oil contact must lie above the oil-water contact."))
    if not g["goc"] and info["pb"] > g["pi"]:
        out.append(("warning", f"The bubble point ({info['pb']:.0f} bar) is above the initial pressure ({g['pi']:.0f} bar). Lower the solution GOR, or define a gas cap."))
    if months(s["time"]["start"], s["time"]["hist_end"]) < 6:
        out.append(("error", "The history must be at least 6 months long."))
    if months(s["time"]["start"], s["time"]["hist_end"]) > 600:
        out.append(("error", "The history can be at most 50 years long."))
    if date(s["time"]["pred_end"]) <= date(s["time"]["hist_end"]):
        out.append(("error", "The prediction must end after the history."))
    if g["pi"] > 640:
        out.append(("error", "The fluid tables end at 700 bar: use an initial pressure below 640 bar."))
    if grid is None:
        return out
    W, msg = wells_of(s, grid)
    lost = [m.split(":")[0] for m in msg if "interval at" in m or "outside the grid" in m]
    out += [("warning", m) for m in msg if not ("interval at" in m or "outside the grid" in m)]
    if len(lost) == 1:
        out.append(("warning", next(m for m in msg if m.startswith(lost[0] + ":"))))
    elif lost:
        out.append(("warning", f"{len(lost)} of {len(s['wells'])} wells do not reach the reservoir and are skipped: {', '.join(lost)}. Move them, or place the wells again."))
    act = [w for w in s["wells"] if rel_day(s, w["start"]) < rel_day(s, s["time"]["hist_end"])]
    names = {w.name for w in W}
    if not any(w["name"] in names and str(w["type"]).startswith("P") for w in act):
        out.append(("error", "No producer is on stream during the history period."))
    for w in s["wells"]:
        if str(w["type"]).startswith("I") and w["bhp"] <= g["pi"] and not w.get("stop"):
            out.append(("warning", f"{w['name']}: the injection pressure limit ({w['bhp']:.0f} bar) is not above the initial reservoir pressure.")); break
    for w in s["wells"]:
        if str(w["type"]).startswith("P") and w["bhp"] >= g["pi"]:
            out.append(("warning", f"{w['name']}: the flowing-pressure limit ({w['bhp']:.0f} bar) is not below the initial reservoir pressure, so the well cannot flow.")); break
    if grid.n > 22000:
        out.append(("warning", f"The model has {grid.n:,} active cells: a history run can take several minutes."))
    return out


def base_model(s, grid=None, wells=None) -> Model:
    grid = grid or grid_of(s["geology"])
    return Model(grid, rock_of(s, grid), fluid_of(s), RockFluid(**s["rock"]), wells_of(s, grid)[0] if wells is None else wells, aquifer=Aquifer(**s["aquifer"]))


# ================================================================== well placement
def _greedy(grid, score, n, r0, taken=()):
    """Up to n columns with the best score and mutual spacing as large as possible."""
    x, y = grid.xc, grid.yc
    r, pts = r0, []
    while r > 0.9 * grid.spec.dx:
        s = score.copy()
        for (i, j) in taken:
            s[(x - x[i, j]) ** 2 + (y - y[i, j]) ** 2 < (0.75 * r) ** 2] = 0
        pts = []
        while len(pts) < n and s.max() > 0:
            i, j = map(int, np.unravel_index(np.argmax(s), s.shape))
            pts.append((i, j))
            s[(x - x[i, j]) ** 2 + (y - y[i, j]) ** 2 < r ** 2] = 0
        if len(pts) >= n:
            break
        r *= 0.95
    return pts


def _spread(grid, mask, n, taken, dmin):
    """n columns of a mask, each time the one farthest from the previous choices (evenly along a contact)."""
    x, y = grid.xc, grid.yc
    c = np.argwhere(mask)
    if not len(c):
        return []
    d = np.full(len(c), 1e9)
    D = lambda i, j: np.hypot(x[c[:, 0], c[:, 1]] - x[i, j], y[c[:, 0], c[:, 1]] - y[i, j])
    for (i, j) in taken:
        d[D(i, j) < dmin] = 0
    far = np.full(len(c), 1e9)
    first = int(np.argmin(np.where(d > 0, x[c[:, 0], c[:, 1]], 1e12)))
    out = []
    for q in range(n):
        k = first if q == 0 else int(np.argmax(np.minimum(far, d)))
        if q and min(far[k], d[k]) <= 0.9 * grid.spec.dx:
            break
        i, j = map(int, c[k]); out.append((i, j))
        far = np.minimum(far, D(i, j))
    return out


def place(s, grid=None):
    """Wells of the chosen design. Returns (rows of the well table, message)."""
    grid = grid or grid_of(s["geology"])
    d = s["design"]
    n_p, n_i, kind = int(d["n_prod"]), int(d["n_inj"]), d["pattern"]
    rng = np.random.default_rng(int(d["seed"]))
    h = oil_column(grid)
    can = np.zeros(h.shape, bool)
    for i, j in np.argwhere(h > 0.12 * h.max()):
        can[i, j] = bool(column_cells(grid, i, j, P))
    near = np.zeros(h.shape, bool)                  # keep wells off the fault planes
    for f, nd in grid.fault_lines:
        if f.axis == "x":
            near[max(nd - 1, 0):nd + 1] = True
        else:
            t = (np.arange(grid.nx) + .5) / grid.nx
            near[(t >= f.start) & (t <= f.end), max(nd - 1, 0):nd + 1] = True
    good = can & ~near if (can & ~near).sum() > n_p else can
    h = np.where(good, h, 0)
    x, y, note = grid.xc, grid.yc, ""
    dx = float(np.hypot(grid.spec.dx, grid.spec.dy) / np.sqrt(2))
    A = can.sum() * grid.spec.dx * grid.spec.dy
    if kind in LATTICE:
        def nodes(a):
            pp, ii, used = [], [], set()
            for (u, v, r) in pattern_nodes(grid, kind, a):
                c = nearest(grid, u, v)
                if can[c] and c not in used:
                    used.add(c); (pp if r == P else ii).append(c)
            return pp, ii
        if d["spacing"] > 0:
            a = float(d["spacing"]); pp, ii = nodes(a)
        else:
            a = 2.2 * np.sqrt(A / max(n_p + n_i, 1))
            pp, ii = nodes(a)
            while (len(pp) < n_p or len(ii) < n_i) and a > 1.6 * dx:
                a *= 0.965; pp, ii = nodes(a)
        # producers: the best oil columns closest to the centre of the oil zone
        cx, cy = (x * h).sum() / h.sum(), (y * h).sum() / h.sum()
        R = np.sqrt(A / np.pi)
        sc = lambda c: oil_column(grid)[c] / h.max() - 0.5 * np.hypot((x[c] - cx) / R, (y[c] - cy) / R)
        pp = sorted(pp, key=sc, reverse=True)[:n_p]
        nb = lambda c: sum(np.hypot(x[c] - x[q], y[c] - y[q]) < 1.55 * a for q in pp)
        ii = sorted(ii, key=lambda c: nb(c) + 0.2 * sc(c), reverse=True)[:n_i]
        note = f"Well spacing {a:.0f} m."
    else:
        r0 = 1.25 * np.sqrt(A / max(n_p + (n_i if kind in ("crestal", "irregular") else 0), 1))
        top = np.where(can, grid.depth[:, :, 0], np.nan)
        ii = []
        if kind == "crestal" and n_i:
            ii = _spread(grid, can & (top < np.nanpercentile(top, 22)), n_i, [], dx)
        if kind == "irregular":
            sc = h * np.clip(1 + 0.28 * rng.standard_normal(h.shape), 0.05, None)
            pts = _greedy(grid, sc, n_p + n_i, r0 * 0.8)
            zz = sorted(pts, key=lambda c: -grid.depth[c[0], c[1], 0] + 14 * rng.standard_normal())
            ii, pp = zz[:n_i], [c for c in pts if c not in zz[:n_i]]
        else:
            pp = _greedy(grid, h * (1 + 0.06 * rng.standard_normal(h.shape)), n_p, r0, ii)
        if kind in ("peripheral", "edge") and n_i:
            act = np.zeros(can.shape, bool)
            for i, j in np.argwhere(grid.active.any(2)):
                act[i, j] = len(column_cells(grid, i, j, I)) >= min(2, grid.nz)
            H0 = oil_column(grid); wide = H0 > 0.10 * H0.max()
            ring = binary_dilation(wide, iterations=2) & ~wide & act
            if ring.sum() < 2 * n_i:
                ring = binary_dilation(wide, iterations=3) & act & (H0 < 0.45 * H0.max())
            if kind == "edge":
                ring &= (grid.depth[:, :, 0] > np.nanmedian(top)) & (y < cyc(grid, wide)) if ring.any() else ring
                if not ring.any():
                    ring = act & (y < np.percentile(y[wide], 15))
            ii = _spread(grid, ring, n_i, pp, 1.5 * dx)
    pts = [(f"P-{q + 1}", P, *c, float(np.round(rng.uniform(1, 5), 1))) for q, c in enumerate(pp)]
    pts += [(f"I-{q + 1}", I, *c, float(np.round(rng.uniform(0, 3), 1))) for q, c in enumerate(ii)]
    if len(pp) < n_p or len(ii) < n_i:
        note += f" Only {len(pp)} producers and {len(ii)} injectors fit into the oil zone with this design."
    return _table(s, grid, pts), note.strip()


def cyc(grid, m):
    return float(grid.yc[m].mean())


# ================================================================== case
class ProjectCase(Case):
    """A project in the form used by the simulator, the ensemble tools and the viewers."""

    def __init__(self, s: dict, key: str):
        self.key, self.s = key, s
        self.fs = FieldSpec.from_dict(s["geology"])
        self.grid = grid_of(s["geology"])
        self.fluid, self.rf, self.aq = fluid_of(s), RockFluid(**s["rock"]), Aquifer(**s["aquifer"])
        self.wells, self.messages = wells_of(s, self.grid)
        row = {w["name"]: w for w in reversed(s["wells"])}
        self.rows = [row[w.name] for w in self.wells]
        n = months(s["time"]["start"], s["time"]["hist_end"])
        lim = lambda k, f: float(np.median([w["bhp"] for w in self.rows if str(w["type"]).startswith(k)] or [f]))
        kinds = [w.kind for w in self.wells]
        self.cs = CaseSpec(key, start=str(s["time"]["start"]), n_hist=n, n_blind=int(min(s["control"].get("blind", 0), n // 2)), n_prod=kinds.count(P), n_inj=kinds.count(I),
                           bhp_prod=lim("P", 0.35 * self.fs.pi), bhp_inj=lim("I", 1.4 * self.fs.pi), seed=int(s["seed"]))
        self.times = np.arange(1, n + 1) * MONTH
        self.spread = 1.0
        self.obs, self._logs, self._ntg, self._rock = None, None, None, None
        # (first day, last day, day of conversion to injection) and planned rate per well
        self.sched = {w.name: (rel_day(s, r["start"]) if r["start"] else 0.0, rel_day(s, r.get("stop")), rel_day(s, r.get("convert")) if w.kind == P else np.inf)
                      for w, r in zip(self.wells, self.rows)}
        self.rates = {w.name: float(r["rate"]) for w, r in zip(self.wells, self.rows)}
        from dataclasses import replace
        t1 = n * MONTH
        self.fwells = [replace(w, kind=I if self.sched[w.name][2] <= t1 - 1 else w.kind) for w in self.wells]

    # ---- model
    def base_rock(self):
        if self._rock is None:
            self._rock = rock_of(self.s, self.grid)
        return self._rock

    truth_rock = base_rock                      # the well logs are read from the project's own model

    def model(self, params=None, wells=None, fluid=None, rf_over=None) -> Model:
        if params is not None:
            return super().model(params, wells, fluid, rf_over)
        return Model(self.grid, self.base_rock(), fluid or self.fluid, self.rf, wells or self.wells, aquifer=self.aq)

    def prior(self, seed) -> Params:
        rng = np.random.default_rng(70000 + seed)
        r = self.prior_rock(seed)
        n = lambda *a: self.spread * rng.standard_normal(*a)
        rf, aq = self.rf, self.aq
        d = dict(kvkh=np.log10(max(self.fs.kvkh, 1e-3)) + 0.22 * n(), sorw=rf.sorw + 0.03 * n(), krwe=rf.krwe + 0.05 * n(), nw=rf.nw + 0.3 * n(), now=rf.now + 0.25 * n(),
                 sorg=rf.sorg + 0.025 * n(), aqs=np.log10(max(aq.size, 1.0)) + 0.18 * n(), aqj=np.log10(max(aq.pi, 1.0)) + 0.2 * n())
        for q, (f, _) in enumerate(self.grid.fault_lines):
            d[f"f{q}"] = np.log10(np.clip(f.mult, 1e-4, 1)) + 0.45 * n()
        return Params(np.log(r.kx) + 0.22 * n(self.grid.nz)[self.grid.ijk[:, 2]], r.poro.copy(), clip_scalars(d))

    # ---- history
    def plan(self):
        """Monthly status (1 producer, -1 injector, 0 shut) and target rate of every well."""
        n, nw, v = self.cs.n_hist, len(self.wells), float(self.s["control"]["variability"])
        kind, q = np.zeros((n, nw), int), np.zeros((n, nw))
        mid = (np.arange(n) + 0.5) * MONTH
        for k, w in enumerate(self.wells):
            a, b, c = self.sched[w.name]
            rng = np.random.default_rng([self.cs.seed, k])
            on = (mid >= a) & (mid < b)
            kind[:, k] = np.where(on, np.where(mid >= c, I, w.kind), 0)
            q[:, k] = self.rates[w.name]
            if v > 0:                                   # choke changes about once a year and short shut-ins
                q[:, k] *= np.clip(np.repeat(rng.normal(1, v, n // 11 + 2), 11)[:n], 0.4, 1.8)
                act = np.nonzero(on)[0]
                if len(act) > 18:
                    for m in rng.choice(act[8:], size=int(rng.poisson(len(act) / 45 * min(v / 0.08, 2))), replace=True):
                        kind[m, k] = 0
        return kind, np.where(kind != 0, q, 0)

    def plan_control(self):
        kind, q = self.plan()
        c = self.s["control"]
        names = [w.name for w in self.wells]
        orat = c["prod"] == "oil"
        mem = {}

        def ctl(m, i, t, ctx):
            on = kind[i] < 0
            f = 1.0
            if c["inj"] == "vrr" and on.any():
                v = voidage(m, ctx, mem.get("w"))
                v = v if v is not None else float(q[i][kind[i] > 0].sum()) * 1.12
                f = float(c["vrr"]) * v / m.fp[2] / max(q[i][on].sum(), 1e-9)
            mem["w"] = ctx["wacc"].copy()
            for k, n in enumerate(names):
                r = self.rows[k]
                if kind[i, k] > 0:
                    m.set(n, kind=P, on=1, target=q[i, k], bhplim=r["bhp"], orat=orat)
                elif kind[i, k] < 0:
                    lim = r["bhp"] if self.wells[k].kind == I else self.cs.bhp_inj
                    m.set(n, kind=I, on=1, qw=q[i, k] * f, qg=0.0, qs=0.0, bhplim=lim, conc=dict(salt=INJ_SALT))
                else:
                    m.set(n, on=0)
        return ctl

    def history_control(self, liq, inj, on=None):
        """Recorded rates as well controls (used by the ensemble)."""
        cs, names = self.cs, [w.name for w in self.wells]

        def ctl(m, i, t, c):
            for q, n in enumerate(names):
                if liq[i, q] > 0.1:
                    m.set(n, kind=P, on=1, target=liq[i, q], bhplim=cs.bhp_prod, orat=0)
                elif inj[i, q] > 0.1:
                    m.set(n, kind=I, on=1, qw=inj[i, q], qg=0.0, qs=0.0, bhplim=cs.bhp_inj, conc=dict(salt=INJ_SALT))
                else:
                    m.set(n, on=0)
        return ctl

    def simulate(self, progress=None):
        m = self.model()
        yr = [self.times[i] for i in range(self.cs.n_hist) if (i + 1) % 12 == 0 or i == self.cs.n_hist - 1]
        r = m.run(self.times, self.plan_control(), name="History", snap_times=yr, keep=["p", "sw", "so", "sg"], progress=progress, layers=True)
        r.meta = dict(strategy=dict(name="History", name_en="History", group="history"), t0=float(self.times[-1]))
        return m, r

    def attach(self, r):
        """Observations of the wells for the ensemble tools: simulated controls plus the user's observation settings."""
        kp = r.kind > 0
        liq = np.where(kp, r.rate["qo"] + r.rate["qw"], 0)
        W = {v: np.stack([observe(well_series(r, v, q), self.s["obs"][v], v, q + 1) for q in range(len(r.wells))], 1) for v in ("wct", "gor", "bhp")}
        w = W["wct"] / 100
        self.obs = Observations(r.t, list(r.wells), liq, r.rate["wi"].copy(), np.where(kp, r.rate["qo"], 0), np.where(kp, r.rate["qw"], 0), w, W["gor"], W["bhp"],
                                dict(wct=0.025, gor=0.07, bhp=3.5))
        return self.obs


# ================================================================== series and observation points
def field_series(r, v):
    o = r.f("qo")
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"qo": lambda: o, "qw": lambda: r.f("qw"), "ql": lambda: o + r.f("qw"), "qg": lambda: (r.f("qg") + r.f("qs")) / 1e3, "wct": lambda: np.where(o > 0, 100 * r.wct, np.nan),
                "gor": lambda: np.where(o > 1e-6, (r.f("qg") + r.f("qs")) / o, np.nan), "pavg": lambda: r.pavg, "wi": lambda: r.f("wi"), "gi": lambda: (r.f("gi") + r.f("si")) / 1e3,
                "cumo": lambda: r.cum["qo"] / 1e6, "rf": lambda: 100 * r.rf}[v]()


def well_series(r, v, q):
    on = r.kind[:, q] > 0
    o, w, g = r.rate["qo"][:, q], r.rate["qw"][:, q], r.rate["qg"][:, q] + r.rate["qs"][:, q]
    with np.errstate(divide="ignore", invalid="ignore"):
        if v == "bhp":
            return np.where(r.kind[:, q] != 0, r.bhp[:, q], np.nan)
        if v == "wi":
            return np.where(r.kind[:, q] < 0, r.rate["wi"][:, q], np.nan)
        y = {"qo": o, "qw": w, "ql": o + w, "qg": g / 1e3, "wct": np.where(o + w > 0.05, 100 * w / (o + w), np.nan), "gor": np.where(o > 0.05, g / o, np.nan)}[v]
        return np.where(on, y, np.nan)


def observe(y, c, v, tag=0):
    """Observation points around a simulated curve: slowly varying mismatch (`dev`, %), scatter (`noise`, %) and a constant
    offset (`shift`, %), inside the chosen part of the history (`t0`-`t1`). Water cut: percentage points. nan = no point."""
    y = np.asarray(y, float)
    n = len(y)
    base = np.random.default_rng([int(c["seed"]), sum(map(ord, v)), tag])
    e, z = base.standard_normal(n), base.standard_normal(n)
    # smooth unit-variance deviation with a memory of about a year
    a = np.exp(-1 / 11.0)
    g = np.zeros(n); g[0] = e[0]
    for q in range(1, n):
        g[q] = a * g[q - 1] + np.sqrt(1 - a * a) * e[q]
    k = np.exp(-0.5 * (np.arange(-6, 7) / 2.5) ** 2)
    g = np.convolve(np.pad(g, 6, mode="edge"), k / k.sum(), "valid")
    x = np.arange(n) / max(n - 1, 1)
    win = 1 / (1 + np.exp(-(x - c["t0"]) / 0.012)) / (1 + np.exp((x - c["t1"]) / 0.012)) if (c["t0"] > 0 or c["t1"] < 1) else 1.0
    f = win * (c["dev"] / 100 * g + c["shift"] / 100) + c["noise"] / 100 * z
    if v == "wct":
        w = np.clip(y / 100, 0, 1)
        out = np.clip(y + 100 * f * np.clip(2 * np.sqrt(w * (1 - w)), 0.05, 1), 0, 100)
    elif v == "cumo":
        out = y * (1 + win * (c["dev"] / 100 * g * np.sqrt(x) + c["shift"] / 100) + c["noise"] / 100 * z)
    else:
        out = np.maximum(y * (1 + f), 0)
    ev = max(int(c["every"]), 1)
    keep = np.arange(n) % ev == (ev - 1) // 2 if ev > 1 else np.ones(n, bool)
    return np.where(keep & np.isfinite(y) & (np.abs(y) > 1e-9), out, np.nan)


def fit(y, o):
    """Fit statistics between a curve and points: normalised RMSE (%), R², number of points."""
    ok = np.isfinite(y) & np.isfinite(o)
    if ok.sum() < 3:
        return None
    a, b = np.asarray(y)[ok], np.asarray(o)[ok]
    rm = float(np.sqrt(np.mean((a - b) ** 2)))
    v = float(np.sum((b - b.mean()) ** 2))
    return dict(rmse=rm, nrmse=100 * rm / max(float(np.mean(np.abs(b))), 1e-9), r2=1 - float(np.sum((a - b) ** 2)) / v if v > 0 else np.nan, n=int(ok.sum()))


def grade(v, f):
    """Match quality in words."""
    if f is None:
        return "–"
    x = f["rmse"] / 100 * 100 if v == "wct" else f["nrmse"]
    lim = {"pavg": (1.5, 3.5, 7), "bhp": (3, 7, 14), "cumo": (1.5, 4, 8)}.get(v, (4, 9, 18))
    return "Excellent" if x < lim[0] else "Good" if x < lim[1] else "Fair" if x < lim[2] else "Poor"


def read_points(text, start, n) -> Dict[str, np.ndarray]:
    """Own observation table: a date column and any of the variable keys (qo, ql, qw, qg, wct, gor, pavg, wi, cumo) in metric units."""
    rows = list(csv.reader(io.StringIO("\n".join(l for l in text.splitlines() if l.strip() and not l.startswith("#"))), delimiter=";" if text.count(";") > text.count(",") else ","))
    if len(rows) < 2:
        raise ValueError("The file has no data rows.")
    hd = [h.strip().lower() for h in rows[0]]
    if "date" not in hd:
        raise ValueError("The first row must contain a column called “date”.")
    cols = {h: q for q, h in enumerate(hd) if h in FIELD_VARS}
    if not cols:
        raise ValueError("No known variable column. Use: " + ", ".join(FIELD_VARS))
    out = {h: np.full(n, np.nan) for h in cols}
    for r in rows[1:]:
        try:
            m = int((date(r[hd.index("date")].strip()) - date(start)).days / MONTH)
        except ValueError:
            raise ValueError(f"“{r[hd.index('date')]}” is not a date in the form YYYY-MM-DD.") from None
        if 0 <= m < n:
            for h, q in cols.items():
                if q < len(r) and r[q].strip():
                    out[h][m] = float(r[q].replace(",", "."))
    return out


# ================================================================== runs
def run_history(sl, s, progress=None):
    """Runs the history of a project and stores it. Forecasts and ensembles of an earlier model are moved to `old/`."""
    f = folder(sl)
    os.makedirs(f, exist_ok=True)
    c = ProjectCase(copy.deepcopy(s), key_of(sl))
    if not any(w.kind == P for w in c.wells):
        raise GeologyError("No producer can be completed in the oil zone.")
    m, r = c.simulate(progress)
    old = load(sl, "run.json")
    if old is not None and stamp(old) != stamp(s):
        shutil.rmtree(os.path.join(f, "old"), ignore_errors=True)
        for x in ("runs", "hm.npz", "stages.npz", "restart_hm.pkl", "history_hm.npz"):
            if os.path.exists(os.path.join(f, x)):
                os.makedirs(os.path.join(f, "old"), exist_ok=True)
                shutil.move(os.path.join(f, x), os.path.join(f, "old", x))
    store.save_result(os.path.join(f, "history.npz"), r)
    with open(os.path.join(f, "restart_base.pkl"), "wb") as h:
        h.write(m.save(_slim(m.last)))
    write_json(os.path.join(f, "run.json"), s)
    return c, m, r


def _slim(c):
    c = dict(c); c.pop("W", None); c.pop("mat", None)
    return c


def load_case(sl) -> ProjectCase:
    """Case of the last history run, with the observation settings of the edited project."""
    s = load(sl, "run.json")
    if s is None:
        raise FileNotFoundError("Run the history first.")
    cur = load(sl)
    if cur is not None:
        s["obs"], s["control"]["blind"] = cur["obs"], cur["control"]["blind"]
    c = ProjectCase(s, key_of(sl))
    c.attach(store.load_result(os.path.join(folder(sl), "history.npz")))
    return c


def matched(sl):
    """Best member of the history match (None when no match was made)."""
    from . import hm
    H = hm.load_hm(key_of(sl))
    return None if H is None or len(H["J"]) < 2 else H["post"][hm.best_member(H)]


def use_matched(sl):
    """History of the best matched model: result and restart image."""
    c, prm = load_case(sl), matched(sl)
    yr = [c.times[i] for i in range(c.cs.n_hist) if (i + 1) % 12 == 0 or i == c.cs.n_hist - 1]
    m, r = c.run_history(prm, name="Matched model", snap_times=yr, keep=["p", "sw", "so", "sg"], layers=True)
    r.meta = dict(strategy=dict(name="Matched model", name_en="Matched model", group="history"), t0=float(c.times[-1]))
    store.save_result(os.path.join(folder(sl), "history_hm.npz"), r)
    with open(os.path.join(folder(sl), "restart_hm.pkl"), "wb") as h:
        h.write(m.save(_slim(m.last)))
    return r


def run_scenario(sl, d: dict, model="base", progress=None):
    """One forecast; `model`: base (project model) or hm (best history-matched model)."""
    c = load_case(sl)
    with open(os.path.join(folder(sl), f"restart_{model}.pkl"), "rb") as h:
        rb = h.read()
    st = Strategy.from_dict(d)
    if model == "hm":
        st.name = st.name_en = st.name_en + " · matched"
    r = run_strategy(c, matched(sl) if model == "hm" else None, st, restart=rb, progress=progress)
    r.meta["model"] = model
    fn = os.path.join(folder(sl), "runs", store.slug(st.name_en) + ".npz")
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    store.save_result(fn, r)
    return r


def _job(sl, d, model):
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    try:
        run_scenario(sl, d, model)
        return None
    except Exception as e:                               # the message is shown beside the scenario
        return f"{type(e).__name__}: {e}"


def run_many(sl, L: List[dict], model="base", progress=None, workers=None):
    """Several forecasts in parallel. Returns {name: error or None}."""
    out = {}
    if len(L) == 1:
        cb = (lambda f, i: progress(f, L[0]["name_en"])) if progress else None
        run_scenario(sl, L[0], model, cb)
        return {L[0]["name_en"]: None}
    with ProcessPoolExecutor(min(workers or max((os.cpu_count() or 2) - 0, 1), len(L), 6), mp_context=mp.get_context("spawn")) as ex:
        fut = {ex.submit(_job, sl, d, model): d["name_en"] for d in L}
        for n, f in enumerate(as_completed(fut)):
            out[fut[f]] = f.result()
            if progress:
                progress((n + 1) / len(L), fut[f])
    return out


# ================================================================== forecast scenarios
SCENARIOS = {     # key: (name, group, text, parameters)
    "depletion": ("Depletion drive", "Natural drive", "No injection: rock and fluid expansion, solution gas, gas cap and aquifer only", dict(pattern="none")),
    "water": ("Waterflood", "Waterflood", "Sea water at the chosen voidage replacement ratio", dict()),
    "cyclic": ("Cyclic waterflood", "Waterflood", "Injection switched on and off to use capillary and elastic cross-flow", dict(cyclic=3)),
    "flowdir": ("Flow-direction change", "Waterflood", "Two injector groups alternate and move the stagnant zones", dict(flowdir=6)),
    "smart": ("Zonal (smart) waterflood", "Waterflood", "Watered-out intervals are closed and water is steered to the remaining oil", dict(smart=True)),
    "gel": ("Gel profile control", "Waterflood", "Thief layers around the injectors are partly blocked", dict(gel=True)),
    "lowsal": ("Low-salinity water", "Chemical EOR", "Wettability change lowers the residual oil", dict(method="lowsal", salt=1.0)),
    "polymer": ("Polymer flood", "Chemical EOR", "Viscous water improves the mobility ratio", dict(method="polymer", c_poly=1.2, slug=72)),
    "surfactant": ("Surfactant flood", "Chemical EOR", "Ultra-low interfacial tension mobilises residual oil", dict(method="surfactant", c_surf=5.0, slug=48)),
    "sp": ("Surfactant–polymer (SP)", "Chemical EOR", "Low tension with mobility control", dict(method="sp", c_surf=5.0, c_poly=1.2, slug=48, chase=36)),
    "asp": ("Alkaline–surfactant–polymer (ASP)", "Chemical EOR", "Alkali lowers surfactant loss and tension", dict(method="asp", c_surf=3.0, c_poly=1.2, c_alk=10.0, slug=48, chase=36)),
    "wag_co2": ("CO₂ WAG", "Water–gas EOR", "Water alternating with CO₂", dict(method="wag", wag_gas="co2", wag_cycle=6, wag_ratio=1.0)),
    "wag_hc": ("Hydrocarbon WAG", "Water–gas EOR", "Water alternating with hydrocarbon gas", dict(method="wag", wag_gas="hc", wag_cycle=6, wag_ratio=1.0)),
    "wag_taper": ("Tapered CO₂ WAG", "Water–gas EOR", "The water share grows every year", dict(method="wag", wag_gas="co2", wag_cycle=6, taper=0.25)),
    "wag_ls": ("Low-salinity CO₂ WAG", "Water–gas EOR", "Low-salinity water in the WAG cycle", dict(method="wag", wag_gas="co2", wag_water="lowsal", salt=1.0)),
    "wag_poly": ("Polymer-assisted WAG", "Water–gas EOR", "Polymer solution in the WAG cycle", dict(method="wag", wag_gas="co2", wag_water="polymer", c_poly=1.0)),
    "wgm": ("WGM: water–gas mixture (SWAG)", "Water–gas EOR", "Water and gas injected together", dict(method="swag", wag_gas="co2", wag_ratio=1.0)),
    "fawag": ("Foam-assisted WAG", "Water–gas EOR", "Surfactant in the water makes foam that slows the gas", dict(method="fawag", wag_gas="co2", c_surf=3.0)),
    "co2": ("Continuous CO₂", "Gas EOR", "Miscible or immiscible, depending on pressure and MMP", dict(method="solvent", solvent="co2")),
    "hc": ("Hydrocarbon gas injection", "Gas EOR", "Produced or imported gas", dict(method="gas")),
    "n2": ("Nitrogen injection", "Gas EOR", "Pressure support, usually immiscible", dict(method="solvent", solvent="n2")),
    "ch4": ("Lean gas (methane)", "Gas EOR", "Dry gas injected as a separate solvent", dict(method="solvent", solvent="ch4")),
    "hotwater": ("Hot-water flood", "Thermal EOR", "Heat lowers the oil viscosity", dict(method="hotwater", t_inj=130.0, slug=240)),
}


def scenario(s, key) -> dict:
    """Default parameters of a drive mechanism, scaled to the wells of the project."""
    from dataclasses import asdict
    n, grp, _, par = SCENARIOS[key]
    med = lambda k, f: float(np.median([w["rate"] for w in s["wells"] if str(w["type"]).startswith(k)] or [f]))
    d = s["design"]
    qi = med("I", d["q_inj"] or 400)
    inj = any(str(w["type"]).startswith("I") for w in s["wells"])
    a = asdict(Strategy(n, n, "wf" if grp in ("Waterflood", "Natural drive") else "eor", years=max(1, int(round(months(s["time"]["hist_end"], s["time"]["pred_end"]) / 12)))))
    a.update(q_new=round(0.8 * med("P", d["q_liq"]), -1) or 20.0, max_inj=max(round(2.1 * qi, -1), 100.0), spacing=400.0 if s["geology"]["dx"] > 85 else 320.0)
    if not inj and key != "depletion":
        a["pattern"] = "fivespot"
    if key == "hotwater" and s["geology"]["temp"] > 100:
        a["t_inj"] = 160.0
    a.update(par)
    a["key"] = key
    return a

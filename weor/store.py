"""store.py - compact storage of forecast results (npz)."""
from __future__ import annotations

import hashlib
import json
import os
import re

import numpy as np

from .case import DATA
from .model import Result


def run_dir(key):
    return os.path.join(DATA, key, "runs")


def slug(name):
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return s or "run_" + hashlib.sha1(name.encode()).hexdigest()[:8]


def save_result(fn, r: Result, years=None):
    d = dict(t=r.t, kind=r.kind.astype(np.int8), bhp=r.bhp.astype(np.float32), pavg=r.pavg, chem=r.chem, wchem=r.wchem.astype(np.float32), stoiip=r.stoiip,
             flux=r.flux.astype(np.float32))
    for k, v in r.rate.items():
        d["r_" + k] = v.astype(np.float32)
    for k, v in r.cum.items():
        d["c_" + k] = v
    st = np.array(r.snap_t)
    pick = np.arange(len(st)) if years is None or not len(st) else [int(np.argmin(abs(st - (r.meta["t0"] + y * 365.25)))) for y in years]
    d["snap_t"] = st[pick] if len(st) else st
    for k, v in r.snaps.items():
        if k in ("ss", "cp", "cs") and np.abs(v).max() < 1e-6:
            continue
        if k == "T" and np.ptp(v) < 0.5:
            continue
        d["s_" + k] = v[pick].astype(np.float16)
    d["meta"] = json.dumps(dict(name=r.name, wells=r.wells, stats=r.stats, meta=r.meta), default=float, ensure_ascii=False)
    np.savez_compressed(fn, **d)


def load_result(fn) -> Result:
    with np.load(fn) as z:
        d = {k: z[k] for k in z.files}
    m = json.loads(str(d["meta"]))
    pre = lambda p: {k[2:]: v for k, v in d.items() if k.startswith(p)}
    rate = {k: v.astype(float) for k, v in pre("r_").items()}
    return Result(m["name"], d["t"], m["wells"], d["kind"], rate, d["bhp"].astype(float), pre("c_"), d["pavg"], d["chem"], d["wchem"], float(d["stoiip"]),
                  {k: v.astype(np.float32) for k, v in pre("s_").items()}, list(d["snap_t"]), None, d["flux"].astype(float), m["stats"], m["meta"])


def list_runs(key):
    p = run_dir(key)
    if not os.path.isdir(p):
        return {}
    out = {}
    for f in sorted(os.listdir(p)):
        if f.endswith(".npz"):
            out[f[:-4]] = os.path.join(p, f)
    return out

"""
screening.py - EOR screening against published criteria (Taber, Martin & Seright, SPE Res Eng, Aug 1997).

Each criterion is (minimum, maximum, average of the successful projects).
The score is a transparent rule, not a regression: 1 inside the published range, decreasing linearly
outside of it (zero at 40 % beyond the limit); the method score is the geometric mean.
"""
from __future__ import annotations

import numpy as np

FT = 0.3048
_f = lambda t: (t - 32) / 1.8

METHODS = [
    dict(k="n2", az="Nitrogen and flue gas", en="Nitrogen and flue gas", api=(35, None, 48), mu=(None, 0.4, 0.2), so=(40, None, 75), perm=None,
         depth=(6000 * FT, None, None), temp=None),
    dict(k="hc", az="Hydrocarbon gas", en="Hydrocarbon gas", api=(23, None, 41), mu=(None, 3, 0.5), so=(30, None, 80), perm=None,
         depth=(4000 * FT, None, None), temp=None),
    dict(k="co2", az="CO₂ (miscible)", en="CO₂ (miscible)", api=(22, None, 36), mu=(None, 10, 1.5), so=(20, None, 55), perm=None,
         depth=(2500 * FT, None, None), temp=None),
    dict(k="imm", az="Immiscible gases", en="Immiscible gases", api=(12, None, None), mu=(None, 600, None), so=(35, None, 70), perm=None,
         depth=(1800 * FT, None, None), temp=None),
    dict(k="asp", az="Micellar/polymer, ASP, alkaline", en="Micellar/polymer, ASP, alkaline", api=(20, None, 35), mu=(None, 35, 13),
         so=(35, None, 53), perm=(10, None, 450), depth=(None, 9000 * FT, 3250 * FT), temp=(None, _f(200), _f(80))),
    dict(k="poly", az="Polymer flooding", en="Polymer flooding", api=(15, None, None), mu=(None, 150, None), so=(50, None, 80),
         perm=(10, None, 800), depth=(None, 9000 * FT, None), temp=(None, _f(200), _f(140))),
    dict(k="comb", az="In-situ combustion", en="In-situ combustion", api=(10, None, 16), mu=(None, 5000, 1200), so=(50, None, 72),
         perm=(50, None, None), depth=(None, 11500 * FT, 3500 * FT), temp=(_f(100), None, _f(135))),
    dict(k="steam", az="Steam", en="Steam", api=(8, None, 13.5), mu=(None, 200000, 4700), so=(40, None, 66), perm=(200, None, 2540),
         depth=(None, 4500 * FT, 1500 * FT), temp=None),
]
PROPS = ["api", "mu", "so", "perm", "depth", "temp"]


def score_one(v, c):
    if c is None:
        return np.nan
    lo, hi, _ = c
    if lo is not None and v < lo:
        return float(max(0.0, 1 - (lo - v) / (0.4 * abs(lo))))
    if hi is not None and v > hi:
        return float(max(0.0, 1 - (v - hi) / (0.4 * abs(hi)))) if hi < 1000 else float(max(0.0, 1 - (v - hi) / (0.4 * hi)))
    return 1.0


def screen(api, mu, so, perm, depth, temp):
    v = dict(api=api, mu=mu, so=so, perm=perm, depth=depth, temp=temp)
    out = []
    for m in METHODS:
        s = {p: score_one(v[p], m[p]) for p in PROPS}
        a = np.array([x for x in s.values() if np.isfinite(x)])
        out.append(dict(k=m["k"], az=m["en"], en=m["en"], score=float(np.exp(np.mean(np.log(np.maximum(a, 1e-3))))) * 100, detail=s,
                        crit={p: m[p] for p in PROPS}, fail=[p for p in PROPS if np.isfinite(s[p]) and s[p] < 1]))
    return sorted(out, key=lambda d: -d["score"])

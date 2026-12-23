"""
opm_check.py - repeats the cross-check with OPM Flow (Linux:  pip install opm-simulators opm).

    python tools/opm_check.py            # runs both simulators and writes data/opm_check.npz
"""
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
KEYS = ("FOPT", "FWPT", "FGPT", "FPR")
OPM_PY = os.environ.get("OPM_PYTHON", sys.executable)
RUN = """
import sys, numpy as np
from opm.simulators import BlackOilSimulator as B
B("C.DATA", args=["--output-dir=.", "--threads-per-process=1"]).run()
from opm.io.ecl import ESmry
s = ESmry("C.SMSPEC")
np.savez("opm.npz", t=s["TIME"], **{k: s[k] for k in %r})
""" % (KEYS,)


def case(mode, work):
    from weor.export_deck import deck
    from weor.fluids import Fluid, RockFluid
    from weor.geology import Grid, make_rock, preset
    from weor.model import I, P, Aquifer, Model, WellDef
    s = preset("anticline"); g = Grid(s); r = make_rock(g, 1, True)
    ws = [WellDef(f"P{n}", [(i, j, k) for k in range(g.nz) if g.idx[i, j, k] >= 0 and g.depth[i, j, k] < s.owc - 3], P)
          for n, (i, j) in enumerate([(20, 15), (26, 16), (32, 17), (9, 15), (41, 16), (26, 11), (22, 20)])]
    ws += [WellDef(f"I{n}", [(i, j, k) for k in range(g.nz) if g.idx[i, j, k] >= 0], I) for n, (i, j) in enumerate([(26, 6), (15, 8), (34, 24), (20, 23)])]
    m = Model(g, r, Fluid(visc_mult=1.45), RockFluid(land=0), ws, aquifer=Aquifer(5, 10) if mode == "dep" else Aquifer())
    T = np.arange(1, 97) * 30.4375
    sched = []
    for q in range(len(T)):
        on = T[q] - 30.4375 > 730 and mode != "dep"; d = {}
        for w in ws:
            if w.kind == P:
                d[w.name] = dict(on=1, kind=P, target=300., bhplim=90. if mode == "dep" else 120.)
            else:
                c = dict(on=int(on), kind=I, qw=450., qg=0., bhplim=400., conc=dict(salt=35))
                if mode == "wag" and on and (q // 6) % 2 == 1:
                    c.update(qw=0., qg=90000.)
                d[w.name] = c
        sched.append(d)
    res = m.run(T, lambda m_, i, t, c: [m_.set(n, **k) for n, k in sched[i].items()])
    d = os.path.join(work, mode); os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "C.DATA"), "w").write(deck(m, "cross-check", "1 'JAN' 2012", sched, list(np.diff(np.r_[0, T]))))
    open(os.path.join(d, "run.py"), "w").write(RUN)
    subprocess.run([OPM_PY, "run.py"], cwd=d, check=True, stdout=subprocess.DEVNULL)
    with np.load(os.path.join(d, "opm.npz")) as z:
        o = {k: np.interp(T, z["t"], z[k]) for k in KEYS}
    mine = dict(FOPT=res.cum["qo"], FWPT=res.cum["qw"], FGPT=res.cum["qg"], FPR=res.pavg)
    return {f"{mode}_t": T, **{f"{mode}_opm_{k}": o[k] for k in KEYS}, **{f"{mode}_{k}": mine[k] for k in KEYS}, "ncell": g.n}


if __name__ == "__main__":
    import tempfile
    out = {}
    with tempfile.TemporaryDirectory() as w:
        for md in ("wf", "wag", "dep"):
            out.update(case(md, w))
            print(md, {k: f"{100 * (out[f'{md}_{k}'][-1] / out[f'{md}_opm_{k}'][-1] - 1):+.2f}%" for k in KEYS})
    np.savez_compressed(os.path.join(ROOT, "data", "opm_check.npz"), **out)

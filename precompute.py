"""
precompute.py - runs the shipped studies of one field (every number shown in the app comes from here or from a live run).

    python precompute.py anticline [--part library|reference|ensemble|studies|all]
"""
import argparse
import multiprocessing as mp
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np

from weor import hm, optimize as O, store
from weor.case import DATA
from weor.economics import Econ
from weor.strategies import Strategy, library

YEARS = [1, 3, 5, 8, 11, 14, 17, 20]
ENS = ["Base: current waterflood", "Five-spot", "Zonal smart injection", "Horizontal infill (4)", "Low-salinity water", "Polymer flood",
       "Surfactant-polymer", "CO₂ WAG", "Foam-assisted WAG", "Five-spot + polymer"]


def _lib(a):
    key, member, sd, fn = a
    r = O.simulate(key, member, Strategy.from_dict(sd), snaps=True)
    store.save_result(fn, r, YEARS)
    return r.name, r.stats


def main():
    a = argparse.ArgumentParser()
    a.add_argument("key"); a.add_argument("--part", default="all"); a.add_argument("--workers", type=int, default=None); a.add_argument("--nens", type=int, default=20)
    a.add_argument("--names", default="")
    a = a.parse_args()
    w = a.workers or min(os.cpu_count(), 8)
    key, t0 = a.key, time.time()
    H = hm.load_hm(key)
    best = hm.best_member(H)
    L = library(key)
    if a.names:
        L = [s for s in L if s.name_en in a.names.split("|")]
    say = lambda *x: print(round(time.time() - t0), *x, flush=True)
    d = store.run_dir(key); os.makedirs(d, exist_ok=True)
    econ = Econ()
    if a.part in ("library", "all"):
        O.get_restart(key, best)
        jobs = [(key, best, asdict(s), os.path.join(d, store.slug(f"{i:02d} {s.name_en}") + ".npz")) for i, s in enumerate(library(key)) if s in L]
        with ProcessPoolExecutor(w, mp_context=mp.get_context("spawn")) as ex:
            for n, st in ex.map(_lib, jobs):
                say(n, st["steps"], st["rejects"], round(st["voldiff"], 4), f"{max(st['mb']):.1e}")
    if a.part in ("reference", "all"):           # the same plans carried out in the reference reservoir
        R = O.batch(key, [(-1, s) for s in L], econ, w, plan=best)
        with open(os.path.join(DATA, key, "reference_forecast.pkl"), "wb") as f:
            pickle.dump({s.name_en: r for s, r in zip(L, R)}, f)
        say("reference", [r.get("error") for r in R if "error" in r])
    if a.part in ("ensemble", "all"):
        J = H["J"][-1][:len(H["post"])]
        mem = sorted(np.linspace(0, len(J) - 1, a.nens).astype(int).tolist())       # systematic sample, not the best ones
        S = [s for s in library(key) if s.name_en in ENS]
        jobs = [(m, s) for s in S for m in mem]
        R = O.batch(key, jobs, econ, w, plan=best, progress=lambda f: say("ens", round(f, 3)) if int(f * 200) % 20 == 0 else None)
        out = {s.name_en: R[i * len(mem):(i + 1) * len(mem)] for i, s in enumerate(S)}
        with open(os.path.join(DATA, key, "ensemble_forecast.pkl"), "wb") as f:
            pickle.dump(dict(members=mem, runs=out), f)
        say("ensemble", sum("error" in r for r in R))
    if a.part in ("studies", "all"):
        part = os.path.join(DATA, key, "studies_part.pkl")          # finished studies are kept, so an interrupted run resumes
        st = pickle.load(open(part, "rb")) if os.path.exists(part) else {}

        def keep(name, make):
            if name not in st:
                st[name] = make()
                with open(part, "wb") as f:
                    pickle.dump(st, f)
        by = {s.name_en: s for s in library(key)}
        inj = [w_.name for w_ in hm.get_case(key).wells if w_.kind < 0]
        prod = [w_.name for w_ in hm.get_case(key).wells if w_.kind > 0]
        r1 = {"vrr": (0.6, 1.3), "liq_factor": (0.8, 1.8), **{f"w:{n}": (0.0, 2.0) for n in inj}}
        keep("waterflood", lambda: O.study(key, best, by["Base: current waterflood"], r1, 40, 4, 8, "NPV", econ, workers=w))
        say("study waterflood", st["waterflood"]["best"], st["waterflood"]["y"].max())
        r2 = {"wag_ratio": (0.5, 3.0), "wag_cycle": (2, 18), "taper": (0.0, 0.4), "vrr": (0.8, 1.2), "gas_stop": (36, 240)}
        keep("wag", lambda: O.study(key, best, by["CO₂ WAG"], r2, 28, 2, 8, "NPV", econ, workers=w))
        say("study wag", st["wag"]["best"], st["wag"]["y"].max())
        r3 = {"c_poly": (0.3, 2.5), "slug": (12, 144), "delay": (0, 60), "liq_factor": (0.8, 1.6)}
        keep("polymer", lambda: O.study(key, best, by["Polymer flood"], r3, 24, 2, 8, "NPV", econ, workers=w))
        say("study polymer", st["polymer"]["best"], st["polymer"]["y"].max())
        r4 = {"vrr": (0.6, 1.3), **{f"w:{n}": (0.0, 2.0) for n in inj}, **{f"p:{n}": (0.4, 1.8) for n in prod}}
        J = H["J"][-1][:len(H["post"])]
        mem = np.linspace(0, len(J) - 1, 8).astype(int).tolist()
        ck = os.path.join(DATA, key, "enopt_part.pkl")
        keep("enopt", lambda: O.enopt(key, mem, by["Base: current waterflood"], r4, iters=8 if key == "anticline" else 5, ne=32 if key == "anticline" else 24, econ=econ, workers=w, log=say, checkpoint=ck))
        with open(os.path.join(DATA, key, "studies.pkl"), "wb") as f:
            pickle.dump(st, f)
        for f in (part, ck):
            if os.path.exists(f):
                os.remove(f)
        say("studies done")


if __name__ == "__main__":
    main()

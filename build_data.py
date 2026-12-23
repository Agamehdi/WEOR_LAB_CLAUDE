"""
build_data.py - regenerates the shipped study data (reference field, observations, ES-MDA calibration).

    python build_data.py anticline --ne 100
"""
import argparse
import os
import time

import numpy as np

from weor import hm
from weor.case import Case, DATA


def build_reference(key):
    os.makedirs(os.path.join(DATA, key), exist_ok=True)
    c = Case(key)
    m, r = c.run_truth(snap_times=[c.times[i] for i in range(11, c.cs.n_hist, 12)], keep=["p", "sw", "so", "sg"])
    c.obs = c.make_observations(r)
    c.obs.save(os.path.join(DATA, key, "obs.npz"))
    np.savez_compressed(os.path.join(DATA, key, "reference.npz"), so=r.snaps["so"].astype(np.float16), sw=r.snaps["sw"].astype(np.float16),
                        p=r.snaps["p"].astype(np.float32), t=np.array(r.snap_t), qo=r.f("qo"), qw=r.f("qw"), qg=r.f("qg"), pavg=r.pavg,
                        cumo=r.cum["qo"], stoiip=r.stoiip)
    return c


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("key"); a.add_argument("--ne", type=int, default=100); a.add_argument("--na", type=int, default=4)
    a.add_argument("--workers", type=int, default=None)
    a = a.parse_args()
    t = time.time()
    build_reference(a.key)
    print("reference", round(time.time() - t))
    stages = {}
    H = hm.esmda(a.key, ne=a.ne, na=a.na, workers=a.workers, log=lambda s: print(round(time.time() - t), s, flush=True),
                 on_iter=lambda it, sims, J: stages.update({it: sims}) if 0 < it < a.na else None)
    hm.save_hm(a.key, H)
    hm.save_stages(a.key, stages)
    print("done", round(time.time() - t))

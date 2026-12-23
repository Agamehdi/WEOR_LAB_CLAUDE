"""
export_deck.py - writes a model and its schedule as an Eclipse-format black-oil deck, so that every
case can be repeated in an independent simulator (OPM Flow, tNavigator, Eclipse, ...).

Covers water and hydrocarbon-gas injection (depletion, waterflood, WAG). Chemical, solvent and
thermal processes are not written: their formulations differ between simulators.
"""
from __future__ import annotations

import io
from typing import List

import numpy as np

from .fluids import DP_TAB, oil_props
from .model import Model, I, P


def _fmt(v, per=8, f="%.6g"):
    v = np.asarray(v).ravel(order="F")
    out = io.StringIO()
    vals = [f % x for x in v]
    # run-length compression keeps the file small
    i, line = 0, []
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        line.append(f"{j - i + 1}*{vals[i]}" if j > i else vals[i])
        if len(line) >= per:
            out.write(" ".join(line) + "\n")
            line = []
        i = j + 1
    out.write(" ".join(line) + " /\n")
    return out.getvalue()


def grid_section(m: Model) -> str:
    g, r = m.grid, m.rock
    nx, ny, nz = g.nx, g.ny, g.nz
    zmin, zmax = g.zc.min() - 10, g.zc.max() + 10
    coord = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            coord.append("%.3f %.3f %.3f %.3f %.3f %.3f" % (g.X[i, j], g.Y[i, j], zmin, g.X[i, j], g.Y[i, j], zmax))
    zc = np.zeros((2 * nx, 2 * ny, 2 * nz))
    for a in (0, 1):
        for b in (0, 1):
            zc[a::2, b::2, 0::2] = g.zc[:, :, :-1, a, b]
            zc[a::2, b::2, 1::2] = g.zc[:, :, 1:, a, b]
    s = ["GRID\n\nINIT\n", "COORD\n" + "\n".join(coord) + " /\n", "ZCORN\n" + _fmt(zc, f="%.4f"),
         "ACTNUM\n" + _fmt(g.active.astype(int), 24, "%d")]
    for k, v in (("PORO", r.poro * m.pv_mult), ("NTG", r.ntg), ("PERMX", r.kx), ("PERMY", r.ky), ("PERMZ", r.kz)):
        s.append(k + "\n" + _fmt(g.full(v, 0.0)))
    if g.fault_lines:
        s.append("FAULTS")
        for f, nd in g.fault_lines:
            if f.axis == "x":
                s.append(f"'{f.name}' {nd} {nd} 1 {ny} 1 {nz} 'I' /")
            else:
                s.append(f"'{f.name}' 1 {nx} {nd} {nd} 1 {nz} 'J' /")
        s.append("/\n\nMULTFLT")
        for (f, _), mu in zip(g.fault_lines, m.fault_mult):
            s.append(f"'{f.name}' {mu:.5g} /")
        s.append("/\n")
    return "\n".join(s)


def props_section(m: Model) -> str:
    fp, tab, rp = m.fp, m.tab, m.rf
    ax = np.arange(len(tab)) * DP_TAB
    s = ["PROPS\n", f"DENSITY\n{fp[8]:.3f} {fp[9]:.3f} {fp[10]:.5f} /\n",
         f"ROCK\n{fp[5]:.3f} {fp[6]:.4e} /\n",
         f"PVTW\n{fp[5]:.3f} {fp[2]:.5f} {fp[3]:.4e} {fp[4]:.5f} 0 /\n", "PVDG"]
    for p in list(range(10, 100, 10)) + list(range(100, 620, 20)):
        s.append(f"{p} {np.interp(p, ax, tab[:, 3]):.6g} {np.interp(p, ax, tab[:, 4]):.6g}")
    s.append("/\n\nPVTO")
    pbs = [5] + list(range(10, 60, 10)) + list(range(60, 420, 10)) + [440, 480, 520, 580]
    for pb in pbs:
        rs = np.interp(pb, ax, tab[:, 0])
        rows = []
        for p in [pb] + [q for q in (pb + 25, pb + 60, pb + 120, pb + 220, pb + 400)]:
            bo, mu = oil_props(tab, fp, rs, p)
            rows.append(f"{p} {bo:.6g} {mu:.6g}")
        s.append(f"{rs:.6g} " + "\n   ".join(rows) + " /")
    s.append("/\n\nSWOF")
    sw = np.unique(np.concatenate([np.linspace(rp.swc, 1 - rp.sorw, 41), np.linspace(1 - rp.sorw, 1, 8)]))
    for x in sw:
        e = (x - rp.swc) / (1 - rp.swc - rp.sorw)
        krw = rp.krwe * min(e, 1) ** rp.nw if x <= 1 - rp.sorw + 1e-12 else rp.krwe + (1 - rp.krwe) * (x - 1 + rp.sorw) / rp.sorw
        krow = rp.kroe * max(1 - x - rp.sorw, 0) ** rp.now / (1 - rp.swc - rp.sorw) ** rp.now
        se = min(max((x - rp.swc) / (1 - rp.swc), 0.02), 1)
        s.append(f"{x:.6f} {krw:.6g} {krow:.6g} {rp.pc_entry * (se ** -0.5 - 1):.6g}")
    s.append("/\n\nSGOF")
    smax = 1 - rp.swc - rp.sorg
    sg = np.unique(np.concatenate([[0], np.linspace(rp.sgc, smax, 41), [1 - rp.swc]]))
    for x in sg:
        krg = 0 if x <= rp.sgc else (rp.krge * ((x - rp.sgc) / (smax - rp.sgc)) ** rp.ng if x <= smax + 1e-12 else 1.0)
        so = 1 - rp.swc - x
        krog = rp.kroe * max((so - rp.sorg) / (1 - rp.swc - rp.sorg), 0) ** rp.nog
        s.append(f"{x:.6f} {krg:.6g} {krog:.6g} 0")
    s.append("/\n")
    g = m.grid
    s.append("SCALECRS\n YES /\n")
    s.append("SWL\n" + _fmt(g.full(m.swc, rp.swc), f="%.5f"))
    s.append("SWCR\n" + _fmt(g.full(m.swc, rp.swc), f="%.5f"))
    s.append("SGU\n" + _fmt(1 - g.full(m.swc, rp.swc), f="%.5f"))
    return "\n".join(s)


def solution_section(m: Model) -> str:
    g = m.grid
    rs = np.where(m.N0[:, 1] > 0, np.minimum(m.N0[:, 2] / np.maximum(m.N0[:, 1], 1e-9), m.rsi), m.rsi)
    s = ["SOLUTION\n", "PRESSURE\n" + _fmt(g.full(m.p0, 200.0), f="%.4f"), "SWAT\n" + _fmt(g.full(m.sw0, 1.0), f="%.6f"),
         "SGAS\n" + _fmt(g.full(m.sg0, 0.0), f="%.6f"), "RS\n" + _fmt(g.full(rs, m.rsi), f="%.4f")]
    a = m.aq
    if a.J > 0 and len(a.cell):
        V0 = a.Wei * 1.0 / (a.ct * a.pa0)
        s.append(f"AQUFETP\n1 {a.depth:.2f} {a.pa0:.3f} {V0:.6g} {a.ct:.5e} {a.J:.5g} 1 /\n/\n\nAQUANCON")
        ijk = g.ijk
        act = np.pad(g.active, ((1, 1), (1, 1), (0, 0)))
        for q, c in enumerate(a.cell):
            i, j, k = ijk[c]
            face = ("I-" if not act[i, j + 1, k] else "I+" if not act[i + 2, j + 1, k] else
                    "J-" if not act[i + 1, j, k] else "J+")
            s.append(f"1 {i+1} {i+1} {j+1} {j+1} {k+1} {k+1} '{face}' {a.alpha[q]:.6e} 1 /")
        s.append("/\n")
    return "\n".join(s)


def deck(m: Model, title: str, start: str, schedule: List[dict], tsteps: List[float], summary=True) -> str:
    """schedule: one dict per report period, {well: control dict as passed to Model.set}."""
    g = m.grid
    ncon = max(len(w.cells) for w in m.wells)
    head = f"""-- Exported by WEOR Lab. SYNTHETIC reservoir model - not measured field data.
RUNSPEC
TITLE
 {title}

DIMENS
 {g.nx} {g.ny} {g.nz} /
OIL
GAS
WATER
DISGAS
METRIC
START
 {start} /
ENDSCALE
 /
EQLDIMS
 1 /
TABDIMS
 1 1 80 80 /
WELLDIMS
 {len(m.wells) + 1} {ncon + 1} 3 {len(m.wells) + 1} /
FAULTDIM
 200 /
AQUDIMS
 0 0 0 0 1 {len(m.aq.cell) + 1} /
UNIFOUT

"""
    s = [head, grid_section(m), props_section(m), solution_section(m)]
    if summary:
        s.append("SUMMARY\nFOPR\nFWPR\nFGPR\nFWIR\nFGIR\nFOPT\nFWPT\nFGPT\nFWIT\nFPR\nFWCT\nFGOR\n"
                 "WBHP\n/\nWOPR\n/\nWWPR\n/\nWGPR\n/\nWWIR\n/\n")
    s.append("SCHEDULE\n\nRPTRST\n BASIC=2 /\n\nWELSPECS")
    for w in m.wells:
        i, j = w.ij
        d = g.depth[w.cells[0]]
        s.append(f"'{w.name}' 'G' {i+1} {j+1} {d:.2f} '{'OIL' if w.kind == P else 'WATER'}' /")
    s.append("/\n\nCOMPDAT")
    for w in m.wells:
        for (i, j, k) in w.cells:
            if g.idx[i, j, k] >= 0:
                s.append(f"'{w.name}' {i+1} {j+1} {k+1} {k+1} 'OPEN' 2* {2*w.rw:.4f} 1* {w.skin:.3f} 1* "
                         f"'{w.direction.upper()}' /")
    s.append("/\n")
    prev = {}
    for ctl, dt in zip(schedule, tsteps):
        pr, ij, sh = [], [], []
        for n, c in ctl.items():
            if prev.get(n) == c:
                continue
            prev[n] = dict(c)
            if not c.get("on", 1):
                sh.append(f"'{n}' 'SHUT' /")
            elif c["kind"] == P:
                if c.get("orat"):
                    pr.append(f"'{n}' 'OPEN' 'ORAT' {c['target']:.3f} 4* {c['bhplim']:.2f} /")
                else:
                    pr.append(f"'{n}' 'OPEN' 'LRAT' 3* {c['target']:.3f} 1* {c['bhplim']:.2f} /")
            else:
                gas = c.get("qg", 0) > 0
                q = c["qg"] if gas else c.get("qw", 0)
                ij.append(f"'{n}' '{'GAS' if gas else 'WATER'}' 'OPEN' 'RATE' {q:.3f} 1* {c['bhplim']:.2f} /")
        for k, v in (("WCONPROD", pr), ("WCONINJE", ij), ("WELOPEN", sh)):
            if v:
                s.append(k + "\n" + "\n".join(v) + "\n/\n")
        s.append(f"TSTEP\n {dt:.5f} /\n")
    s.append("END\n")
    return "\n".join(s)

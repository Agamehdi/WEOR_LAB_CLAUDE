"""
economics.py - discounted cash flow of a forecast. All prices are user assumptions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .model import Result

BBL = 6.28981


@dataclass
class Econ:
    oil: float = 70.0            # $/bbl
    gas: float = 0.10            # $/m3 sales
    disc: float = 0.10
    royalty: float = 0.10        # share of revenue
    fixed: float = 6.0           # M$/year
    lift: float = 4.0            # $/m3 liquid
    wtreat: float = 2.0          # $/m3 produced water
    winj: float = 1.5            # $/m3 injected water
    ls: float = 1.2              # $/m3 extra for desalination
    poly: float = 3.5            # $/kg
    surf: float = 4.5
    alk: float = 1.0
    co2: float = 45.0            # $/t purchased
    co2_rec: float = 15.0        # $/t recycled
    n2: float = 0.05             # $/m3
    hcgas: float = 0.12          # $/m3 injected (purchase and compression)
    heat: float = 6.0            # $/GJ
    well: float = 6.0            # M$ vertical well
    hwell: float = 9.5
    conv: float = 0.8            # conversion to injection
    fac: dict = None             # M$ facilities by method

    def __post_init__(self):
        base = dict(water=0, lowsal=12, polymer=9, surfactant=8, sp=13, asp=17, hotwater=11, gas=20, solvent=28, wag=30, swag=32,
                    fawag=33)
        self.fac = {**base, **(self.fac or {})}

    def to_dict(self):
        return asdict(self)


RHO_SC = dict(co2=1.8718, n2=1.1850, ch4=0.6798)


def cashflow(r: Result, e: Econ, t0=None):
    """Monthly discounted cash flow in M$ from the start of the forecast."""
    st = r.meta["strategy"]
    t0 = r.meta["t0"]
    dt = np.diff(np.r_[t0, r.t])
    yr = (r.t - t0) / 365.25
    qo, qw, qg, qs = (r.f(k) * dt for k in ("qo", "qw", "qg", "qs"))
    wi, gi, si = (r.f(k) * dt for k in ("wi", "gi", "si"))
    ch = np.diff(np.vstack([np.zeros(3), r.chem]), axis=0)
    rev = (qo * BBL * e.oil + qg * e.gas) * (1 - e.royalty)
    op = (qo + qw) * e.lift + qw * e.wtreat + wi * e.winj + e.fixed * 1e6 * dt / 365.25
    ls = st["method"] == "lowsal" or (st["method"] in ("wag", "swag", "fawag") and st["wag_water"] == "lowsal")
    eor = ch @ np.array([e.poly, e.surf, e.alk]) + (wi * e.ls if ls else 0)
    kind = st["solvent"] if st["method"] == "solvent" else st["wag_gas"]
    if kind in RHO_SC:
        rec = np.minimum(qs, si)
        c = RHO_SC[kind] / 1000
        eor = eor + ((si - rec) * c * e.co2 + rec * c * e.co2_rec if kind == "co2" else si * e.n2)
    eor = eor + gi * e.hcgas
    if st["method"] == "hotwater":
        hot = np.arange(len(r.t)) < st["slug"]
        eor = eor + wi * 4.19e-3 * max(st["t_inj"] + 10 - 20, 0) * e.heat * hot
    capex = np.zeros(len(r.t))
    nh = sum(1 for w in r.meta["wells"] if w["new"] and w["dir"] != "z")
    capex[0] = (e.well * (r.meta["n_new"] - nh) + e.hwell * nh + e.conv * r.meta["n_conv"]) * 1e6
    capex[min(st["delay"], len(capex) - 1)] += e.fac.get(st["method"], 0) * 1e6
    cf = rev - op - eor - capex
    df = (1 + e.disc) ** -yr
    # the operator stops at the economic limit
    cum = np.cumsum(cf * df) / 1e6
    return dict(yr=yr, rev=rev / 1e6, opex=op / 1e6, eor=eor / 1e6, capex=capex / 1e6, cf=cf / 1e6, npv=cum, NPV=float(cum[-1]),
                undisc=np.cumsum(cf) / 1e6)


def summary(r: Result, e: Econ, base: Result = None):
    c = cashflow(r, e)
    np0 = r.cum["qo"][0] * 0 + r.meta["cum0"]["qo"]
    d = dict(name=r.name, qo_cum=(r.cum["qo"][-1] - np0) / 1e6, rf=r.rf[-1] * 100, rf0=np0 / r.stoiip * 100, wct=r.wct[-1] * 100,
             pavg=r.pavg[-1], npv=c["NPV"], n_new=r.meta["n_new"], wi=(r.cum["wi"][-1] - r.meta["cum0"]["wi"]) / 1e6,
             gi=(r.cum["gi"][-1] + r.cum["si"][-1]) / 1e6, qw_cum=(r.cum["qw"][-1] - r.meta["cum0"]["qw"]) / 1e6)
    if base is not None:
        inc = (r.cum["qo"][-1] - base.cum["qo"][-1])
        d["inc"] = inc / 1e6
        d["drf"] = inc / r.stoiip * 100
        d["dnpv"] = c["NPV"] - cashflow(base, e)["NPV"]
        kg = r.chem[-1]
        d["ptb"] = float(kg.sum() * 2.20462 / (inc * BBL)) if inc > 1e3 and kg.sum() > 0 else np.nan
        s = r.cum["si"][-1] + r.cum["gi"][-1]
        d["gas_util"] = float(s / inc) if inc > 1e3 and s > 0 else np.nan
    return d

"""
fluids.py - black-oil PVT, solvent PVT, rock-fluid functions and chemical EOR parameters.

Everything is converted to flat arrays that the compiled simulator reads:
    pvt  : table (np, NCOL) on a uniform pressure axis
    fp   : fluid scalars (see FP_*)
    rp   : relative-permeability and EOR scalars (see RP_*)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_SOLV = None

# pvt columns
RSS, BOS, MUO, BG, MUG, BSV, MUS = range(7)
DP_TAB = 2.0
NP_TAB = 351

SOLVENTS = {
    "co2": dict(az="CO₂", en="CO₂", key="co2"),
    "n2": dict(az="Nitrogen (N₂)", en="Nitrogen (N₂)", key="n2"),
    "ch4": dict(az="Lean gas (CH₄)", en="Lean gas (CH₄)", key="ch4"),
}


@dataclass
class Fluid:
    api: float = 26.0
    gas_sg: float = 0.75
    rsi: float = 58.0            # initial solution GOR, sm3/sm3
    temp: float = 78.0           # degC
    visc_mult: float = 1.0       # tuning of oil viscosity
    co: float = 1.1e-4           # undersaturated oil compressibility, 1/bar
    cv: float = 1.4e-3           # undersaturated viscosity slope, 1/bar
    bw: float = 1.022
    cw: float = 4.2e-5
    muw: float = 0.0             # 0 = correlation at reservoir temperature
    salinity: float = 60.0       # formation water, g/l
    solvent: str = "co2"
    mmp: float = 215.0           # minimum miscibility pressure of the solvent, bar
    cr: float = 5.0e-5
    pref: float = 278.0
    visc_T: float = 0.0          # 0 = from correlation, Andrade constant K

    def to_dict(self):
        return asdict(self)


@dataclass
class RockFluid:
    # water-oil
    swc: float = 0.20            # at the reference permeability, varies with k
    swc_slope: float = 0.035     # change of Swc per unit of ln k
    kref: float = 200.0
    sorw: float = 0.27
    krwe: float = 0.32
    kroe: float = 0.90
    nw: float = 2.6
    now: float = 2.3
    pc_entry: float = 0.25       # capillary pressure scale, bar
    # gas-oil
    sgc: float = 0.04
    sorg: float = 0.16
    krge: float = 0.70
    ng: float = 2.2
    nog: float = 2.4
    land: float = 2.2            # Land trapping constant for WAG hysteresis (0 = off)
    # low-salinity water
    ls_dsor: float = 0.07        # reduction of Sorw at full low-salinity effect
    ls_krw: float = 0.70         # multiplier of krw end point
    ls_hi: float = 7.0           # g/l: no effect above
    ls_lo: float = 1.5           # g/l: full effect below
    # surfactant
    ift0: float = 28.0           # mN/m
    ift_min: float = 0.004       # with surfactant at reference concentration
    ift_alk: float = 0.0015      # with alkali too
    sf_ref: float = 3.0          # kg/m3
    alk_ref: float = 8.0         # kg/m3
    sf_ads: float = 0.35         # kg per m3 of rock
    sf_ads_b: float = 6.0
    alk_ads_red: float = 0.6     # reduction of surfactant adsorption by alkali
    alk_ads: float = 1.0
    nc_lo: float = -5.2          # log10 capillary number: start of desaturation
    nc_hi: float = -2.8          # complete desaturation
    # polymer
    fh1: float = 2.1             # Flory-Huggins viscosity coefficients (c in kg/m3)
    fh2: float = 2.4
    fh3: float = 2.2
    sal_exp: float = -0.28       # viscosity salinity exponent
    sal_ref: float = 10.0
    ipv: float = 0.15
    p_ads: float = 0.10          # kg per m3 of rock
    p_ads_b: float = 8.0
    rrf: float = 1.6
    # Todd-Longstaff
    omega: float = 0.60
    sorm: float = 0.06           # residual oil to a miscible flood
    misc_width: float = 45.0     # bar below MMP where miscibility develops
    # foam
    foam_mrf: float = 28.0
    foam_cref: float = 1.5
    foam_sw: float = 0.32

    def to_dict(self):
        return asdict(self)


RP_KEYS = ["sorw", "krwe", "kroe", "nw", "now", "sgc", "sorg", "krge", "ng", "nog", "land", "ls_dsor", "ls_krw",
           "ls_hi", "ls_lo", "ift0", "ift_min", "ift_alk", "sf_ref", "alk_ref", "sf_ads", "sf_ads_b", "alk_ads_red",
           "alk_ads", "nc_lo", "nc_hi", "fh1", "fh2", "fh3", "sal_exp", "sal_ref", "ipv", "p_ads", "p_ads_b", "rrf",
           "omega", "sorm", "misc_width", "foam_mrf", "foam_cref", "foam_sw", "pc_entry"]


def rp_array(rf: RockFluid) -> np.ndarray:
    d = rf.to_dict()
    return np.array([d[k] for k in RP_KEYS], dtype=float)


# ------------------------------------------------------------------ correlations
def rho_oil_sc(api):
    return 141.5 / (api + 131.5) * 999.0


def standing_rs(p, T, api, sg):
    """Solution gas-oil ratio, sm3/sm3 (Standing)."""
    F, psi = T * 1.8 + 32, p * 14.5038
    x = 0.0125 * api - 0.00091 * F
    return sg * ((psi / 18.2 + 1.4) * 10 ** x) ** 1.2048 * 0.178108


def standing_bo(rs, T, api, sg):
    F = T * 1.8 + 32
    so = 141.5 / (api + 131.5)
    return 0.9759 + 0.00012 * (rs / 0.178108 * np.sqrt(sg / so) + 1.25 * F) ** 1.2


def dead_visc(T, api):
    """Beggs-Robinson dead-oil viscosity, cP."""
    F = T * 1.8 + 32
    return 10 ** (10 ** (3.0324 - 0.02023 * api) * F ** -1.163) - 1


def live_visc(mud, rs):
    r = rs / 0.178108
    return 10.715 * (r + 100) ** -0.515 * mud ** (5.44 * (r + 150) ** -0.338)


def z_dak(p, T, sg):
    """Dranchuk-Abou-Kassem Z-factor with Sutton pseudo-critical properties."""
    Tpc = 169.2 + 349.5 * sg - 74.0 * sg ** 2
    ppc = 756.8 - 131.0 * sg - 3.6 * sg ** 2
    Tr, pr = (T * 1.8 + 491.67) / Tpc, np.asarray(p) * 14.5038 / ppc
    A = [0.3265, -1.07, -0.5339, 0.01569, -0.05165, 0.5475, -0.7361, 0.1844, 0.1056, 0.6134, 0.7210]
    c1 = A[0] + A[1] / Tr + A[2] / Tr ** 3 + A[3] / Tr ** 4 + A[4] / Tr ** 5
    c2 = A[5] + A[6] / Tr + A[7] / Tr ** 2
    c3 = A[8] * (A[6] / Tr + A[7] / Tr ** 2)
    r = 0.27 * pr / Tr
    for _ in range(60):
        e = np.exp(-A[10] * r ** 2)
        z = 1 + c1 * r + c2 * r ** 2 - c3 * r ** 5 + A[9] * (1 + A[10] * r ** 2) * r ** 2 / Tr ** 3 * e
        r = 0.5 * r + 0.5 * 0.27 * pr / (np.maximum(z, 0.05) * Tr)
    return 0.27 * pr / (r * Tr)


def lee_visc(p, T, sg, z):
    M, R = 28.97 * sg, T * 1.8 + 491.67
    rho = np.asarray(p) * 14.5038 * M / (z * 10.732 * R) * 0.0160185
    K = (9.4 + 0.02 * M) * R ** 1.5 / (209 + 19 * M + R)
    X = 3.5 + 986 / R + 0.01 * M
    return 1e-4 * K * np.exp(X * rho ** (2.4 - 0.2 * X))


def water_visc(T, sal=0.0):
    """Pure-water correlation with a linear salinity correction, cP."""
    return 2.414e-2 * 10 ** (247.8 / (T + 273.15 - 140.0)) * (1 + 0.0021 * sal)


def solvent_table(kind, T, p):
    """Density (kg/m3), viscosity (cP) of CO2, N2 or CH4 and the density at standard conditions."""
    global _SOLV
    if _SOLV is None:
        with np.load(os.path.join(HERE, "solvent_pvt.npz")) as z:
            _SOLV = {k: z[k] for k in z.files}
    S = _SOLV
    i = int(np.clip(np.searchsorted(S["T"], T) - 1, 0, len(S["T"]) - 2))
    w = (T - S["T"][i]) / (S["T"][i + 1] - S["T"][i])
    r = (1 - w) * S[kind + "_rho"][i] + w * S[kind + "_rho"][i + 1]
    m = (1 - w) * S[kind + "_mu"][i] + w * S[kind + "_mu"][i + 1]
    rsc = float(S[kind + "_rhosc"])
    pp = np.concatenate([[0.0], S["p"]])
    return np.interp(p, pp, np.concatenate([[0.0], r])), np.interp(p, pp, np.concatenate([[m[0]], m])), rsc


def build_pvt(fl: Fluid):
    """Returns (pvt table, fp scalars, info)."""
    p = np.arange(NP_TAB) * DP_TAB
    pp = np.maximum(p, 1.01325)
    T = fl.temp
    rs = standing_rs(pp, T, fl.api, fl.gas_sg)
    bo = standing_bo(rs, T, fl.api, fl.gas_sg)
    mud = dead_visc(T, fl.api)
    mu = live_visc(mud, rs) * fl.visc_mult
    z = z_dak(pp, T, fl.gas_sg)
    bg = 1.01325 / 288.15 * z * (T + 273.15) / pp
    mug = lee_visc(pp, T, fl.gas_sg, z)
    r, ms, rsc = solvent_table(fl.solvent, T, pp)
    tab = np.zeros((NP_TAB, 7))
    tab[:, RSS], tab[:, BOS], tab[:, MUO], tab[:, BG], tab[:, MUG] = rs, bo, mu, bg, mug
    tab[:, BSV], tab[:, MUS] = rsc / r, ms
    pb = float(np.interp(fl.rsi, rs, p))
    muw = fl.muw if fl.muw > 0 else water_visc(T, fl.salinity)
    if fl.visc_T > 0:
        B = fl.visc_T
    else:
        B = np.log(dead_visc(T, fl.api) / dead_visc(T + 40, fl.api)) / (1 / (T + 273.15) - 1 / (T + 313.15))
    rho_w = 1000.0 + 0.68 * fl.salinity
    fp = np.array([fl.co, fl.cv, fl.bw, fl.cw, muw, fl.pref, fl.cr, fl.mmp, rho_oil_sc(fl.api), rho_w,
                   1.2250 * fl.gas_sg, rsc, T, B, fl.salinity])
    return tab, fp, dict(pb=pb, muw=muw, mud=mud, p=p, B=B)


def oil_props(tab, fp, rs, p):
    """Bo and viscosity of (possibly undersaturated) oil."""
    ax = np.arange(NP_TAB) * DP_TAB
    pb = np.interp(rs, tab[:, RSS], ax)
    dp = np.maximum(np.asarray(p) - pb, 0)
    q = np.minimum(p, pb)
    return np.interp(q, ax, tab[:, BOS]) * np.exp(-fp[0] * dp), np.interp(q, ax, tab[:, MUO]) * (1 + fp[1] * dp)

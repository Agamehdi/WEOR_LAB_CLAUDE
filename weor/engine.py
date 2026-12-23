"""
engine.py - compiled reservoir simulator.

Formulation: volume-balance IMPEC. One pressure equation (implicit, including well
bottom-hole pressures and an analytical aquifer) and explicit, strictly conservative
transport of
    components : water, oil, gas (free + dissolved), solvent (CO2 / N2 / CH4)
    in water   : polymer, surfactant, alkali, salt, injected-water tracer
    energy     : reservoir temperature with heat loss to cap and base rock.
Time steps follow the local CFL number. Units: bar, m, m3, day, cP, mD, kg, degC.
"""
from __future__ import annotations

from collections import namedtuple

import numpy as np
from numba import njit

from .geology import CDARCY

GRAV = 9.80665e-5            # bar per m per (kg/m3)
NT = 5                       # aqueous tracers
POLY, SURF, ALK, SALT, TRAC = range(5)

GridT = namedtuple("GridT", "c1 c2 T depth pv0 vb dz area_f swc top bot rowptr col pdiag p12 p21 c1w")
# mutable state
StateT = namedtuple("StateT", "p N M T sgmax ads sw so sg ss aqW loss_I loss_p ce Rk")
WellT = namedtuple("WellT", "ptr cell WI head kind mode target bhplim qw qg qs conc Tinj bhp on open_ rowc colw liqlim")
AqT = namedtuple("AqT", "cell alpha J Wei pa0 depth ct")


# ------------------------------------------------------------------ property helpers
@njit(cache=True, fastmath=False, inline="always")
def _tab(tab, c, p):
    x = p * 0.5
    if x < 0.5:
        x = 0.5
    i = int(x)
    n = tab.shape[0] - 2
    if i > n:
        i = n
    w = x - i
    return tab[i, c] * (1 - w) + tab[i + 1, c] * w


@njit(cache=True)
def _pb(tab, rs):
    """Bubble point from solution GOR (table is monotone)."""
    lo, hi = 0, tab.shape[0] - 1
    if rs >= tab[hi, 0]:
        return hi * 2.0
    while hi - lo > 1:
        m = (lo + hi) // 2
        if tab[m, 0] > rs:
            hi = m
        else:
            lo = m
    d = tab[hi, 0] - tab[lo, 0]
    return 2.0 * (lo + (rs - tab[lo, 0]) / d) if d > 0 else 2.0 * lo


@njit(cache=True)
def oil_bo(tab, fp, rs, p, pb):
    if p >= pb:
        return _tab(tab, 1, pb) * np.exp(-fp[0] * (p - pb))
    return _tab(tab, 1, p)


@njit(cache=True)
def fluid_volume(tab, fp, p, Nw, No, Ng, Ns, pb):
    """Total fluid volume at p for fixed component amounts."""
    v = Nw * fp[2] * np.exp(-fp[3] * (p - fp[5]))
    if No > 1e-9:                       # same threshold as in the callers: below it all gas is free gas
        rs = Ng / No
        if p < pb:
            rss = _tab(tab, 0, p)
            if rs > rss:
                v += No * _tab(tab, 1, p) + (Ng - rss * No) * _tab(tab, 3, p)
            else:
                v += No * oil_bo(tab, fp, rs, p, pb)
        else:
            v += No * oil_bo(tab, fp, rs, p, pb)
    else:
        v += Ng * _tab(tab, 3, p)
    if Ns > 0:
        v += Ns * _tab(tab, 5, p)
    return v


@njit(cache=True)
def relperm(sw, sg, ss, swc, rp, sorw, krwe, nw, now, sgmax, foam, misc, sat):
    """krw, kro, kr of (hydrocarbon gas + solvent) for immiscible flow with the three-phase
    saturation-weighted (Baker) oil model; `misc` blends towards miscible displacement.
    Returns krw, kro, krg_total."""
    kroe = rp[2]
    # water
    if sw <= swc:
        krw = 0.0
    elif sw >= 1 - sorw:
        krw = krwe + (1 - krwe) * (sw - (1 - sorw)) / max(sorw, 1e-9)
        if krw > 1:
            krw = 1.0
    else:
        krw = krwe * ((sw - swc) / (1 - swc - sorw)) ** nw
    gt = sg + ss
    so = 1 - sw - gt
    if so < 0:
        so = 0.0
    # oil
    x = (so - sorw) / (1 - swc - sorw)
    krow = kroe * min(x, 1.0) ** now if x > 0 else 0.0
    swm = sw - swc
    if swm < 0:
        swm = 0.0
    if gt > 1e-7:
        x = (so - rp[6]) / (1 - swc - rp[6])
        krog = kroe * min(x, 1.0) ** rp[9] if x > 0 else 0.0
        kro = (gt * krog + swm * krow) / (gt + swm)
    else:
        kro = krow
    # gas with Land/Carlson trapping
    g = gt
    if rp[10] > 0 and g < sgmax and sgmax > rp[5]:
        a = sgmax - rp[5]
        sgr = rp[5] + a / (1 + rp[10] * a)
        if g > sgr:
            d = g - sgr
            g = rp[5] + 0.5 * (d + np.sqrt(d * d + 4 * d / rp[10]))
            if g > sgmax:
                g = sgmax
        else:
            g = 0.0
    smax = 1 - swc - rp[6]
    if g > rp[5]:
        x = (g - rp[5]) / (smax - rp[5])
        krg = rp[7] * x ** rp[8] if x < 1 else rp[7] + (1 - rp[7]) * min((g - smax) / max(rp[6], 1e-9), 1.0)
    else:
        krg = 0.0
    if misc > 0:
        # Todd-Longstaff: one hydrocarbon phase, split by mobile saturation
        sn = 1 - sw
        x = (sn - sorw) / (1 - swc - sorw)
        krn = kroe * min(x, 1.0) ** now if x > 0 else 0.0
        som = min(rp[36], so)
        fo = (so - som) / max(sn - som, 1e-9)
        kro = (1 - misc) * kro + misc * krn * fo
        krg = (1 - misc) * krg + misc * krn * (1 - fo)
    return krw, kro, krg * foam


@njit(cache=True)
def chem_state(i, sw, cp, cs, ca, csal, rp, nc_k, fp):
    """Effective water-oil parameters and polymer viscosity multiplier in a cell."""
    sorw, krwe, nw, now = rp[0], rp[1], rp[3], rp[4]
    # low salinity
    if rp[11] > 0 and csal < rp[13]:
        f = (rp[13] - csal) / max(rp[13] - rp[14], 1e-6)
        if f > 1:
            f = 1.0
        sorw = max(sorw - rp[11] * f, 0.02)
        krwe = krwe * (1 - (1 - rp[12]) * f)
    # surfactant / alkali: IFT -> capillary number -> desaturation
    if cs > 1e-6:
        x = cs / rp[18]
        x = np.sqrt(x) if x < 1 else 1.0
        fa = min(ca / rp[19], 1.0)
        lmin = np.log10(rp[16]) * (1 - fa) + np.log10(rp[17]) * fa
        l0 = np.log10(rp[15])
        ift = 10 ** (l0 + x * (lmin - l0))
        nc = np.log10(max(nc_k / ift, 1e-12))
        f = (nc - rp[24]) / (rp[25] - rp[24])
        if f > 0:
            if f > 1:
                f = 1.0
            sorw = sorw * (1 - f)
            krwe = krwe + f * (1 - krwe) * 0.75
            nw = nw + f * (1.2 - nw)
            now = now + f * (1.2 - now)
    mult = 1.0
    if cp > 1e-6:
        sf = (max(csal, 0.3) / rp[30]) ** rp[29]
        mult = 1 + (rp[26] * cp + rp[27] * cp * cp + rp[28] * cp ** 3) * sf
    return sorw, krwe, nw, now, mult


# ------------------------------------------------------------------ linear solver
@njit(cache=True)
def ilu0(n, ptr, col, a, diag, lu, iw):
    lu[:] = a
    iw[:] = -1
    for i in range(n):
        for q in range(ptr[i], ptr[i + 1]):
            iw[col[q]] = q
        for q in range(ptr[i], diag[i]):
            k = col[q]
            f = lu[q] / lu[diag[k]]
            lu[q] = f
            for r in range(diag[k] + 1, ptr[k + 1]):
                t = iw[col[r]]
                if t >= 0:
                    lu[t] -= f * lu[r]
        for q in range(ptr[i], ptr[i + 1]):
            iw[col[q]] = -1


@njit(cache=True)
def ilusolve(n, ptr, col, lu, diag, b, x):
    for i in range(n):
        s = b[i]
        for q in range(ptr[i], diag[i]):
            s -= lu[q] * x[col[q]]
        x[i] = s
    for i in range(n - 1, -1, -1):
        s = x[i]
        for q in range(diag[i] + 1, ptr[i + 1]):
            s -= lu[q] * x[col[q]]
        x[i] = s / lu[diag[i]]


@njit(cache=True)
def spmv(n, ptr, col, a, x, y):
    for i in range(n):
        s = 0.0
        for q in range(ptr[i], ptr[i + 1]):
            s += a[q] * x[col[q]]
        y[i] = s


@njit(cache=True)
def bicgstab(n, ptr, col, a, diag, b, x, lu, iw, W, tol, maxit):
    """ILU(0)-preconditioned BiCGSTAB; returns iterations (negative = not converged)."""
    ilu0(n, ptr, col, a, diag, lu, iw)
    r, rh, pv, v, s, t, ph, sh = W[0], W[1], W[2], W[3], W[4], W[5], W[6], W[7]
    spmv(n, ptr, col, a, x, r)
    bn = 0.0
    for i in range(n):
        r[i] = b[i] - r[i]
        rh[i] = r[i]
        pv[i] = 0.0
        v[i] = 0.0
        q = abs(r[i] / a[diag[i]])
        bn = max(bn, q)
    if bn < tol:
        return 0
    rho = alpha = om = 1.0
    for it in range(1, maxit + 1):
        r1 = 0.0
        for i in range(n):
            r1 += rh[i] * r[i]
        if r1 == 0.0:
            return -it
        beta = r1 / rho * alpha / om
        rho = r1
        for i in range(n):
            pv[i] = r[i] + beta * (pv[i] - om * v[i])
        ilusolve(n, ptr, col, lu, diag, pv, ph)
        spmv(n, ptr, col, a, ph, v)
        d = 0.0
        for i in range(n):
            d += rh[i] * v[i]
        if d == 0.0:
            return -it
        alpha = rho / d
        for i in range(n):
            s[i] = r[i] - alpha * v[i]
        ilusolve(n, ptr, col, lu, diag, s, sh)
        spmv(n, ptr, col, a, sh, t)
        tt = ts = 0.0
        for i in range(n):
            tt += t[i] * t[i]
            ts += t[i] * s[i]
        om = ts / tt if tt > 0 else 0.0
        e = 0.0
        for i in range(n):
            x[i] += alpha * ph[i] + om * sh[i]
            r[i] = s[i] - om * t[i]
            q = abs(r[i] / a[diag[i]])
            if q > e:
                e = q
        if e < tol:
            return it
        if om == 0.0:
            return -it
    return -maxit


# ------------------------------------------------------------------ main loop
@njit(cache=True)
def update_saturations(n, st, tab, fp, vols):
    p, N = st.p, st.N
    for i in range(n):
        pi = p[i]
        vw = N[i, 0] * fp[2] * np.exp(-fp[3] * (pi - fp[5]))
        No, Ng = N[i, 1], N[i, 2]
        vo = vg = 0.0
        if No > 1e-9:
            rs = Ng / No
            rss = _tab(tab, 0, pi)
            if rs > rss:
                vo = No * _tab(tab, 1, pi)
                vg = (Ng - rss * No) * _tab(tab, 3, pi)
            else:
                vo = No * oil_bo(tab, fp, rs, pi, _pb(tab, rs))
        elif Ng > 0:
            vg = Ng * _tab(tab, 3, pi)
        vs = N[i, 3] * _tab(tab, 5, pi) if N[i, 3] > 0 else 0.0
        t = vw + vo + vg + vs
        st.sw[i], st.so[i], st.sg[i], st.ss[i] = vw / t, vo / t, vg / t, vs / t
        vols[i] = t


@njit(cache=True)
def solve_conc(m, W, R, amax, b, amin):
    """Concentration from total mass with Langmuir adsorption (irreversible above amin)."""
    if m <= 0:
        return 0.0, amin
    if R * amax <= 0:
        return m / max(W, 1e-12), 0.0
    A = W * b
    B = W + R * amax * b - m * b
    c = (-B + np.sqrt(B * B + 4 * A * m)) / (2 * A) if A > 1e-30 else 0.0
    a = amax * b * c / (1 + b * c)
    if a < amin:
        a = amin
        c = (m - R * a) / max(W, 1e-12)
        if c < 0:
            c = 0.0
            a = m / R
    return c, a


@njit(cache=True)
def advance(t0, t1, dt0, dtmax, cfl, g, st, w, aq, tab, fp, rp, aqwe, opt, acc, wacc, wrate, flux, stats, W, mat):
    """Advance the state from t0 to t1.

    acc   : field cumulatives  [prod w,o,g,s ; inj w,g,s ; aquifer w]
    wacc  : well cumulatives   [nw, (w,o,g,s produced ; w,g,s injected ; poly, surf, alk injected ; tracer water)]
    flux  : time-integrated reservoir flux through connections [water, total] (for flow diagnostics)
    opt   : [thermal flag, tol, max pressure iterations, rock vol. heat, lambda cap, cap diffusivity]
    """
    n = len(g.pv0)
    nw = len(w.kind)
    nc = len(g.c1)
    nd = n + nw
    tab_ = tab
    lamw = np.zeros(n); lamo = np.zeros(n); lamg = np.zeros(n); lams = np.zeros(n)
    bw = np.zeros(n); bo = np.zeros(n); bg = np.zeros(n); bs = np.zeros(n); rs = np.zeros(n)
    rhow = np.zeros(n); rhoo = np.zeros(n); rhog = np.zeros(n); rhos = np.zeros(n)
    dfm = np.zeros(n); qout = np.zeros(n); pc = np.zeros(n)
    Vc = np.zeros((n, 4)); ctot = np.zeros(n); verr = np.zeros(n); vp = np.zeros(n)
    vols = np.zeros(n)
    up = np.zeros((nc, 4), dtype=np.int64)
    everr = np.zeros(n)
    flst = np.zeros((nc, 2))
    nnz = len(g.col)
    A = mat[0]; lu = mat[1]
    iw = np.empty(nd, dtype=np.int64)
    b = np.zeros(nd); x = np.zeros(nd)
    dN = np.zeros((n, 4)); dM = np.zeros((n, NT)); dH = np.zeros(n)
    conc = np.zeros((n, NT))
    qwell = np.zeros((nw, 4)); qconn = np.zeros((len(w.cell), 4))
    cw_out = np.zeros((nw, NT))
    thermal = opt[0] > 0
    tol = opt[1]
    has_chem = False
    for k in range(3):
        if st.M[:, k].max() > 0:
            has_chem = True
    for iwl in range(nw):
        if w.on[iwl] and w.kind[iwl] < 0:
            for k in range(3):
                if w.conc[iwl, k] > 0:
                    has_chem = True
    t = t0
    dt = min(dt0, t1 - t0)
    update_saturations(n, st, tab, fp, vols)
    Tr = fp[12]
    muw_r = fp[4]
    if thermal:            # heat content of the current fluids (a restart may follow an isothermal period)
        for i in range(n):
            st.ce[i] = opt[3] * (g.vb[i] - g.pv0[i]) + st.N[i, 0] * fp[9] * 4.1 + st.N[i, 1] * fp[8] * 2.1
    vog = np.log(10.0) * 247.8
    nrej = 0
    first = True
    while t < t1 - 1e-9:
        # ---------------- cell properties at the current state
        maxrate = 1e-30
        for i in range(n):
            pi = st.p[i]
            No, Ng, Ns = st.N[i, 1], st.N[i, 2], st.N[i, 3]
            sw, sg, ss = st.sw[i], st.sg[i], st.ss[i]
            Bw = fp[2] * np.exp(-fp[3] * (pi - fp[5]))
            rss = _tab(tab_, 0, pi)
            r = Ng / No if No > 1e-9 else rss
            sat = r >= rss
            Bg = _tab(tab_, 3, pi)
            Bs = _tab(tab_, 5, pi)
            if sat:
                r = rss
                Bo = _tab(tab_, 1, pi)
                mo = _tab(tab_, 2, pi)
                Vc[i, 1] = Bo - r * Bg
                Vc[i, 2] = Bg
                pb = 1e9
            else:
                pb = _pb(tab_, r)
                Bo = oil_bo(tab_, fp, r, pi, pb)
                mo = _tab(tab_, 2, pb) * (1 + fp[1] * max(pi - pb, 0.0))
                d = 0.02 * r + 0.05
                Bo2 = oil_bo(tab_, fp, r + d, max(pi, pb), _pb(tab_, r + d))
                dB = (Bo2 - Bo) / d
                Vc[i, 1] = Bo - r * dB
                Vc[i, 2] = dB
            Vc[i, 0] = Bw
            Vc[i, 3] = Bs
            bw[i], bo[i], bg[i], bs[i], rs[i] = Bw, Bo, Bg, Bs, r
            rhow[i] = fp[9] / Bw
            rhoo[i] = (fp[8] + r * fp[10]) / Bo
            rhog[i] = fp[10] / Bg
            rhos[i] = fp[11] / Bs
            # tracer concentrations in the water
            Nw = max(st.N[i, 0], 1e-12)
            if has_chem:
                Rv = g.vb[i]
                cp, a = solve_conc(st.M[i, POLY], Nw, Rv, rp[32], rp[33], st.ads[i, 0])
                st.ads[i, 0] = a
                conc[i, POLY] = cp
                ca, a = solve_conc(st.M[i, ALK], Nw, Rv, rp[23], 1.0, 0.0)
                st.ads[i, 2] = a
                conc[i, ALK] = ca
                red = 1 - rp[22] * min(ca / rp[19], 1.0)
                cs, a = solve_conc(st.M[i, SURF], Nw, Rv, rp[20] * red, rp[21], 0.0)
                st.ads[i, 1] = a
                conc[i, SURF] = cs
            else:
                cp = cs = ca = 0.0
            conc[i, SALT] = st.M[i, SALT] / Nw
            conc[i, TRAC] = st.M[i, TRAC] / Nw
            csal = conc[i, SALT]
            sorw, krwe, nwx, nox, mult = chem_state(i, sw, cp, cs, ca, csal, rp, st.aqW[i], fp)
            muw = muw_r * mult
            mus = _tab(tab_, 6, pi)
            mug = _tab(tab_, 4, pi)
            if thermal:
                Tk = st.T[i] + 273.15
                muw *= np.exp(vog * (1 / (Tk - 140.0) - 1 / (Tr + 133.15)))
                mo *= np.exp(fp[13] * (1 / Tk - 1 / (Tr + 273.15)))
            Rk = 1.0
            if has_chem and st.ads[i, 0] > 0:
                Rk = 1 + (rp[34] - 1) * min(st.ads[i, 0] / rp[32], 1.0)
            Rk *= st.Rk[i]
            # solvent miscibility
            misc = 0.0
            mso = mo
            msg = mug
            if ss > 1e-6:
                misc = (pi - (fp[7] - rp[37])) / rp[37]
                misc = min(max(misc, 0.0), 1.0)
                fs = ss / (ss + sg)
                misc *= fs * min(ss / 0.05, 1.0)
                f = 1 / (1 - sw + 1e-12)
                so = max(1 - sw - sg - ss, 0.0)
                m4 = (so * f * mo ** -0.25 + ss * f * mus ** -0.25 + sg * f * mug ** -0.25) ** -4
                om = rp[35] * misc
                mso = mo ** (1 - om) * m4 ** om
                mus = mus ** (1 - om) * m4 ** om
            foam = 1.0
            gt = sg + ss
            if has_chem and gt > 1e-6 and cs > 1e-4:
                fsf = min(cs / rp[39], 1.0)
                fwt = 0.5 + np.arctan(60.0 * (sw - rp[40])) / np.pi
                foam = 1 / (1 + rp[38] * fsf * fwt)
            if gt > st.sgmax[i]:
                st.sgmax[i] = gt
            sc = g.swc[i]
            # mobilities, and numerical derivatives of the fractional flows for the CFL number
            e = 0.01
            fw0 = fg0 = 0.0
            dmax = 1.0
            for pas in range(3):
                s1, s2, s3 = sw, sg, ss
                if pas == 1:
                    if sw >= 1 - sorw:
                        s1 = sw - e
                        sgn = -1.0
                    else:
                        s1 = sw + e
                        sgn = 1.0
                elif pas == 2:
                    if gt < 1e-5:
                        break
                    s2 = sg + e * sg / gt
                    s3 = ss + e * ss / gt
                kw, ko, kg = relperm(s1, s2, s3, sc, rp, sorw, krwe, nwx, nox, max(st.sgmax[i], s2 + s3), foam, misc, sat)
                g3 = s2 + s3
                fr = s3 / g3 if g3 > 1e-9 else 0.0
                lw = kw / (muw * Rk)
                lo = ko / mso
                lg = kg * (1 - fr) / msg
                ls = kg * fr / mus
                lt = lw + lo + lg + ls
                if lt <= 0:
                    lt = 1e-12
                if pas == 0:
                    lamw[i], lamo[i], lamg[i], lams[i] = lw, lo, lg, ls
                    fw0 = lw / lt
                    fg0 = (lg + ls) / lt
                elif pas == 1:
                    dmax = max(dmax, abs(lw / lt - fw0) / e, abs((lg + ls) / lt - fg0) / e)
                else:
                    dmax = max(dmax, abs((lg + ls) / lt - fg0) / e, abs(lw / lt - fw0) / e)
            dfm[i] = dmax
            # capillary pressure (po - pw)
            if rp[41] > 0:
                se = (sw - sc) / (1 - sc)
                se = min(max(se, 0.02), 1.0)
                f = 1.0
                if cs > 1e-6:
                    f = max(0.0, 1 - np.sqrt(min(cs / rp[18], 1.0)))
                pc[i] = rp[41] * (se ** -0.5 - 1.0) * f
        # CFL of the previous flow field
        if not first or qout.max() > 0:
            for i in range(n):
                r = qout[i] * dfm[i] / (g.pv0[i])
                if r > maxrate:
                    maxrate = r
            dtc = cfl / maxrate
            dt = min(dt, dtc)
        first = False
        dt = min(dt, dtmax)
        dtfree = dt
        if t + dt > t1:
            dt = t1 - t
        elif t + 2 * dt > t1:
            dt = 0.5 * (t1 - t)
        # ---------------- implicit pressure
        accepted = False
        pk = st.p.copy()
        while not accepted:
            pk[:] = st.p
            for i in range(n):
                x[i] = st.p[i]
            for k in range(nw):
                x[n + k] = w.bhp[k]
            nit = 0
            failed = False
            for kit in range(int(opt[2])):
                A[:] = 0.0
                for i in range(n):
                    No, Ng = st.N[i, 1], st.N[i, 2]
                    pb = _pb(tab_, Ng / No) if No > 1e-9 else 0.0
                    v0 = fluid_volume(tab_, fp, pk[i], st.N[i, 0], No, Ng, st.N[i, 3], pb)
                    # compressibility below the bubble point as soon as the step can cross it
                    v1 = fluid_volume(tab_, fp, pk[i] - 0.5, st.N[i, 0], No, Ng, st.N[i, 3], pb)
                    cf = (v1 - v0) / 0.5
                    vp0 = g.pv0[i] * np.exp(fp[6] * (pk[i] - fp[5]))
                    c = (cf + fp[6] * vp0) / dt
                    A[g.pdiag[i]] = c
                    b[i] = c * pk[i] + (v0 - vp0) / dt
                    ctot[i] = c
                for q in range(nc):
                    i, j = g.c1[q], g.c2[q]
                    dz = (g.depth[i] - g.depth[j]) * GRAV
                    dp = pk[i] - pk[j]
                    T = g.T[q]
                    sii = sij = sji = sjj = gi = gj = 0.0
                    # phase loop: water, oil, gas, solvent
                    gw = 0.5 * (rhow[i] + rhow[j]) * dz + (pc[i] - pc[j])
                    go = 0.5 * (rhoo[i] + rhoo[j]) * dz
                    gg = 0.5 * (rhog[i] + rhog[j]) * dz
                    gs = 0.5 * (rhos[i] + rhos[j]) * dz
                    u = i if dp - gw > 0 else j
                    up[q, 0] = u
                    m = T * lamw[u] / bw[u]
                    ai, aj = Vc[i, 0] * m, Vc[j, 0] * m
                    sii += ai; sjj += aj; gi += ai * gw; gj += aj * gw
                    u = i if dp - go > 0 else j
                    up[q, 1] = u
                    m = T * lamo[u] / bo[u]
                    ai = (Vc[i, 1] + rs[u] * Vc[i, 2]) * m
                    aj = (Vc[j, 1] + rs[u] * Vc[j, 2]) * m
                    sii += ai; sjj += aj; gi += ai * go; gj += aj * go
                    u = i if dp - gg > 0 else j
                    up[q, 2] = u
                    if lamg[u] > 0:
                        m = T * lamg[u] / bg[u]
                        ai, aj = Vc[i, 2] * m, Vc[j, 2] * m
                        sii += ai; sjj += aj; gi += ai * gg; gj += aj * gg
                    u = i if dp - gs > 0 else j
                    up[q, 3] = u
                    if lams[u] > 0:
                        m = T * lams[u] / bs[u]
                        ai, aj = Vc[i, 3] * m, Vc[j, 3] * m
                        sii += ai; sjj += aj; gi += ai * gs; gj += aj * gs
                    A[g.pdiag[i]] += sii
                    A[g.p12[q]] -= sii
                    A[g.pdiag[j]] += sjj
                    A[g.p21[q]] -= sjj
                    b[i] += gi
                    b[j] -= gj
                # aquifer
                for q in range(len(aq.cell)):
                    i = aq.cell[q]
                    a = aq.J * aq.alpha[q] * Vc[i, 0] / bw[i]
                    A[g.pdiag[i]] += a
                    b[i] += a * (aqwe[1] + fp[9] * GRAV * (g.depth[i] - aq.depth))
                # wells
                for k in range(nw):
                    r = n + k
                    dr = g.pdiag[r]
                    if not w.on[k]:
                        A[dr] = 1.0
                        b[r] = w.bhp[k]
                        continue
                    if w.kind[k] > 0:
                        num = den = 0.0
                        for c in range(w.ptr[k], w.ptr[k + 1]):
                            if not w.open_[c]:
                                continue
                            i = w.cell[c]
                            if pk[i] <= x[r] + w.head[c] and w.mode[k] == 1:
                                continue
                            a = w.WI[c] * (Vc[i, 0] * lamw[i] / bw[i] + (Vc[i, 1] + rs[i] * Vc[i, 2]) * lamo[i] / bo[i]
                                           + Vc[i, 2] * lamg[i] / bg[i] + Vc[i, 3] * lams[i] / bs[i])
                            A[g.pdiag[i]] += a
                            A[w.colw[c]] -= a
                            b[i] += a * w.head[c]
                            if w.liqlim[k] == 1:
                                m = w.WI[c] * lamo[i] / bo[i]
                            else:
                                m = w.WI[c] * (lamw[i] / bw[i] + lamo[i] / bo[i])
                            num += m
                            den += m * w.head[c]
                            A[w.rowc[c]] = m
                        if w.mode[k] == 0 and num > 0:
                            # a well that has lost its liquid mobility cannot hold the rate: go to the pressure limit
                            # now, not after a solve with a meaningless bottom-hole pressure
                            est = -w.target[k] - den
                            for c in range(w.ptr[k], w.ptr[k + 1]):
                                est += A[w.rowc[c]] * pk[w.cell[c]]
                            if est / num < w.bhplim[k] - 60.0:
                                w.mode[k] = 1
                        if w.mode[k] == 1 or num <= 0:
                            for c in range(w.ptr[k], w.ptr[k + 1]):
                                A[w.rowc[c]] = 0.0
                            A[dr] = 1.0
                            b[r] = w.bhplim[k]
                        else:
                            A[dr] = -num
                            b[r] = w.target[k] + den
                    else:
                        num = den = 0.0
                        Q = 0.0
                        i0 = w.cell[w.ptr[k]]
                        Q = w.qw[k] * bw[i0] + w.qg[k] * bg[i0] + w.qs[k] * bs[i0]
                        vc = 0.0
                        for c in range(w.ptr[k], w.ptr[k + 1]):
                            if not w.open_[c]:
                                continue
                            i = w.cell[c]
                            m = w.WI[c] * (lamw[i] + lamo[i] + lamg[i] + lams[i])
                            # volume weights of the injected stream in this cell
                            v = (w.qw[k] * Vc[i, 0] + w.qg[k] * Vc[i, 2] + w.qs[k] * Vc[i, 3]) / max(Q, 1e-12)
                            a = m * v
                            A[g.pdiag[i]] += a
                            A[w.colw[c]] -= a
                            b[i] += a * w.head[c]
                            num += m
                            den += m * w.head[c]
                            A[w.rowc[c]] = -m
                        if w.mode[k] == 0 and num > 0:
                            est = Q - den
                            for c in range(w.ptr[k], w.ptr[k + 1]):
                                est -= A[w.rowc[c]] * pk[w.cell[c]]
                            if est / num > w.bhplim[k] + 200.0:
                                w.mode[k] = 1
                        if w.mode[k] == 1 or num <= 0:
                            for c in range(w.ptr[k], w.ptr[k + 1]):
                                A[w.rowc[c]] = 0.0
                            A[dr] = 1.0
                            b[r] = w.bhplim[k]
                        else:
                            A[dr] = num
                            b[r] = Q - den
                its = bicgstab(nd, g.rowptr, g.col, A, g.pdiag, b, x, lu, iw, W, tol, 150)
                stats[1] += abs(its)
                for tr in range(4):                  # breakdown: restart from a finite iterate
                    if its >= 0:
                        break
                    for i in range(nd):
                        if not np.isfinite(x[i]) or abs(x[i]) > 5e3 or tr == 1:
                            x[i] = pk[i] if i < n else w.bhp[i - n]
                    its = bicgstab(nd, g.rowptr, g.col, A, g.pdiag, b, x, lu, iw, W, tol, 150)
                    stats[1] += abs(its)
                if its < 0:
                    failed = True
                    break
                nit += 1
                # bottom-hole pressure limits
                switched = False
                for k in range(nw):
                    if not w.on[k]:
                        continue
                    r = n + k
                    if w.kind[k] > 0:
                        if w.mode[k] == 0 and x[r] < w.bhplim[k] - 1e-6:
                            w.mode[k] = 1
                            x[r] = w.bhplim[k]
                            switched = True
                        elif w.mode[k] == 1:
                            q = 0.0
                            for c in range(w.ptr[k], w.ptr[k + 1]):
                                i = w.cell[c]
                                dd = x[i] - x[r] - w.head[c]
                                if w.open_[c] and dd > 0:
                                    q += w.WI[c] * dd * (lamo[i] / bo[i] + (0.0 if w.liqlim[k] == 1 else lamw[i] / bw[i]))
                            if q > w.target[k] * 1.0005 + 1e-6:
                                w.mode[k] = 0
                                switched = True
                    else:
                        if w.mode[k] == 0 and x[r] > w.bhplim[k] + 1e-6:
                            w.mode[k] = 1
                            x[r] = w.bhplim[k]
                            switched = True
                        elif w.mode[k] == 1:
                            q = 0.0
                            i0 = w.cell[w.ptr[k]]
                            Q = w.qw[k] * bw[i0] + w.qg[k] * bg[i0] + w.qs[k] * bs[i0]
                            for c in range(w.ptr[k], w.ptr[k + 1]):
                                i = w.cell[c]
                                dd = x[r] + w.head[c] - x[i]
                                if w.open_[c] and dd > 0:
                                    q += w.WI[c] * dd * (lamw[i] + lamo[i] + lamg[i] + lams[i])
                            if q > Q * 1.0005:
                                w.mode[k] = 0
                                switched = True
                dpm = 0.0
                for i in range(n):
                    d = abs(x[i] - pk[i])
                    if not d <= dpm:            # also true for a non-finite value
                        dpm = d
                    pk[i] = min(max(x[i], pk[i] - 60.0), pk[i] + 60.0)
                # volume error caused by phases whose upstream cell changed during the solve
                everr[:] = 0.0
                for q in range(nc):
                    i, j = g.c1[q], g.c2[q]
                    dz = (g.depth[i] - g.depth[j]) * GRAV
                    dp = pk[i] - pk[j]
                    T = g.T[q]
                    f = dp - 0.5 * (rhow[i] + rhow[j]) * dz - (pc[i] - pc[j])
                    e = 0.0
                    if up[q, 0] != (i if f > 0 else j):
                        e += abs(f) * abs(lamw[i] - lamw[j])
                    f = dp - 0.5 * (rhoo[i] + rhoo[j]) * dz
                    if up[q, 1] != (i if f > 0 else j):
                        e += abs(f) * abs(lamo[i] - lamo[j])
                    f = dp - 0.5 * (rhog[i] + rhog[j]) * dz
                    if up[q, 2] != (i if f > 0 else j):
                        e += abs(f) * abs(lamg[i] - lamg[j])
                    f = dp - 0.5 * (rhos[i] + rhos[j]) * dz
                    if up[q, 3] != (i if f > 0 else j):
                        e += abs(f) * abs(lams[i] - lams[j])
                    e *= T * dt
                    everr[i] += e
                    everr[j] += e
                uperr = 0.0
                for i in range(n):
                    uperr = max(uperr, everr[i] / g.pv0[i])
                if not np.isfinite(dpm):
                    failed = True
                    break
                if not switched and dpm < 4.0 and uperr < 0.004:
                    break
            if failed and dt > 1e-3:
                dt *= 0.25
                dtfree = dt
                nrej += 1
                continue
            if failed:                      # smallest step reached: freeze the pressure for this step
                stats[3] += 1
                for i in range(n):
                    pk[i] = st.p[i]
                    x[i] = st.p[i]
                for k in range(nw):
                    x[n + k] = w.bhp[k]
            # ---------------- explicit transport with the new pressure field
            dN[:] = 0.0
            dM[:] = 0.0
            qout[:] = 0.0
            if thermal:
                dH[:] = 0.0
            for q in range(nc):
                i, j = g.c1[q], g.c2[q]
                dz = (g.depth[i] - g.depth[j]) * GRAV
                dp = pk[i] - pk[j]
                T = g.T[q]
                f = T * (dp - 0.5 * (rhow[i] + rhow[j]) * dz - (pc[i] - pc[j]))
                u = i if f > 0 else j
                fr = f * lamw[u]
                fl = fr / bw[u]
                fw_ = fr
                tot = fr
                qout[u] += abs(fr)
                dN[i, 0] -= fl; dN[j, 0] += fl
                for k in range(NT):
                    c = conc[u, k]
                    if c != 0.0:
                        z = fl * c
                        if k == POLY:
                            z /= 1 - rp[31]
                        dM[i, k] -= z; dM[j, k] += z
                if thermal:
                    h = fl * fp[9] * 4.1 * st.T[u]
                    dH[i] -= h; dH[j] += h
                f = T * (dp - 0.5 * (rhoo[i] + rhoo[j]) * dz)
                u = i if f > 0 else j
                fr = f * lamo[u]
                fl = fr / bo[u]
                tot += fr
                qout[u] += abs(fr)
                dN[i, 1] -= fl; dN[j, 1] += fl
                z = fl * rs[u]
                dN[i, 2] -= z; dN[j, 2] += z
                if thermal:
                    h = fl * fp[8] * 2.1 * st.T[u]
                    dH[i] -= h; dH[j] += h
                f = T * (dp - 0.5 * (rhog[i] + rhog[j]) * dz)
                u = i if f > 0 else j
                if lamg[u] > 0:
                    fr = f * lamg[u]
                    fl = fr / bg[u]
                    tot += fr
                    qout[u] += abs(fr)
                    dN[i, 2] -= fl; dN[j, 2] += fl
                f = T * (dp - 0.5 * (rhos[i] + rhos[j]) * dz)
                u = i if f > 0 else j
                if lams[u] > 0:
                    fr = f * lams[u]
                    fl = fr / bs[u]
                    tot += fr
                    qout[u] += abs(fr)
                    dN[i, 3] -= fl; dN[j, 3] += fl
                flst[q, 0] = fw_
                flst[q, 1] = tot
            qaq = 0.0
            for q in range(len(aq.cell)):
                i = aq.cell[q]
                f = aq.J * aq.alpha[q] / bw[i] * (aqwe[1] + fp[9] * GRAV * (g.depth[i] - aq.depth) - pk[i])
                dN[i, 0] += f
                qaq += f
                if f > 0:
                    dM[i, SALT] += f * fp[14]
                    if thermal:
                        dH[i] += f * fp[9] * 4.1 * Tr
                else:
                    qout[i] -= f * bw[i]
                    for k in range(NT):
                        dM[i, k] += f * conc[i, k]
                    if thermal:
                        dH[i] += f * fp[9] * 4.1 * st.T[i]
            for k in range(nw):
                qwell[k, :] = 0.0
                cw_out[k, :] = 0.0
                if not w.on[k]:
                    continue
                bh = x[n + k]
                if w.kind[k] > 0:
                    for c in range(w.ptr[k], w.ptr[k + 1]):
                        i = w.cell[c]
                        dd = pk[i] - bh - w.head[c]
                        qconn[c, :] = 0.0
                        if not w.open_[c] or dd <= 0:
                            continue
                        a = w.WI[c] * dd
                        q0 = a * lamw[i] / bw[i]
                        q1 = a * lamo[i] / bo[i]
                        q2 = a * lamg[i] / bg[i] + q1 * rs[i]
                        q3 = a * lams[i] / bs[i]
                        qout[i] += a * (lamw[i] + lamo[i] + lamg[i] + lams[i])
                        dN[i, 0] -= q0; dN[i, 1] -= q1; dN[i, 2] -= q2; dN[i, 3] -= q3
                        qwell[k, 0] += q0; qwell[k, 1] += q1; qwell[k, 2] += q2; qwell[k, 3] += q3
                        qconn[c, 0], qconn[c, 1], qconn[c, 2], qconn[c, 3] = q0, q1, q2, q3
                        for m in range(NT):
                            z = q0 * conc[i, m]
                            dM[i, m] -= z
                            cw_out[k, m] += z
                        if thermal:
                            dH[i] -= (q0 * fp[9] * 4.1 + q1 * fp[8] * 2.1) * st.T[i]
                else:
                    s = 0.0
                    for c in range(w.ptr[k], w.ptr[k + 1]):
                        i = w.cell[c]
                        dd = bh + w.head[c] - pk[i]
                        qconn[c, :] = 0.0
                        if w.open_[c] and dd > 0:
                            qconn[c, 0] = w.WI[c] * dd * (lamw[i] + lamo[i] + lamg[i] + lams[i])
                            s += qconn[c, 0]
                    i0 = w.cell[w.ptr[k]]
                    Q = w.qw[k] * bw[i0] + w.qg[k] * bg[i0] + w.qs[k] * bs[i0]
                    if s <= 0 or Q <= 0:
                        continue
                    # rate-controlled wells deliver exactly the surface target
                    sc = 1.0 / s if w.mode[k] == 0 else 1.0 / Q
                    for c in range(w.ptr[k], w.ptr[k + 1]):
                        i = w.cell[c]
                        f = qconn[c, 0] * sc
                        if f <= 0:
                            continue
                        q0, q2, q3 = f * w.qw[k], f * w.qg[k], f * w.qs[k]
                        dN[i, 0] += q0; dN[i, 2] += q2; dN[i, 3] += q3
                        qwell[k, 0] -= q0; qwell[k, 2] -= q2; qwell[k, 3] -= q3
                        qconn[c, 0], qconn[c, 2], qconn[c, 3] = -q0, -q2, -q3
                        for m in range(NT):
                            dM[i, m] += q0 * w.conc[k, m]
                        if thermal:
                            dH[i] += q0 * fp[9] * 4.1 * w.Tinj[k]
            # ---------------- acceptance
            bad = False
            cmax = 0.0
            for i in range(n):
                for k in range(4):
                    v = st.N[i, k] + dt * dN[i, k]
                    if v < -1e-6 * g.pv0[i]:
                        bad = True
                r = qout[i] * dfm[i] / g.pv0[i] * dt
                if r > cmax:
                    cmax = r
            vmax = 0.0
            for i in range(n):
                No, Ng = st.N[i, 1] + dt * dN[i, 1], st.N[i, 2] + dt * dN[i, 2]
                pb = _pb(tab_, max(Ng, 0.0) / No) if No > 1e-9 else 0.0
                v = fluid_volume(tab_, fp, pk[i], st.N[i, 0] + dt * dN[i, 0], No, Ng, st.N[i, 3] + dt * dN[i, 3], pb)
                e = abs(v / (g.pv0[i] * np.exp(fp[6] * (pk[i] - fp[5]))) - 1)
                if not np.isfinite(e):
                    bad = True
                elif e > vmax:
                    vmax = e
            if (bad or not cmax <= 1.6 * cfl or (not vmax <= 0.03 and dt > 0.05)) and dt > 2e-3:
                f = 0.5
                if cmax > 1.6 * cfl:
                    f = max(0.1, 0.9 * cfl / cmax)
                dt *= f
                dtfree = dt
                nrej += 1
                continue
            accepted = True
            for q in range(nc):
                flux[q, 0] += flst[q, 0] * dt
                flux[q, 1] += flst[q, 1] * dt
        # ---------------- commit
        for i in range(n):
            st.p[i] = pk[i]
            for k in range(4):
                v = st.N[i, k] + dt * dN[i, k]
                st.N[i, k] = v if v > 0 else 0.0
            for k in range(NT):
                v = st.M[i, k] + dt * dM[i, k]
                st.M[i, k] = v if v > 0 else 0.0
            # viscous capillary-number group k|grad phi| of the cell (N/m2.m2 -> mN/m units)
            lt = lamw[i] + lamo[i] + lamg[i] + lams[i]
            uD = 0.5 * qout[i] / g.area_f[i]                     # m/day
            st.aqW[i] = uD / 86400.0 / max(lt, 1e-4) * 1e-3 * 1e3   # u/lambda in Pa.m -> mN/m
        if thermal:
            for i in range(n):
                cT = (opt[3] * (g.vb[i] - g.pv0[i]) + st.N[i, 0] * fp[9] * 4.1 + st.N[i, 1] * fp[8] * 2.1)
                h = st.ce[i] * st.T[i] + dt * dH[i]
                Tn = h / cT
                # Vinsome-Westerveld heat loss through cap and base rock
                for side in range(2):
                    ar = g.top[i] if side == 0 else g.bot[i]
                    if ar <= 0:
                        continue
                    # the cap-rock profile is linear in the new face temperature, so the loss is taken implicitly
                    # (an explicit loss is unstable in thin cells with little heat content)
                    tho = st.loss_p[i, side]
                    kap, lamr = opt[5], opt[4]
                    d = 0.5 * np.sqrt(kap * (st.loss_I[i, 2 + side] + dt))
                    st.loss_I[i, 2 + side] += dt
                    kd = kap * dt
                    p1 = (kd / d - d ** 3 / kd) / (3 * d * d + kd)
                    p0 = (st.loss_I[i, side] + d ** 3 * tho / kd) / (3 * d * d + kd)
                    L = lamr * ar * dt
                    th = (cT * (Tn - Tr) + L * p0) / (cT + L * (1 / d - p1))
                    pp = p0 + p1 * th
                    qq = (2 * pp * d - th + d * d * (th - tho) / kd) / (2 * d * d)
                    st.loss_I[i, side] = th * d + pp * d * d + 2 * qq * d ** 3
                    st.loss_p[i, side] = th
                    Tn = Tr + th
                st.T[i] = Tn
                st.ce[i] = cT
        update_saturations(n, st, tab, fp, vols)
        ev = 0.0
        for i in range(n):
            e = abs(vols[i] / (g.pv0[i] * np.exp(fp[6] * (st.p[i] - fp[5]))) - 1)
            if e > ev:
                ev = e
        stats[2] = max(stats[2], ev)
        aqwe[0] += qaq * dt
        aqwe[1] = aq.pa0 * (1 - aqwe[0] / aq.Wei) if aq.Wei > 0 else aq.pa0
        acc[7] += qaq * dt
        for k in range(nw):
            w.bhp[k] = x[n + k]
            if not w.on[k]:
                wrate[k, :] = 0
                continue
            for m in range(4):
                wrate[k, m] = qwell[k, m]
                if w.kind[k] > 0:
                    wacc[k, m] += qwell[k, m] * dt
                    acc[m] += qwell[k, m] * dt
            if w.kind[k] > 0:
                for m in range(NT):
                    wacc[k, 10 + m] += cw_out[k, m] * dt
            if w.kind[k] < 0:
                wacc[k, 4] -= qwell[k, 0] * dt; acc[4] -= qwell[k, 0] * dt
                wacc[k, 5] -= qwell[k, 2] * dt; acc[5] -= qwell[k, 2] * dt
                wacc[k, 6] -= qwell[k, 3] * dt; acc[6] -= qwell[k, 3] * dt
                for m in range(3):
                    wacc[k, 7 + m] -= qwell[k, 0] * w.conc[k, m] * dt
            for c in range(w.ptr[k], w.ptr[k + 1]):
                for m in range(4):
                    W[8][c * 4 + m] += qconn[c, m] * dt
            # wellbore gradient for the next step
            if w.kind[k] > 0:
                num = den = 0.0
                for c in range(w.ptr[k], w.ptr[k + 1]):
                    i = w.cell[c]
                    num += qconn[c, 0] * bw[i] * rhow[i] + qconn[c, 1] * bo[i] * rhoo[i]
                    den += qconn[c, 0] * bw[i] + qconn[c, 1] * bo[i]
                    fg = qconn[c, 2] - qconn[c, 1] * rs[i]
                    if fg > 0:
                        num += fg * bg[i] * rhog[i]
                        den += fg * bg[i]
                    num += qconn[c, 3] * bs[i] * rhos[i]
                    den += qconn[c, 3] * bs[i]
                rho = num / den if den > 0 else 800.0
            else:
                i0 = w.cell[w.ptr[k]]
                vw, vg, vs = w.qw[k] * bw[i0], w.qg[k] * bg[i0], w.qs[k] * bs[i0]
                rho = (vw * rhow[i0] + vg * rhog[i0] + vs * rhos[i0]) / max(vw + vg + vs, 1e-9)
            for c in range(w.ptr[k], w.ptr[k + 1]):
                w.head[c] = rho * GRAV * (g.depth[w.cell[c]] - g.depth[w.cell[w.ptr[k]]])
        t += dt
        stats[0] += 1
        dt = dtfree * 1.6
    stats[4] += nrej
    return dtfree

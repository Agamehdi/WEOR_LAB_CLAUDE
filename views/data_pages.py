"""data_pages.py - overview, geology, fluids, history, history matching."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dataclasses import asdict, replace
from plotly.subplots import make_subplots

from weor import diagnostics as G, fluids as FL, geology as geo, hm
from weor.model import I, P

from . import common as U
from .common import T, V, plot, kpis, head, note, num, table, nf


# ================================================================== overview
def home():
    k = U.key(); c = U.case(k); o = c.obs
    b, prm, m = U.best_model(k)
    R = U.runs(k)
    head("WEOR Lab · " + "Waterflooding and enhanced oil recovery research complex",
         "Geological model → history → calibration → forecast → optimisation → uncertainty, in one tool, with actual simulations.")
    dt = np.diff(np.r_[0, o.t])
    Np = (o.qo.sum(1) * dt).sum()
    lq, w = o.liq[-1].sum(), o.qw[-1].sum()
    kpis([("Oil in place", nf(m.stoiip / 1e6, 1), "mln m³", "selected model", V.C("oil")),
          ("Produced", nf(Np / 1e6, 2), "mln m³", f"RF {Np / m.stoiip * 100:.1f}%", V.C("oil")),
          ("Current oil rate", nf(o.qo[-1].sum(), 0), "m³/" + "d", f"{int((o.liq[-1] > 0).sum())} " + "producers", V.C("oil")),
          ("Water cut", nf(100 * w / lq, 1), "%", "end of history", V.C("water")),
          ("Water injected", nf((o.inj.sum(1) * dt).sum() / 1e6, 1), "mln m³", f"{int((o.inj[-1] > 0).sum())} " + "injectors", V.C("inj")),
          ("Strategies ready", str(len(R)), "", "20-year forecasts", V.C("accent"))])
    a, bb = st.columns([1.55, 1])
    with a:
        r = c.grid
        plot(V.reservoir3d(r, m.so0, "so", c.wells, height=520, title="Initial oil saturation", cmin=0, cmax=0.8, edges=False), "home3d")
    with bb:
        if R:
            base = U.base_of(R)
            d = sorted(((n, (x.cum["qo"][-1] - base.cum["qo"][-1]) / x.stoiip * 100) for n, x in R.items() if x is not base), key=lambda z: -z[1])[:12]
            plot(V.hbar([x[0] for x in d], [x[1] for x in d], "Incremental recovery vs base (top 12)", "% of OOIP", height=520, fmt="+.1f"))
    st.markdown('<div class="flow">' + "".join(f"<div><b>{i}. {t}</b><span>{s}</span></div>" for i, (t, s) in enumerate([
        ("Geological model", "Anticline, faults, layers, well logs"),
        ("History", "14 years, observation points, Chan, Hall, CRM"),
        ("Calibration", "ES-MDA ensemble, last 2 years blind"),
        ("Forecast", "Patterns, WAG, SWAG, CO₂, polymer, ASP, hot water"),
        ("Optimisation", "Surrogate (GP), EnOpt, Sobol indices"),
        ("Uncertainty", "P10/P50/P90 and test on the reference field")], 1)) + "</div>", unsafe_allow_html=True)
    note("The fields are synthetic models built for this study: observation points are the reference model's output with measurement error added.")


# ================================================================== geology
def _models(k):
    b, prm, m = U.best_model(k)
    return {"best": "Calibrated model", "prior": "Prior model", "truth": "Reference (hidden truth)"}


@st.cache_resource(show_spinner=False)
def _rock(k, which):
    c = U.case(k); d = U.H(k)
    if which == "truth":
        r = c.truth_rock(); return dict(k=r.kx, poro=r.poro, ntg=r.ntg)
    p = d["post"][hm.best_member(d)] if which == "best" else d["prior"][0]
    return dict(k=np.exp(p.lnk), poro=p.poro, ntg=c.ntg())


def geology():
    k = U.key(); c = U.case(k); g = c.grid; s = c.fs
    head("Geological model", f"{s.name} · {g.nx}×{g.ny}×{g.nz} · {g.n} " + "active cells" + f" · {'OWC'} {s.owc:.0f} m" + (f" · {'GOC'} {s.goc:.0f} m" if s.goc > 0 else ""))
    t1, t2, t3, t4 = st.tabs(["3D structure", "Maps and sections", "Well logs", "Statistics and inputs"])
    M = _models(k)
    with t1:
        a = st.columns([1.2, 1, 1, 1, 0.9])
        w = a[0].selectbox("Model", list(M), format_func=M.get, key=U.lk("g_m"))
        pr = a[1].selectbox("Property", ["k", "poro", "ntg", "depth", "layer"], format_func=V.pname, key=U.lk("g_p"))
        ly = a[2].slider("Layers", 1, g.nz, (1, g.nz), key="g_l")
        cut = a[3].slider("Cut-away (Y row)", 0, g.ny - 2, 0, key="g_c")
        zx = a[4].slider("Vertical scale", 2, 14, 7, key="g_z")
        rk = _rock(k, w)
        v = {"depth": c.grid.depth[g.active], "layer": g.ijk[:, 2] + 1.0}.get(pr)
        v = rk[pr] if v is None else v
        vis = g.active.copy(); vis[:, :, :ly[0] - 1] = False; vis[:, :, ly[1]:] = False; vis[:, :cut] = False
        plot(V.reservoir3d(g, v, pr, c.wells, vis, log=pr == "k", zx=zx, height=660, owc=True), "geo3d")
        note("Layers are displaced across the faults, so flow between different layers is computed too (non-neighbour connections).")
    with t2:
        a = st.columns([1.2, 1, 1, 1])
        w = a[0].selectbox("Model", list(M), format_func=M.get, key=U.lk("g_m2"))
        pr = a[1].selectbox("Property", ["k", "poro", "ntg", "depth"], format_func=V.pname, key=U.lk("g_p2"))
        kk = a[2].selectbox("Layer", range(g.nz), format_func=lambda i: s.layers[i].name, key=U.lk("g_k2"))
        ax = a[3].segmented_control("Section", ["x", "y"], default="x", format_func=lambda x: "Along" if x == "x" else "Across", key="g_ax", required=True)
        rk = _rock(k, w); v = rk[pr] if pr != "depth" else g.depth[g.active]
        lg = pr == "k"
        q = np.log10(np.maximum(v, 1e-3)) if lg else v
        lo, hi = np.percentile(q, 1), np.percentile(q, 99)
        n = g.ny if ax == "x" else g.nx
        x1, x2 = st.columns(2)
        with x1:
            plot(V.map2d(g, g.full(v)[:, :, kk], pr, c.wells, lg, lo, hi, 470, f"{V.pname(pr)} · {s.layers[kk].name}"))
        with x2:
            ix = st.slider("Section position", 1, n, n // 2, key="g_ix_" + ax) - 1
            plot(V.section(g, v, pr, ax, ix, lg, lo, hi, c.wells, 410, V.pname(pr)))
    with t3:
        L = c.logs()
        cols = st.multiselect("Wells", [w.name for w in c.wells], [w.name for w in c.wells[:4]], key="g_w")
        ws = [w for w in c.wells if w.name in cols][:6]
        if ws:
            fig = make_subplots(rows=1, cols=2 * len(ws), shared_yaxes=False, horizontal_spacing=0.026,
                                subplot_titles=sum([[f"{w.name} · φ", "k, mD"] for w in ws], []))
            for q, w in enumerate(ws):
                i, j = w.ij
                rng = np.random.default_rng(i * 97 + j)
                z, ph, kk_ = [], [], []; ul = U.units.of_label("m")
                for kz in range(g.nz):
                    n_ = np.nonzero((L["i"] == i) & (L["j"] == j) & (L["layer"] == kz))[0]
                    if len(n_):
                        z0, z1 = g.zc[i, j, kz].mean(), g.zc[i, j, kz + 1].mean()
                        z += [z0, z1]; ph += [L["poro"][n_[0]]] * 2; kk_ += [np.exp(L["lnk"][n_[0]])] * 2
                z = [float(U.units.val("m", x)) for x in z]; um = ul.label if ul else "m"
                fig.add_trace(go.Scatter(x=ph, y=z, mode="lines", line=dict(color=V.C("cat")[2], width=2), fill="tozerox", fillcolor=V.rgba(V.C("cat")[2], .18), hovertemplate=f"φ %{{x:.3f}}, %{{y:.0f}} {um}<extra></extra>"), 1, 2 * q + 1)
                fig.add_trace(go.Scatter(x=kk_, y=z, mode="lines", line=dict(color=V.C("cat")[3], width=2), hovertemplate=f"k %{{x:.0f}} mD, %{{y:.0f}} {um}<extra></extra>"), 1, 2 * q + 2)
                for cc in (1, 2):
                    fig.update_yaxes(range=[max(z) + 4, min(z) - 4], showticklabels=cc == 1, row=1, col=2 * q + cc)
                fig.update_xaxes(range=[0, 0.33], nticks=3, row=1, col=2 * q + 1); fig.update_xaxes(type="log", range=[0, 3.6], row=1, col=2 * q + 2)
            plot(V.layout(fig, None, 520, legend=False, hover="closest"))
        note("Layer-average logs. The calibrated models know the reference field only at these wells.")
    with t4:
        x1, x2 = st.columns(2)
        rb, rt = _rock(k, "best"), _rock(k, "truth")
        with x1:
            plot(V.hist_compare([("Calibrated", np.log10(rb["k"]), V.C("cat")[0]), ("Reference", np.log10(rt["k"]), V.C("cat")[1])], "log₁₀ k, mD", "Permeability distribution"))
        sand = np.array([l.ntg > .4 for l in s.layers])[g.ijk[:, 2]]
        C_, F, Lc = G.lorenz_static(rb["k"][sand], rb["poro"][sand], g.dz[g.active][sand])
        with x2:
            fig = V.lines([("Model", C_[::20], F[::20], V.C("accent"), None), ("Homogeneous", [0, 1], [0, 1], V.C("muted"), "dot")], "Storage capacity", "Flow capacity",
                          f"Lorenz plot · Lc = {Lc:.2f} · Dykstra–Parsons V = {G.dykstra_parsons(rb['k'][sand]):.2f}", 300)
            plot(fig)
        x1, x2 = st.columns(2)
        with x1:
            st.markdown("**" + "Layers" + "**")
            table(pd.DataFrame([dict(zip(["Layer", "Unit", "h, m", "φ", "k, mD", "NTG"], (l.name, l.unit, l.h, l.poro, l.perm, l.ntg))) for l in s.layers]))
        with x2:
            st.markdown("**" + "Faults" + "**")
            table(pd.DataFrame([{"Name": f.name, "Strike": "across" if f.axis == "x" else "along", "Max throw, m": f.throw, "Prior transmissibility": f.mult} for f, _ in g.fault_lines]))
            st.markdown("**" + "General" + "**")
            gen = [("Crest, m", g.zc[g.active.any(2)][:, 0].min()), ("OWC, m", s.owc), ("GOC, m", s.goc if s.goc > 0 else None), ("Initial pressure, bar", s.pi),
                   ("Temperature, °C", s.temp), ("kv/kh", s.kvkh), ("Cell (X), m", s.dx), ("Cell (Y), m", s.dy)]
            table(pd.DataFrame([{"Parameter": U.units.lab(a_), "Value": "–" if v_ is None else f"{U.units.val(a_, v_):.0f}" if v_ > 2 else f"{v_:g}"} for a_, v_ in gen]))


# ================================================================== fluids
def fluids():
    k = U.key(); c = U.case(k); _, prm, m = U.best_model(k)
    f, rf, tab, fp = c.fluid, m.rf, m.tab, m.fp
    head("Fluid and rock properties", f"{f.api:.0f}°API · Rs {f.rsi:.0f} m³/m³ · Pb {m.pvtinfo['pb']:.0f} bar · {f.temp:.0f} °C")
    t1, t2, t3, t4 = st.tabs(["PVT", "Relative permeability", "EOR mechanisms", "Fractional flow"])
    p = np.linspace(20, 450, 120)
    rs = np.minimum(np.interp(p, m.pvtinfo["p"], tab[:, 0]), m.rsi)
    bo, mu = FL.oil_props(tab, fp, rs, p)
    ip = lambda q: np.interp(p, m.pvtinfo["p"], tab[:, q])
    with t1:
        fig = make_subplots(rows=2, cols=3, subplot_titles=["Rs, m³/m³", "Bo, m³/m³", "Oil viscosity, cP", "Bg, m³/m³", "Gas and CO₂ viscosity, cP", "CO₂ density, kg/m³"], vertical_spacing=.2, horizontal_spacing=.07)
        tb = FL.solvent_table("co2", f.temp, p)
        for q, (y, col, nm) in enumerate([(rs, V.C("oil"), "Rs"), (bo, V.C("oil"), "Bo"), (mu, V.C("oil"), "μo"), (ip(3), V.C("gas"), "Bg"), (ip(4), V.C("gas"), "Gas"), (tb[0], V.C("solv"), "CO₂")]):
            r_, c_ = q // 3 + 1, q % 3 + 1
            fig.add_trace(V.line(p, y, nm, col, showlegend=q == 4), r_, c_)
            fig.add_shape(type="line", x0=m.pvtinfo["pb"], x1=m.pvtinfo["pb"], y0=0, y1=1, yref="y domain", line=dict(color=V.C("muted"), dash="dot", width=1), row=r_, col=c_)
        fig.add_trace(V.line(p, tb[1], "CO₂", V.C("solv")), 2, 2)
        fig.update_xaxes(title="Pressure, bar")
        plot(V.layout(fig, None, 560))
        note("Dotted line: bubble point. Oil: Standing, Beggs–Robinson. Gas: Dranchuk–Abou-Kassem, Lee. CO₂, N₂, CH₄: reference equations of state (CoolProp).")
    s = np.linspace(rf.swc, 1 - rf.sorw, 80)
    kr = lambda sor, krwe, nw, now: (krwe * ((s2 - rf.swc) / (1 - rf.swc - sor)) ** nw, rf.kroe * ((1 - s2 - sor) / (1 - rf.swc - sor)) ** now)
    with t2:
        x1, x2 = st.columns(2)
        s2 = s; a, b = kr(rf.sorw, rf.krwe, rf.nw, rf.now)
        with x1:
            plot(V.lines([("krw", s, a, V.C("water"), None), ("krow", s, b, V.C("oil"), None)], "Sw", "kr", "Water–oil (calibrated)"))
        sg = np.linspace(0, 1 - rf.swc - rf.sorg, 80)
        krg = rf.krge * np.clip((sg - rf.sgc) / (1 - rf.swc - rf.sorg - rf.sgc), 0, 1) ** rf.ng
        kog = rf.kroe * np.clip((1 - rf.swc - sg - rf.sorg) / (1 - rf.swc - rf.sorg), 0, 1) ** rf.nog
        sh = sg[-1]; sgr = rf.sgc + (sh - rf.sgc) / (1 + rf.land * (sh - rf.sgc)); d = np.maximum(sg - sgr, 0)
        gi = rf.sgc + .5 * (d + np.sqrt(d * d + 4 * d / rf.land)); ki = np.where(sg > sgr, rf.krge * np.clip((gi - rf.sgc) / (sh - rf.sgc), 0, 1) ** rf.ng, 0)
        with x2:
            plot(V.lines([("krg " + "(drainage)", sg, krg, V.C("gas"), None), ("krg " + "(imbibition, Land)", sg, ki, V.C("gas"), "dash"), ("krog", sg, kog, V.C("oil"), None)], "Sg", "kr", "Gas–oil and WAG hysteresis"))
        x1, x2 = st.columns(2)
        with x1:
            se = np.linspace(.03, 1, 80)
            plot(V.lines([("Pc", rf.swc + (1 - rf.swc) * se, rf.pc_entry * (se ** -.5 - 1), V.C("pres"), None)], "Sw", "Pc, bar", "Capillary pressure", 320))
        with x2:
            kx = np.exp(prm.lnk)
            i = np.random.default_rng(0).choice(len(kx), 1500)
            plot(V.scatter(kx[i], m.swc[i], "k, mD", "Swc", "Connate water vs permeability", height=320, size=5).update_xaxes(type="log"))
    with t3:
        x1, x2 = st.columns(2)
        cp = np.linspace(0, 2.5, 80)
        with x1:
            plot(V.lines([(f"{sal:g} " + "g/l", cp, fp[4] * (1 + (rf.fh1 * cp + rf.fh2 * cp ** 2 + rf.fh3 * cp ** 3) * (sal / rf.sal_ref) ** rf.sal_exp), V.C("cat")[q], None) for q, sal in enumerate((1, 13, 60))],
                         "Polymer, kg/m³", "μw, cP", "Polymer viscosity (Flory–Huggins)"))
        with x2:
            nc = np.linspace(-8, -1, 100)
            plot(V.lines([("Sorw", nc, rf.sorw * (1 - np.clip((nc - rf.nc_lo) / (rf.nc_hi - rf.nc_lo), 0, 1)), V.C("oil"), None)], "log₁₀ Nc", "Sorw", "Surfactant: capillary desaturation"))
        x1, x2 = st.columns(2)
        with x1:
            sa = np.linspace(0, 15, 100); F = np.clip((rf.ls_hi - sa) / (rf.ls_hi - rf.ls_lo), 0, 1)
            plot(V.lines([("Sorw", sa, rf.sorw - rf.ls_dsor * F, V.C("water"), None)], "Injected salinity, g/l", "Sorw", "Low-salinity effect", 340))
        with x2:
            Tt = np.linspace(20, 160, 80)
            _, muo = FL.oil_props(tab, fp, m.rsi, c.fs.pi)
            plot(V.lines([("Oil", Tt, float(muo) * np.exp(fp[13] * (1 / (Tt + 273.15) - 1 / (fp[12] + 273.15))), V.C("oil"), None), ("Water", Tt, FL.water_visc(Tt, f.salinity), V.C("water"), None)], "T, °C", "μ, cP", "Viscosity vs temperature", 340, logy=True))
        note("Chemical parameters are typical literature-range values, not laboratory data. Replace them with your own core experiments.")
    with t4:
        st.caption("Buckley–Leverett and Welge: how polymer and low salinity change fractional flow")
        _, muo = FL.oil_props(tab, fp, m.rsi, c.fs.pi)
        a = st.columns(3)
        cc = num(a[0], "slider", "Polymer, kg/m³", 0.0, 2.5, 1.2, .1, key="fl_cp"); mo = a[1].slider("μo, cP", 0.3, 60.0, float(np.round(muo, 1)), .1)
        mult = 1 + (rf.fh1 * cc + rf.fh2 * cc ** 2 + rf.fh3 * cc ** 3) * (13 / rf.sal_ref) ** rf.sal_exp
        out, PV_, rows = [], [], []
        for q, (nm, sor, ke, mw) in enumerate([("Sea water", rf.sorw, rf.krwe, fp[4]), ("Polymer", rf.sorw, rf.krwe, fp[4] * mult), ("Low salinity", rf.sorw - rf.ls_dsor, rf.krwe * rf.ls_krw, fp[4])]):
            s2 = np.linspace(rf.swc, 1 - sor, 400); kw, ko = kr(sor, ke, rf.nw, rf.now)
            fw = (kw / mw) / (kw / mw + ko / mo)
            out.append((nm, s2, fw, V.C("cat")[q], None))
            sl = (fw[1:]) / (s2[1:] - s2[0]); i = int(np.argmax(sl)) + 1
            df = np.gradient(fw, s2); Qi = 1 / np.maximum(df[i:], 1e-9); Sav = s2[i:] + (1 - fw[i:]) * Qi
            Ed = (Sav - rf.swc) / (1 - rf.swc)
            PV_.append((nm, np.r_[0, Qi], np.r_[0, Ed], V.C("cat")[q], None))
            rows.append({"Agent": nm, "Swf": round(s2[i], 3), "fwf": round(fw[i], 3), "Breakthrough, PV": round(1 / sl.max(), 3), "Ed @ 1 PV": round(float(np.interp(1, np.r_[0, Qi], np.r_[0, Ed])), 3),
                         "M": round((ke / mw) / (rf.kroe / mo), 2)})
        x1, x2 = st.columns(2)
        with x1:
            plot(V.lines(out, "Sw", "fw", "Fractional flow"))
        with x2:
            fig = V.lines(PV_, "Pore volumes injected", "Ed", "Displacement efficiency"); fig.update_xaxes(range=[0, 3]); plot(fig)
        table(pd.DataFrame(rows))


# ================================================================== history
def history():
    k = U.key(); c = U.case(k); o = c.obs; dd = U.dates(k, o.t); m, r = U.best_history(k)
    head("History and engineering analysis", "2012–2025: 14 years of production and injection with observation points")
    t = st.tabs(["Field", "Wells", "Water diagnostics", "Connectivity (CRM)", "Decline", "Data table"])
    kp = [q for q, w in enumerate(c.wells) if w.kind == P]; ki = [q for q, w in enumerate(c.wells) if w.kind == I]
    lq = o.liq.sum(1)
    gg = np.nansum(np.where(np.isfinite(o.gor), o.gor * o.qo, 0), 1) / np.maximum(np.where(np.isfinite(o.gor), o.qo, 0).sum(1), 1e-9)
    ob = dict(qo=o.qo.sum(1), qw=o.qw.sum(1), wct=100 * o.qw.sum(1) / np.maximum(lq, 1e-9), gor=np.where(gg > 0, gg, np.nan), wi=o.inj.sum(1), pavg=None)
    with t[0]:
        sim = dict(qo=r.f("qo"), qw=r.f("qw"), wct=100 * r.wct, gor=r.gor, wi=r.f("wi"), pavg=r.pavg)
        plot(V.field_panels([dd], [("Calibrated model", sim, V.C("accent"), None)], ob, split=dd[c.cs.n_hist - c.cs.n_blind - 1]))
        note("The last two years, right of the dotted line, were not used in calibration.")
    with t[1]:
        a = st.columns([1, 3])
        n = a[0].selectbox("Well", o.wells, key=U.lk("h_w")); q = o.wells.index(n); isp = c.wells[q].kind == P
        if isp:
            fig = make_subplots(rows=2, cols=2, shared_xaxes=True, vertical_spacing=.1, horizontal_spacing=.08, subplot_titles=["Oil, m³/d", "Water cut, %", "GOR, m³/m³", "Bottom-hole pressure, bar"])
            D = [(np.where(o.liq[:, q] > 0, o.qo[:, q], np.nan), r.rate["qo"][:, q], V.C("oil")), (100 * o.wct[:, q], 100 * r.wwct()[:, q], V.C("water")), (o.gor[:, q], r.wgor()[:, q], V.C("gas")), (o.bhp[:, q], r.bhp[:, q], V.C("pres"))]
        else:
            fig = make_subplots(rows=1, cols=2, horizontal_spacing=.08, subplot_titles=["Injection, m³/d", "Bottom-hole pressure, bar"])
            D = [(o.inj[:, q], r.rate["wi"][:, q], V.C("water")), (o.bhp[:, q], r.bhp[:, q], V.C("pres"))]
        for i, (y, s, col) in enumerate(D):
            fig.add_trace(V.dots(dd, y, "Observed", size=5.5, showlegend=i == 0, legendgroup="o"), i // 2 + 1, i % 2 + 1)
            fig.add_trace(V.line(dd, s, "Model", V.C("accent"), 2.2, showlegend=i == 0, legendgroup="m"), i // 2 + 1, i % 2 + 1)
        plot(V.layout(fig, n, 600 if isp else 380))
    with t[2]:
        x1, x2 = st.columns(2)
        with x1:
            n = st.selectbox("Producer", [o.wells[q] for q in kp], key=U.lk("h_c")); q = o.wells.index(n)
            z = G.chan(o.t, o.qo[:, q], o.qw[:, q])
            if z:
                fig = V.lines([], "Producing time, days", "WOR · dWOR/dt", f"Chan plot · {n}", 420, "closest", True, True, marks=[("WOR", z[0], z[1], V.C("water"), 6), ("WOR derivative", z[0], z[2], V.C("cat")[1], 6)], legend=True)
                plot(fig)
            note("A rising derivative indicates channelling; a falling derivative indicates coning.")
        with x2:
            st.write(""); st.write("")
            H_ = [(o.wells[q], G.hall(o.t, o.inj[:, q], o.bhp[:, q], float(np.median(r.pavg[60:])))) for q in ki]
            H_ = [h for h in H_ if h[1] is not None]
            plot(V.lines([(n_, h[0] / 1e3, h[1] / 1e3, V.C("cat")[i], None) for i, (n_, h) in enumerate(H_)], "Cumulative injection, 10³ m³", "∫(Pwf−Pr)dt, 10³ bar·" + "d", "Hall plot: injectors", 420))
            note("A straight line means stable injectivity; upward bending means plugging, downward means fracturing.")
        dt = np.diff(np.r_[0, o.t]); vr = r.f("wi") * m.fp[2] / np.maximum(r.f("qo") * 1.2 + r.f("qw") * m.fp[2], 1)
        x1, x2 = st.columns(2)
        with x1:
            plot(V.lines([("VRR", dd, vr, V.C("inj"), None), ("1.0", [dd[0], dd[-1]], [1, 1], V.C("muted"), "dot")], "", "VRR (approx.)", "Voidage replacement ratio", 320, legend=False))
        with x2:
            Np = np.cumsum(o.qo.sum(1) * dt); w = o.qw.sum(1) / np.maximum(o.qo.sum(1), 1)
            plot(V.lines([], "Cumulative oil, 10⁶ m³", "WOR", "WOR vs cumulative oil", 320, "closest", logy=True, marks=[("WOR", Np / 1e6, w, V.C("water"), 6)]))
    with t[3]:
        z = _crm(k); fd = _hist_flow(k)
        x1, x2 = st.columns(2)
        pn = [o.wells[q] for q in kp]; inn = [o.wells[q] for q in ki]
        with x1:
            plot(V.heat(z["f"], pn, inn, "CRM gains fᵢⱼ (from measurements only)", "f", height=360, zmin=0, zmax=max(.4, float(z["f"].max()))))
        A = np.zeros((len(inn), len(pn)))
        for a_, i_ in enumerate(fd["inj"]):
            for b_, p_ in enumerate(fd["prod"]):
                A[inn.index(i_), pn.index(p_)] = fd["alloc"][a_, b_]
        A = A / np.maximum(A.sum(1, keepdims=True), 1e-9)
        with x2:
            plot(V.heat(A, pn, inn, "Simulator: share of injected water per producer", "", height=360, zmin=0, zmax=max(.4, float(A.max()))))
        cc = np.corrcoef(z["f"].ravel(), A.ravel())[0, 1]
        kpis([("CRM vs simulator correlation", f"{cc:.2f}", "", "two independent methods", V.C("accent")),
              ("CRM fit", f"{np.nanmedian(z['r2']):.2f}", "R²", "median over wells", V.C("good"))])
        note("The capacitance–resistance model uses only rates, pressures and injection. Because the wells run at controlled liquid rate and data are noisy, the gains are qualitative.")
        if cc < 0.4:
            st.warning(f"The correlation is weak ({cc:.2f}). Do not base decisions on the CRM gains of this field; use the simulator allocation.")
    with t[4]:
        a = st.columns([1, 1, 2]); n = a[0].selectbox("Well", ["Field"] + [o.wells[q] for q in kp], key=U.lk("h_d")); win = a[1].slider("Fit window, months", 18, 84, 48)
        y = o.qo.sum(1) if n not in o.wells else np.where(o.liq[:, o.wells.index(n)] > 0, o.qo[:, o.wells.index(n)], np.nan)
        d = G.decline(o.t, y, win)
        if d:
            tf = np.arange(0, 20 * 365, 30.4); td = c.date(d["t0"] + tf); yf = G.arps(tf, d["qi"], d["D"], d["b"])
            L = [(f"Arps: b={d['b']:.2f}, D={d['D']*365*100:.1f}%/" + "yr", td, yf, V.C("accent"), "dash")]
            R = U.runs(k); b_ = U.base_of(R)
            if b_ is not None and n not in o.wells:
                L.append(("Simulator: base case", c.date(b_.t), b_.f("qo"), V.C("cat")[1], None))
            plot(V.lines(L, "", "Oil, m³/d", "Arps decline", 440, marks=[("Observed", dd, y, None, 6)]))
    with t[5]:
        rows = []
        for q, w in enumerate(o.wells):
            rows.append(pd.DataFrame({"date": [x.date() for x in dd], "well": w, "oil_m3d": o.qo[:, q], "water_m3d": o.qw[:, q], "liquid_m3d": o.liq[:, q], "winj_m3d": o.inj[:, q], "wct": o.wct[:, q], "gor": o.gor[:, q], "bhp_bar": o.bhp[:, q]}))
        df = pd.concat(rows).round(3)
        table(df, height=420)
        st.download_button("Download CSV", "# WEOR Lab: reference model output with measurement error\n" + U.units.frame(df).to_csv(index=False), f"observations_{k}.csv")


@st.cache_resource(show_spinner=False)
def _crm(k):
    c = U.case(k); o = c.obs
    kp = [q for q, w in enumerate(c.wells) if w.kind == P]; ki = [q for q, w in enumerate(c.wells) if w.kind == I]
    return G.crm(o.t, o.liq[:, kp], o.inj[:, ki], o.bhp[:, kp])


@st.cache_resource(show_spinner=False)
def _hist_flow(k):
    m, r = U.best_history(k)
    return G.flow_diagnostics(m, r.flux)


# ================================================================== history matching
QTY = {   # key: (az, en, unit az, unit en)
    "qo": ("Oil rate", "Oil rate", "m³/d", "m³/d"), "qg": ("Qaz debiti", "Gas rate", "10³ m³/d", "10³ m³/d"), "liq": ("Maye debiti", "Liquid rate", "m³/d", "m³/d"),
    "gor": ("Qaz amili (GOR)", "Gas–oil ratio (GOR)", "m³/m³", "m³/m³"), "wct": ("Water cut", "Water cut", "%", "%"), "qw": ("Water rate", "Water rate", "m³/d", "m³/d"),
    "pavg": ("Reservoir pressure", "Reservoir pressure", "bar", "bar"), "cumo": ("Toplam neft", "Cumulative oil", "mln m³", "10⁶ m³"), "bhp": ("Bottom-hole pressure", "Bottom-hole pressure", "bar", "bar")}
FREQ = {1: ("Monthly", "Monthly"), 2: ("2 ayda bir", "2-monthly"), 3: ("Quarterly", "Quarterly"), 6: ("Half-yearly", "Half-yearly"), 12: ("Yearly", "Yearly")}
LEVEL = {"best": ("Main", "Main"), "good": ("Good", "Good"), "mid": ("Orta", "Medium"), "weak": ("Weak", "Weak"), "own": ("Custom", "Custom")}
AIM = {"good": (.25, .25, .25), "mid": (.5, .5, .5), "weak": (.9, .9, .9)}       # wanted error of oil and water, pressure, GOR: 0 = main model, 1 = largest in the pool


def field_obs(o):
    """Field totals of the observations; gas from the measured GOR of the wells weighted by oil."""
    ok = np.isfinite(o.gor); den = np.where(ok, o.qo, 0).sum(1); liq = o.liq.sum(1)
    gor = np.where(den > 0, np.where(ok, o.gor * o.qo, 0).sum(1) / np.maximum(den, 1e-9), np.nan)
    return dict(qo=o.qo.sum(1), qw=o.qw.sum(1), liq=liq, wct=o.qw.sum(1) / np.maximum(liq, 1e-9), gor=gor, qg=gor * o.qo.sum(1) / 1e3, cumo=np.cumsum(o.qo.sum(1) * 30.4375) / 1e6)


def static_pressure(k):
    """Reservoir pressure from well surveys: a point every quarter with 3 bar error. Not used in the calibration."""
    p = U.reference(k)["pavg"]; rng = np.random.default_rng(4100 + U.case(k).cs.seed)
    y = p + rng.normal(0, 3.0, len(p)); y[np.arange(len(p)) % 3 != 2] = np.nan
    y[rng.random(len(p)) < .1] = np.nan
    return y


def well_rates(d):
    """Oil, liquid, water and gas rate of every member, month and well from the stored oil rate, water cut and GOR."""
    z = lambda a: np.where(np.isfinite(a), a, 0).astype(np.float32)
    qo, w, g = z(d["qo"]), np.minimum(z(d["wct"]), .995), z(d["gor"])
    liq = qo / (1 - w)
    return dict(qo=qo, liq=liq, qw=liq - qo, qg=qo * g / 1e3)


def field_sims(d):
    r = {n: a.sum(2).astype(float) for n, a in well_rates(d).items()}
    r["wct"] = r["qw"] / np.maximum(r["liq"], 1e-9)
    r["gor"] = 1e3 * r["qg"] / np.maximum(r["qo"], 1e-9)
    r["pavg"], r["cumo"] = d["pavg"].astype(float), d["cumo"].astype(float) / 1e6
    return r


@st.cache_resource(show_spinner=False, max_entries=3)
def _stages(k, _stamp=0):
    """Every simulated model by ES-MDA iteration; the last one is the final ensemble."""
    d = U.H(k); g = {i: v for i, v in hm.load_stages(k).items()}
    n = len(d["J"]) - 1
    get = lambda t: {q: d[f"{t}_sim_{q}"] for q in ("wct", "gor", "bhp", "qo", "pavg", "cumo")}
    g[0], g[n] = get("prior"), get("post")
    return dict(sorted(g.items()))


def errors(c, o, d, i=None, nb=None):
    """RMSE of single models against the observations: field oil rate and gas rate (%), well water cut (points), GOR (%), BHP (bar)."""
    s = slice(None) if i is None else slice(i, i + 1); per = nb or slice(0, c.cs.n_hist - c.cs.n_blind)
    fo = field_obs(o); f = field_sims({q: d[q][s] for q in ("wct", "gor", "bhp", "qo", "pavg", "cumo")})
    rel = lambda n: 100 * np.sqrt(np.nanmean((f[n][:, per] - fo[n][per]) ** 2, 1)) / np.nanmean(fo[n][per])
    def w(n, r=False):
        e = d[n][s].astype(float)[:, per] - getattr(o, n)[per]
        e = np.where(np.isfinite(e), e / (np.maximum(getattr(o, n)[per], 1e-6) if r else 1), np.nan)
        return np.sqrt(np.nanmean(e.reshape(len(e), -1) ** 2, 1))
    return dict(qo=rel("qo"), qg=rel("qg"), liq=rel("liq"), wct=100 * w("wct"), gor=100 * w("gor", True), bhp=w("bhp"))


@st.cache_resource(show_spinner=False)
def _pool(k):
    """All simulated models, from the prior to the last iteration, with their errors: the choice of match quality."""
    c = U.case(k); Z = [(it, i, *(v[i] for v in e.values())) for it, d in _stages(k).items() for e in [errors(c, c.obs, d)] for i in range(len(d["qo"]))]
    return np.array(Z, float)                            # iteration, member, qo, qg, liq, wct, gor, bhp


def pick(k, aim):
    """(iteration, member) of the model whose errors lie closest to the wanted position between the main model and the worst ones."""
    d = U.H(k); Z = _pool(k); m = Z[(Z[:, 0] == Z[:, 0].max()) & (Z[:, 1] == hm.best_member(d))][0]

    def off(j, a):                                       # distance in the log-error range of the pool; no weight without spread
        hi = np.nanpercentile(Z[:, j], 95) / m[j]
        return 0 * Z[:, j] if hi < 1.1 else (np.log(Z[:, j] / m[j]) / np.log(hi) - a) ** 2
    e = off(2, aim[0]) + off(5, aim[0]) + 2 * off(7, aim[1]) + off(6, aim[2])
    q = Z[int(np.nanargmin(e))]
    return int(q[0]), int(q[1])


def thin(y, step):
    y = np.asarray(y, float).copy(); y[np.arange(len(y)) % step != step - 1] = np.nan
    return y


def field_plots(k, prior, post, bi, step, ref=False, keys=("qo", "qg", "liq", "gor", "wct", "qw", "pavg", "cumo")):
    """Field match: P10-P90 bands, chosen model and observation points, two figures per row."""
    c = U.case(k); o = c.obs; dd = U.dates(k, o.t); sp = dd[c.cs.n_hist - c.cs.n_blind - 1]
    A, B = field_sims(prior), field_sims(post); ob = {**field_obs(o), "pavg": static_pressure(k)}; rf = U.reference(k)
    rr = dict(qo=rf["qo"], qg=rf["qg"] / 1e3, qw=rf["qw"], liq=rf["qo"] + rf["qw"], pavg=rf["pavg"], cumo=rf["cumo"] / 1e6, wct=rf["qw"] / np.maximum(rf["qo"] + rf["qw"], 1e-9), gor=rf["qg"] / np.maximum(rf["qo"], 1e-9))
    for i in range(0, len(keys), 2):
        for x, n in zip(st.columns(2), keys[i:i + 2]):
            a, e, ua, ue = QTY[n]; m = 100 if n == "wct" else 1
            with x:
                fig = V.fan(dd, None if prior is post else m * A[n], m * B[n], m * (ob[n] if n == "pavg" and step < 3 else thin(ob[n], step)), ue, e, m * B[n][bi], m * rr[n] if ref else None, sp, 400)
                if n not in ("pavg", "gor"):
                    fig.update_yaxes(rangemode="tozero")
                plot(fig)


def match():
    k = U.key(); c = U.case(k); o = c.obs; d = U.H(k); dd = U.dates(k, o.t); b = hm.best_member(d); nb = c.cs.n_hist - c.cs.n_blind; sp = dd[nb - 1]
    ne = len(d["post"]); G_ = _stages(k); last = max(G_)
    head("History matching", f"ES-MDA with {ne} geological models and {last} iterations. The last {c.cs.n_blind} months are a blind test.")
    a = st.columns([1.55, 1.8, .75])
    lv = a[0].segmented_control("Match quality", list(LEVEL), default="best", format_func=lambda x: T(*LEVEL[x]), key="m_lv", required=True)
    step = a[1].segmented_control("Observation points", list(FREQ), default=1, format_func=lambda x: T(*FREQ[x]), key="m_fr", required=True)
    with a[2]:
        st.markdown("<div style='height:30px'></div>", unsafe_allow_html=True); shref = st.checkbox("Reference line", False, key="m_rf")
    if lv == "own":
        s_ = st.columns(3); h = "0 = as good as the main model, 100 = like the weakest models"
        aim = [x.slider(l, 0, 100, v_, 5, key=f"m_a{q}", help=h) / 100 for q, (x, l, v_) in enumerate(zip(s_, ("Oil and water: deviation, %", "Pressure: deviation, %", "GOR: deviation, %"), (30, 60, 30)))]
    it, bi = (last, b) if lv == "best" else pick(k, aim if lv == "own" else AIM[lv])
    prior, post = G_[0], G_[it]
    e1, e2, e0 = errors(c, o, post, bi), errors(c, o, post, bi, slice(nb, None)), errors(c, o, prior)
    bl = lambda n, u: f"blind test {e2[n][0]:.1f} {u}"
    kpis([("Oil rate error", f"{e1['qo'][0]:.1f}", "%", bl("qo", "%"), V.C("oil")), ("Gas rate error", f"{e1['qg'][0]:.1f}", "%", bl("qg", "%"), V.C("gas")),
          ("Water-cut error", f"{e1['wct'][0]:.1f}", "%", bl("wct", "%"), V.C("water")), ("GOR error", f"{e1['gor'][0]:.1f}", "%", bl("gor", "%"), V.C("gas")),
          ("Pressure error", f"{e1['bhp'][0]:.1f}", "bar", bl("bhp", "bar"), V.C("pres")),
          ("Mismatch (median)", f"{np.nanmedian(d['J'][0]):.1f} → {np.nanmedian(d['J'][it]):.2f}" if it else f"{np.nanmedian(d['J'][0]):.1f}", "", f"iteration {it}", V.C("accent"))])
    if lv != "best":
        note(f"This is simulated model {bi + 1} of iteration {it} (0 = prior). No curve is altered: the model whose error is closest to the chosen level is shown. The shipped forecasts use the main model.")
    t = st.tabs(["Field", "Wells", "Quality", "Parameters", "Maps", "Re-run"])
    with t[0]:
        field_plots(k, prior, post, bi, step, shref)
        note("The liquid rate is imposed on the model, so it naturally stays close to the data. Reservoir-pressure points were not used in the calibration. The number of points only sets what is displayed; to change it in the calibration itself use “Re-run”.")
    with t[1]:
        v = st.segmented_control("Variable", ["qo", "qg", "liq", "gor", "wct", "bhp"], default="qo", format_func=lambda x: T(*QTY[x][:2]), key="m_v", required=True)
        names = [w.name for w in c.wells if w.kind == P or v == "bhp"]; mul = 100 if v == "wct" else 1
        S = {g: (well_rates(x)[v] if v in ("qo", "qg", "liq") else x[v]) for g, x in (("prior", prior), ("post", post))}
        on = o.liq > 0
        ob = dict(qo=np.where(on, o.qo, np.nan), liq=np.where(on, o.liq, np.nan), qg=np.where(on, o.qo * o.gor / 1e3, np.nan)).get(v)
        ob = getattr(o, v) if ob is None else ob

        def get(n):
            q = o.wells.index(n)
            best = S["post"][bi][:, q].astype(float) * mul
            if v in ("qo", "qg", "liq"):
                best = np.where(on[:, q], best, np.nan)
            out = dict(obs=thin(ob[:, q], step) * mul, best=best, tozero=v != "bhp")
            for g in ("prior", "post"):
                a = S[g][:, :, q].astype(float) * mul
                a = np.where(on[:, q][None], a, np.nan) if v in ("qo", "qg", "liq") else a
                ok = np.isfinite(a).any(0)
                lo = np.full(a.shape[1], np.nan); hi = lo.copy()
                lo[ok], hi[ok] = np.nanpercentile(a[:, ok], [10, 90], axis=0)
                s = np.interp(np.arange(len(lo)), np.nonzero(ok)[0], lo[ok]); e = np.interp(np.arange(len(hi)), np.nonzero(ok)[0], hi[ok])
                j0 = int(np.argmax(ok)); s[:j0] = e[:j0] = np.nan          # the well was not yet drilled
                out[g] = (s, e)
            if it == 0:
                out["prior"] = None
            return out
        plot(V.small_multiples(dd, names, get, f"{T(*QTY[v][:2])}, {T(*QTY[v][2:])}", sp, ymax=100 if v == "wct" else None))
    q_ = _quality(k)
    with t[2]:
        x1, x2 = st.columns(2)
        with x1:
            fig = go.Figure()
            for i, J in enumerate(d["J"]):
                fig.add_trace(go.Box(y=J[np.isfinite(J)], name="Prior" if i == 0 else str(i), marker=dict(color=V.C("accent"), size=3), line=dict(width=1.6), fillcolor=f"rgba({V.C('band')},.25)"))
            V.layout(fig, "Mismatch by iteration", 400, legend=False, hover="closest"); fig.update_yaxes(type="log", title="Normalised mismatch"); fig.update_xaxes(title="Iteration"); plot(fig)
        with x2:
            cv = st.session_state.get("m_cv", "wct"); mu = 100 if cv == "wct" else 1; lb = f"{T(*QTY[cv][:2])}, {T(*QTY[cv][2:])}"
            s, y = mu * post[cv][bi].astype(float), mu * getattr(o, cv)
            ok = np.isfinite(y.ravel()) & np.isfinite(s.ravel()); per = np.where(np.repeat(np.arange(y.shape[0]), y.shape[1]) < nb, "calibration", "blind test")
            fig = V.scatter(y.ravel()[ok], s.ravel()[ok], "Observed" + f", {T(*QTY[cv][2:])}", "Model" + f", {T(*QTY[cv][2:])}", QTY[cv][1] + ": observed vs model", groups=list(per[ok]), diag=True, height=400, size=5)
            plot(fig)
            st.segmented_control("Variable", ["wct", "gor", "bhp"], default="wct", format_func=lambda x: T(*QTY[x][:2]), key="m_cv", required=True, label_visibility="collapsed")
        rows = []
        for a_, p_ in zip(q_["post"], q_["prior"]):
            n = a_["var"]; un = {"wct": "", "gor": ", m³/m³", "bhp": ", bar"}[n]; l_ = T(*QTY[n][:2]) + un; f_ = U.units.val(l_, 1.0) if un else 1.0
            rows.append({"Variable": U.units.lab(l_), "Period": "calibration" if a_["period"] == "cal" else "blind", "RMSE prior": round(p_["rmse"] * f_, 3), "RMSE matched": round(a_["rmse"] * f_, 3),
                         "P10–P90 coverage, %": round(100 * a_["cover"]), "Points": a_["n"]})
        st.markdown("**" + "Median of the final ensemble" + "**")
        table(pd.DataFrame(rows))
        note("The reference contains channels that are absent from the calibrated geostatistics, so a perfect match is not possible. Ideal coverage would be 80%; lower values mean the ensemble underestimates uncertainty.")
    with t[3]:
        nmz = dict(kvkh="log₁₀ kv/kh", sorw="Sorw", krwe="krw max", nw="nw", now="no", sorg="Sorg", aqs="log₁₀ aquifer size", aqj="log₁₀ aquifer PI")
        tr = c._truth; tv = dict(kvkh=np.log10(tr["kvkh"]), aqs=np.log10(tr["aq"][0]), aqj=np.log10(tr["aq"][1]), **{a: b_ for a, b_ in tr["rf"].items()})
        for q, (f, _) in enumerate(c.grid.fault_lines):
            nmz[f"f{q}"] = f"log₁₀ T({f.name})"; tv[f"f{q}"] = np.log10(tr["fault"][q])
        cs = st.columns(3)
        for q, n in enumerate(d["names"]):
            with cs[q % 3]:
                plot(V.hist_compare([("Prior", d["prior_s"][:, q], "#98a2bb" if V.theme() == "dark" else "#6e7687"), ("Matched", d["post_s"][:, q], V.C("accent"))], nmz.get(n, n), None, 250 if q < 3 else 220, tv.get(n), legend=q < 3))
        note("The dashed line is the reference value, unknown to the calibration.")
    with t[4]:
        g = c.grid; kk = st.selectbox("Layer", range(g.nz), 1, format_func=lambda i: c.fs.layers[i].name, key=U.lk("m_k"))
        lk = [d["prior_lnk"].astype(float).mean(0), d["post_lnk"].astype(float).mean(0), np.log(_rock(k, "truth")["k"])]
        cs = st.columns(3)
        q = np.log10(np.exp(lk[2])); z = g.full(q)[:, :, kk]; lo, hi = np.nanpercentile(z, 3), np.nanpercentile(z, 97)
        for x, l, n in zip(cs, lk, ("Prior mean", "Posterior mean", "Reference")):
            with x:
                plot(V.map2d(g, g.full(np.exp(l))[:, :, kk], "k", c.wells, True, lo, hi, 330, n, labels=False, showscale=x is cs[2]))
        sd = [d[g_ + "_lnk"].astype(float).std(0) for g_ in ("prior", "post")]
        cs = st.columns(3)
        with cs[0]:
            plot(V.map2d(g, g.full(lk[1] - lk[0])[:, :, kk], "k", c.wells, False, -1, 1, 330, "Update Δln k", scale=V.RAMPS["div"], labels=False, unit="Δln k"))
        for x, l, n in zip(cs[1:], sd, ("Prior σ(ln k)", "Posterior σ(ln k)")):
            with x:
                plot(V.map2d(g, g.full(l)[:, :, kk], "poro", c.wells, False, 0, float(sd[0].max()) * .9, 330, n, labels=False, unit="σ"))
    with t[5]:
        st.write("Repeat the calibration with your own settings. Fewer data or a larger measurement error give a looser match. It replaces the stored ensemble only if you tick Save; forecasts then need re-running.")
        a = st.columns(3); n = a[0].number_input("Ensemble size", 10, 200, 40, 10); na = a[1].number_input("Iterations", 1, 8, 3)
        ev = a[2].selectbox("Data frequency", [1, 2, 4], format_func=lambda x: {1: "Quarterly", 2: "Half-yearly", 4: "Yearly"}[x], key=U.lk("m_ev"))
        a = st.columns(3); rad = num(a[0], "number_input", "Localisation radius, m", 300.0, 4000.0, 1100.0, 100.0, key="m_rad")
        inf = a[1].slider("Measurement error, times (larger = looser)", 1.0, 8.0, 1.6, .2, key="m_inf"); sd_ = a[2].number_input("Seed", 1, 999, 2)
        sv = st.checkbox("Save (replace the stored ensemble)")
        if U.button("Start calibration", "bt_7", type="primary"):
            bar = st.progress(0.0, "Running…"); mid = {}
            out = hm.esmda(k, int(n), int(na), inflate=float(inf), radius=float(rad), seed=int(sd_), every=int(ev), progress=lambda f, i: bar.progress(min(f, 1.0), f"Iteration {i}"), log=lambda *_: None, on_iter=lambda i, s, J: mid.update({i: s}) if 0 < i < na else None)
            bar.empty()
            pack = lambda S: {q: np.array([s[q] for s in S]) for q in ("wct", "gor", "bhp", "qo", "pavg", "cumo")}
            st.session_state["m_run"] = (k, pack(out["prior_sim"]), pack(out["post_sim"]), out["J"], out["by"], len(out["d"]))
            if sv:
                hm.save_hm(k, out); hm.save_stages(k, mid); st.cache_resource.clear(); st.success("Saved.")
        mr = st.session_state.get("m_run")
        if mr and mr[0] == k:
            hd = ("Iteration", "Models", "Mismatch (median)", "Best", "Water cut", "GOR", "BHP")
            table(pd.DataFrame([dict(zip(hd, (i, len(J), *(round(float(x), 2) for x in (np.median(J), J.min(), *by))))) for i, (J, by) in enumerate(zip(mr[3], mr[4]))]))
            note(f"Measurements used: {mr[5]}. Normalised mismatch: a value near or below 1 means the misfit is within measurement error.")
            field_plots(k, mr[1], mr[2], int(np.argmin(mr[3][-1])), step, shref, ("qo", "qg", "gor", "wct", "liq", "pavg"))


@st.cache_resource(show_spinner=False)
def _quality(k):
    c = U.case(k); d = U.H(k)
    return {g: hm.match_quality(c, *(d[f"{g}_sim_{v}"].astype(float) for v in ("wct", "gor", "bhp"))) for g in ("prior", "post")}

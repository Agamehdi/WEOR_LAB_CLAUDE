"""forecast_pages.py - strategy builder, comparison, 3-D viewer, flow diagnostics."""
import json
import time
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import streamlit as st

from weor import diagnostics as G, optimize as O
from weor.economics import Econ, cashflow, summary
from weor.model import I, P
from weor.strategies import Strategy, build_wells, library, remaining_oil_map

from . import common as U
from .common import T, V, plot, kpis, head, note, num, table, nf

PATTERNS = {"existing": ("Existing wells", "Existing wells"), "none": ("No injection", "No injection"), "peripheral": ("Dense peripheral", "Dense peripheral"), "crestal": ("Crestal", "Crestal"),
            "line": ("Line drive", "Line drive"), "fivespot": ("Five-spot", "Five-spot"), "sevenspot": ("Seven-spot", "Seven-spot"), "inv9": ("Inverted nine-spot", "Inverted nine-spot")}
METHODS = {"water": ("Adi suvurma", "Waterflood"), "lowsal": ("Az duzlu su", "Low-salinity water"), "polymer": ("Polymer", "Polymer"), "surfactant": ("Surfactant", "Surfactant"), "sp": ("SP", "SP"),
           "asp": ("ASP", "ASP"), "hotwater": ("Hot water", "Hot water"), "gas": ("Hydrocarbon gas", "Hydrocarbon gas"), "solvent": ("Continuous CO₂ / N₂ / CH₄", "Continuous CO₂ / N₂ / CH₄"),
           "wag": ("WAG", "WAG"), "swag": ("SWAG (water-gas mixture)", "SWAG (water-gas mixture)"), "fawag": ("Foam-assisted WAG", "Foam-assisted WAG")}
GASES = {"hc": ("Hydrocarbon gas", "Hydrocarbon gas"), "co2": ("CO₂", "CO₂"), "n2": ("Nitrogen", "Nitrogen"), "ch4": ("Methane", "Methane")}


def econ_form():
    e = U.econ()
    with st.expander("Economic assumptions"):
        lab = dict(oil="Oil, $/bbl", disc="Discount rate", royalty="Royalty share", fixed="Fixed opex, M$/yr", lift="Lifting, $/m³",
                   wtreat="Water treatment, $/m³", winj="Water injection, $/m³", ls="Desalination, $/m³", poly="Polymer, $/kg", surf="Surfactant, $/kg",
                   alk="Alkali, $/kg", co2="CO₂ purchase, $/t", co2_rec="CO₂ recycle, $/t", n2="Nitrogen, $/m³", hcgas="Injected gas, $/m³", gas="Gas sales, $/m³",
                   heat="Heat, $/GJ", well="Vertical well, M$", hwell="Horizontal well, M$", conv="Conversion, M$")
        cs = st.columns(5)
        for q, (f, l) in enumerate(lab.items()):
            setattr(e, f, num(cs[q % 5], "number_input", l, 0.0, 1e6, float(getattr(e, f)), key="ec_" + f, format="%.3g"))
        note("All prices are editable assumptions, not market data.")
    return e


# ================================================================== builder
def builder():
    k = U.key(); c = U.case(k); L = library(k)
    head("Strategy builder", "Pick a preset, change its parameters and run the simulator")
    a = st.columns([2, 1.2])
    pi = a[0].selectbox("Preset", range(len(L)), format_func=lambda i: L[i].name_en, key=U.lk("b_p"))
    s = L[pi]; w = lambda n: f"b_{k}_{pi}_{n}"
    name = a[1].text_input("New name", s.name_en + " *", key=w("nm"))
    d = {}
    x1, x2, x3 = st.columns(3)
    with x1:
        st.markdown("##### " + "Wells and pattern")
        d["pattern"] = st.selectbox("Pattern", list(PATTERNS), list(PATTERNS).index(s.pattern), format_func=lambda x: T(*PATTERNS[x]), key=U.lk(w("pt")))
        if d["pattern"] in ("line", "fivespot", "sevenspot", "inv9"):
            d["spacing"] = num(st, "slider", "Spacing, m", 250., 800., float(s.spacing), 10., key=w("sp"))
        q1, q2 = st.columns(2)
        d["infill"] = q1.number_input("Infill producers", 0, 20, s.infill, key=w("in")); d["infill_inj"] = q2.number_input("Infill injectors", 0, 12, s.infill_inj, key=w("ii"))
        d["horizontal"] = st.checkbox("Horizontal infill wells", s.horizontal, key=w("hz"))
        d["q_new"] = num(st, "number_input", "New-well liquid rate, m³/d", 5., 1000., float(s.q_new), 10., key=w("qn"))
    with x2:
        st.markdown("##### " + "Operation")
        d["years"] = st.slider("Forecast, years", 3, 30, s.years, key=w("yr"))
        d["vrr"] = st.slider("VRR", .3, 1.6, float(s.vrr), .05, key=w("vr"))
        d["liq_factor"] = st.slider("Liquid-rate factor", .5, 2.5, float(s.liq_factor), .05, key=w("lf"))
        d["wct_limit"] = st.slider("Shut-in water cut", .80, .995, float(s.wct_limit), .005, key=w("wl"))
        sch = 0 if not (s.cyclic or s.flowdir) else 1 if s.cyclic else 2
        mo = st.segmented_control("Injection schedule", [0, 1, 2], default=sch, format_func=lambda i: ["Continuous", "Cyclic", "Flow change"][i], key=w("md"), required=True)
        hc = st.slider("Half-cycle, months", 1, 24, s.cyclic or s.flowdir or 3, key=w("hc")) if mo else 0
        d["cyclic"], d["flowdir"] = (hc if mo == 1 else 0), (hc if mo == 2 else 0)
        q1, q2 = st.columns(2)
        d["smart"] = q1.checkbox("Zonal control", s.smart, key=w("sm")); d["gel"] = q2.checkbox("Gel treatment", s.gel, key=w("gl"))
    with x3:
        st.markdown("##### " + "Injected fluid")
        me = d["method"] = st.selectbox("EOR method", list(METHODS), list(METHODS).index(s.method), format_func=lambda x: T(*METHODS[x]), key=U.lk(w("me")))
        if me != "water":
            d["delay"] = st.slider("Start delay, months", 0, 120, s.delay, 6, key=w("dl"))
        if me in ("polymer", "surfactant", "sp", "asp", "hotwater"):
            d["slug"] = st.slider("Slug, months", 6, 240, s.slug, 6, key=w("sl"))
        if me in ("polymer", "sp", "asp"):
            d["c_poly"] = num(st, "slider", "Polymer, kg/m³", .2, 3., float(s.c_poly), .1, key=w("cp"))
        if me in ("surfactant", "sp", "asp", "fawag"):
            d["c_surf"] = num(st, "slider", "Surfactant, kg/m³", .5, 12., float(s.c_surf), .5, key=w("cs"))
        if me == "asp":
            d["c_alk"] = num(st, "slider", "Alkali, kg/m³", 1., 20., float(s.c_alk), 1., key=w("ca"))
        if me in ("sp", "asp"):
            d["chase"] = st.slider("Polymer drive, months", 0, 96, s.chase, 6, key=w("ch"))
        if me == "hotwater":
            d["t_inj"] = num(st, "slider", "Water temperature, °C", 60., 160., float(s.t_inj), 5., key=w("ti"))
        if me == "solvent":
            d["solvent"] = st.selectbox("Gas", ["co2", "n2", "ch4"], ["co2", "n2", "ch4"].index(s.solvent), format_func=lambda x: T(*GASES[x]), key=U.lk(w("so")))
        if me in ("wag", "swag", "fawag"):
            d["wag_gas"] = st.selectbox("WAG gas", list(GASES), list(GASES).index(s.wag_gas), format_func=lambda x: T(*GASES[x]), key=U.lk(w("wg")))
            d["wag_ratio"] = st.slider("Water : gas ratio (reservoir)", .25, 5., float(s.wag_ratio), .25, key=w("wr"))
            if me != "swag":
                d["wag_cycle"] = st.slider("Full cycle, months", 2, 36, s.wag_cycle, 1, key=w("wc"))
            d["taper"] = st.slider("Taper: yearly ratio growth", 0., .6, float(s.taper), .05, key=w("tp"))
            d["wag_water"] = st.selectbox("Water type", ["water", "lowsal", "polymer"], ["water", "lowsal", "polymer"].index(s.wag_water), format_func=lambda x: {"water": "Sea water", "lowsal": "Low salinity", "polymer": "With polymer"}[x], key=U.lk(w("ww")))
        if me in ("gas", "solvent", "wag", "swag", "fawag"):
            d["gas_stop"] = st.slider("Gas supply, months (0 = all)", 0, 300, s.gas_stop, 12, key=w("gs")); d["gor_limit"] = num(st, "slider", "GOR limit, m³/m³", 200., 3000., float(s.gor_limit), 50., key=w("gr"))
        if me == "lowsal" or d.get("wag_water") == "lowsal":
            d["salt"] = num(st, "slider", "Salinity, g/l", .3, 10., float(s.salt), .1, key=w("sa"))
    st_ = replace(s, name=name, name_en=name, group="user", **d)
    _plan_preview(k, st_)
    econ_form()
    b1, b2, b3 = st.columns([1.2, 1.7, 1.5])
    where = b2.segmented_control("Run on", ["model", "truth"], default="model", format_func=lambda x: "Calibrated model" if x == "model" else "Reference", key="b_w", required=True, label_visibility="collapsed")
    if U.button("▶ Run", "bt_5", box=b1, type="primary", width="stretch"):
        bi = U.best_model(k)[0]; bar = st.progress(0.0, "Preparing end of history…"); t0 = time.time()
        rb = O.get_restart(k, bi); mem = bi
        from weor.strategies import run_strategy
        so = None
        if where == "truth":
            import pickle
            so = pickle.loads(rb)[0]["st"].so; rb = O.get_restart(k, -1); st_ = replace(st_, name=st_.name + " [etalon]", name_en=st_.name_en + " [reference]")
        r = run_strategy(c, U.H(k)["post"][bi], st_, restart=rb, truth=where == "truth", so_plan=so, progress=lambda f, i: bar.progress(min(f, 1.), U.units.text(f"Year {i['t']/365.25+int(c.cs.start[:4]):.0f} · oil {i['qo']:.0f} m³/d · {i['p']:.0f} bar")))
        bar.empty(); U.save_user(k, r); st.session_state["last_run"] = (k, r); st.toast(f"Done in {time.time()-t0:.0f} s")
    lr = st.session_state.get("last_run")
    if lr and lr[0] == k:
        st.divider(); show_run(k, lr[1])


def _plan_preview(k, s):
    """Well plan of the chosen strategy on the present remaining-oil map, before any simulation."""
    c = U.case(k); g = c.grid; m, _ = U.best_history(k); so = m.last["st"].so
    wells, role = build_wells(c, m, so, s)
    W = [dict(name=w.name, i=w.ij[0], j=w.ij[1], kind=role.get(w.name, 0), cells=w.cells, dir=w.direction) for w in wells]
    n = lambda f: sum(1 for w in wells if f(w))
    x1, x2 = st.columns([2.1, 1])
    with x1:
        M = remaining_oil_map(m, so)[0]
        plot(V.map2d(g, np.where(g.active.any(2), M, np.nan), "mob", W, height=430, title="Well plan on the present mobile oil (thickness, m)"), "b_plan")
    with x2:
        st.markdown("<div style='height:52px'></div>", unsafe_allow_html=True)
        kpis([("Producers / injectors", f"{n(lambda w: role[w.name] == P)} / {n(lambda w: role[w.name] == I)}", "", f"new: {n(lambda w: w.new)}", V.C("prod")),
              ("Converted", str(n(lambda w: not w.new and w.kind == P and role[w.name] == I)), "", "old producers", V.C("inj")),
              ("Shut in", str(n(lambda w: role[w.name] == 0)), "", "old wells", V.C("muted"))])
        note("New wells go where the remaining mobile oil is highest; nearby old wells are reused.")


def fdict(r):
    g = r.f("qg") + r.f("qs")
    return dict(qo=r.f("qo"), qw=r.f("qw"), wct=100 * r.wct, gor=g / np.maximum(r.f("qo"), 1e-9), wi=r.f("wi"), pavg=r.pavg)


def show_run(k, r):
    c = U.case(k); R = U.runs(k); base = U.base_of(R); e = U.econ(); s = summary(r, e, base); cf = cashflow(r, e)
    st.markdown(f"### {U.label(r)}")
    kpis([("Final recovery", f"{s['rf']:.1f}", "%", f"{s['rf0']:.1f}% at end of history", V.C("oil")),
          ("Versus base", f"{s.get('drf', 0):+.2f}", "% OOIP", f"{s.get('inc', 0)*1000:+.0f} " + "10³ m³", V.C("oil")),
          ("NPV", nf(s["npv"], 0), "M$", f"{s.get('dnpv', 0):+.0f} vs base", V.C("accent")),
          ("Final water cut", f"{s['wct']:.1f}", "%", "", V.C("water")), ("New wells", str(s["n_new"]), "", f"{r.meta['n_prod']} " + "prod." + f" / {r.meta['n_inj']} " + "inj.", V.C("inj")),
          ("Material-balance error", f"{max(r.stats['mb']):.0e}", "", f"{r.stats['steps']} " + "time steps", V.C("good"))])
    o = c.obs; ho = c.date(o.t); lq = o.liq.sum(1)
    t = st.tabs(["Field", "Wells", "Injectants", "Economics", "Well plan"])
    with t[0]:
        ser = [(U.label(r), fdict(r), V.C("accent"), None)]; D = [c.date(r.t)]
        if base is not None and base is not r and base.name != r.name:
            ser = [(U.label(base), fdict(base), V.C("muted"), None)] + ser; D = [c.date(base.t)] + D
        h = dict(qo=o.qo.sum(1), qw=o.qw.sum(1), wct=100 * o.qw.sum(1) / np.maximum(lq, 1e-9), gor=None, wi=o.inj.sum(1), pavg=None)
        import plotly.graph_objects as go
        fig = V.field_panels(D if len(D) > 1 else D * 2, ser, None, split=ho[-1], height=780)
        pos = dict(qo=(1, 1), wct=(1, 2), qw=(2, 1), wi=(3, 1))
        for q, (n, (a, b)) in enumerate(pos.items()):
            fig.add_trace(V.dots(ho, h[n], "Observed", size=4, showlegend=q == 0, legendgroup="o"), a, b)
        plot(fig)
    with t[1]:
        q = st.segmented_control("Quantity", ["qo", "wct", "bhp", "wi"], default="qo", format_func=lambda x: {"qo": "Oil", "wct": "Water cut", "bhp": "BHP", "wi": "Injection"}[x], key="sr_q", required=True)
        arr = {"qo": r.rate["qo"], "wct": 100 * r.wwct(), "bhp": r.bhp, "wi": r.rate["wi"]}[q]
        act = [w for w in range(len(r.wells)) if (np.nanmax(np.abs(np.nan_to_num(arr[:, w]))) > 1e-3) and ((r.kind[:, w] < 0).any() if q == "wi" else True)]
        plot(V.small_multiples(c.date(r.t), [r.wells[w] for w in act], lambda n: dict(best=np.where(r.kind[:, r.wells.index(n)] != 0, arr[:, r.wells.index(n)], np.nan), tozero=q != "bhp"), {"qo": "Oil, m³/d", "wct": "Water cut, %", "bhp": "BHP, bar", "wi": "Injection, m³/d"}[q], cols=5))
    with t[2]:
        d = c.date(r.t); x1, x2 = st.columns(2)
        with x1:
            plot(V.lines([("Water", d, r.f("wi"), V.C("water"), None)], "", "m³/d", "Water injection", 320))
        with x2:
            g = r.f("gi") + r.f("si")
            if g.max() > 0:
                plot(V.lines([("Injected", d, g / 1e3, V.C("solv"), None), ("Produced", d, (r.f("qs") if r.f("si").max() > 0 else r.f("qg")) / 1e3, V.C("gas"), None)], "", "10³ m³/d", "Gas / solvent", 320))
            elif r.chem[-1].sum() > 0:
                plot(V.lines([(n, d, r.chem[:, i] / 1e6, V.C("cat")[i], None) for i, n in enumerate(("Polymer", "Surfactant", "Alkali")) if r.chem[-1, i] > 0], "", "10³ t", "Cumulative chemicals", 320, legend=True))
        if r.chem[-1].sum() > 0:
            cc = r.wchem[:, :, 0].max(0); top = np.argsort(-cc)[:6]
            if cc.max() > 1e-3:
                plot(V.lines([(r.wells[i], d, r.wchem[:, i, 0], V.C("cat")[q], None) for q, i in enumerate(top) if cc[i] > 1e-3], "", "kg/m³", "Produced polymer (breakthrough)", 320, legend=True))
        if np.isfinite(s.get("gas_util", np.nan)):
            st.write(U.units.text(f"Gross gas utilisation: {s['gas_util']:.0f} m³/m³ of incremental oil"))
        if np.isfinite(s.get("ptb", np.nan)):
            st.write(f"Chemical use: {s['ptb']:.1f} lb per incremental bbl")
    with t[3]:
        cashplot(cf, c.date(r.t))
    with t[4]:
        x1, x2 = st.columns([1.5, 1])
        g = c.grid; so = r.snaps["so"]
        full = np.nansum(g.full(np.maximum(so[-1] - .2, 0) * U.best_model(k)[2].pvref, 0.), 2) / g.area
        with x1:
            plot(V.map2d(g, np.where(g.active.any(2), full, np.nan), "mob", r.meta["wells"], height=480, title="Well plan and mobile oil left at the end"))
        with x2:
            table(pd.DataFrame([{"Well": w["name"], "Role": {1: "producer", -1: "injector", 0: "shut"}[w["kind"]], "New": "✓" if w["new"] else "", "i": w["i"] + 1, "j": w["j"] + 1, "Type": "horizontal" if w["dir"] != "z" else "vertical"} for w in r.meta["wells"]]), height=460)
        st.download_button("Download strategy (JSON)", json.dumps(r.meta["strategy"], ensure_ascii=False, indent=1), "strategy.json")


def cashplot(cf, d):
    import plotly.graph_objects as go
    yr = np.floor(cf["yr"] - 1e-6).astype(int); n = yr.max() + 1
    Y = [d[0].year + i for i in range(n)]
    s = lambda a: np.bincount(yr, a, n)
    fig = go.Figure()
    for nm, v, col in (("Revenue", s(cf["rev"]), V.C("oil")), ("Opex", -s(cf["opex"]), V.C("muted")), ("EOR agent", -s(cf["eor"]), V.C("solv")), ("Capex", -s(cf["capex"]), V.C("cat")[1])):
        fig.add_trace(go.Bar(x=Y, y=v, name=nm, marker=dict(color=col, line=dict(color=V.C("solid"), width=1.5))))
    fig.update_layout(barmode="relative", bargap=.25)
    x1, x2 = st.columns(2)
    with x1:
        V.layout(fig, "Yearly cash flow, M$", 400); plot(fig)
    with x2:
        plot(V.lines([("NPV", d, cf["npv"], V.C("accent"), None), ("Undiscounted", d, cf["undisc"], V.C("muted"), "dash")], "", "M$", "Cumulative cash flow", 400))


# ================================================================== comparison
def compare(first=None, headless=False):
    """`first`: (title, function) of an extra tab; projects choose their own base case."""
    k = U.key(); c = U.case(k); R = U.runs(k); prj = U.is_project(k)
    if prj:
        n = list(R); b0 = next((q for q, r in R.items() if r is U.base_of(R)), n[0])
        x = st.columns([1.2, 2.4]); x[0].selectbox("Compare with (base case)", n, n.index(b0), key="_base_case")
    base = U.base_of(R)
    if not headless:
        head("Strategy comparison", "All cases were run on the same calibrated model")
    if not R:
        st.info("No forecasts yet."); return
    e = econ_form()
    S = {n: summary(r, e, base) for n, r in R.items()}
    grp = {n: r.meta["strategy"]["group"] for n, r in R.items()}
    gl = {"wf": "Waterflood design", "eor": "EOR", "user": "Your runs"}
    t = st.tabs(([first[0]] if first else []) + ["Ranking", "Curves", "Recovery vs NPV", "Sweep analysis", "Table"])
    if first:
        with t[0]:
            first[1]()
        t = t[1:]
    with t[0]:
        x1, x2 = st.columns(2); ns = [n for n in R if R[n] is not base]
        cols = {"wf": V.C("water"), "eor": V.C("cat")[1], "user": V.C("cat")[2]}
        with x1:
            plot(V.hbar(ns, [S[n]["drf"] for n in ns], "Incremental recovery, % OOIP", "%", colors=[cols[grp[n]] for n in ns], fmt="+.1f"))
        with x2:
            plot(V.hbar(ns, [S[n]["dnpv"] for n in ns], "NPV change vs base, M$", "M$", colors=[cols[grp[n]] for n in ns], fmt="+.0f"))
        note(" · ".join(f'<span style="color:{cols[g_]}">■</span> {gl[g_]}' for g_ in cols if g_ in grp.values()) + ". " + "Patterns gain partly from having more wells; see the “New wells” column.")
    with t[1]:
        dflt = [n for n in sorted(R, key=lambda n: -S[n]["drf"]) if R[n] is not base][:4]
        sel = st.multiselect("Cases (up to 7)", [n for n in R if R[n] is not base], dflt, max_selections=7, key=f"c_s_{U.i18n.lang()}")
        C_ = [(U.label(base), base, V.C("muted"))] + [(n, R[n], V.C("cat")[i]) for i, n in enumerate(sel)]
        pick = {"rf": (lambda r: 100 * r.rf, "Recovery, %"), "qo": (lambda r: r.f("qo"), "Oil rate, m³/d"), "wct": (lambda r: 100 * r.wct, "Water cut, %"), "p": (lambda r: r.pavg, "Pressure, bar"),
                "inc": (lambda r: (np.interp(base.t, r.t, r.cum["qo"]) - base.cum["qo"]) / 1e3, "Incremental oil, 10³ m³"), "npv": (lambda r: cashflow(r, e)["npv"], "Cumulative NPV, M$")}
        cs = st.columns(2)
        for q, (f, yl) in enumerate(pick.values()):
            with cs[q % 2]:
                plot(V.lines([(n, c.date(base.t if yl == pick["inc"][1] else r.t), f(r), col, None) for n, r, col in C_], "", yl, yl, 400))
    with t[2]:
        n = list(R)
        plot(V.scatter([S[i]["rf"] for i in n], [S[i]["npv"] for i in n], "Final recovery, %", "NPV, M$", "Recovery vs value", text=n, groups=[gl[grp[i]] for i in n], labels=True, height=620)); st.caption("Hover over crowded points to see their names.")
        pf = [i for i in n if not any(S[j]["rf"] > S[i]["rf"] and S[j]["npv"] > S[i]["npv"] for j in n)]
        st.write("**Pareto-optimal cases:** " + ", ".join(sorted(pf, key=lambda i: S[i]["rf"])))
    with t[3]:
        rows = _sweep(k, tuple(R), U.ver(k))
        x = [r_[0] for r_ in rows]
        plot(V.scatter([100 * r_[1] for r_ in rows], [100 * r_[2] for r_ in rows], "Volumetric sweep Ev, %", "Displacement Ed, %", "Two mechanisms: sweep and displacement", text=x, groups=[gl[grp[i]] for i in x], labels=True, height=600))
        note("Ev: share of initial oil in cells where So fell by at least 0.04. Ed: fraction displaced in those cells. Patterns mainly raise Ev; surfactant and miscible gas raise Ed.")
    with t[4]:
        df = pd.DataFrame([{"Strategy": n, "Group": gl[grp[n]], "RF, %": round(s["rf"], 2), "ΔRF, %": round(s["drf"], 2), "Incr. oil, 10³ m³": round(1e3 * s["inc"]), "NPV, M$": round(s["npv"]), "ΔNPV": round(s["dnpv"]),
                            "Final WCT, %": round(s["wct"], 1), "Pressure, bar": round(s["pavg"]), "New wells": s["n_new"], "Water inj., 10⁶ m³": round(s["wi"], 1), "Gas inj., 10⁶ m³": round(s["gi"]),
                            "Gas utilisation, m³/m³": None if not np.isfinite(s["gas_util"]) else round(s["gas_util"])} for n, s in S.items()]).sort_values("ΔRF, %", ascending=False)
        table(df, height=760); st.download_button("CSV", "# WEOR Lab: simulation results\n" + U.units.frame(df).to_csv(index=False), f"comparison_{k}.csv")


@st.cache_data(show_spinner=False)
def _sweep(k, names, _v):
    R = U.runs(k); _, _, m = U.best_model(k)
    return [(n, z["Ev"], z["Ed"]) for n in names if n in R and R[n].f("wi").max() + R[n].f("gi").max() + R[n].f("si").max() > 0 and len(R[n].snaps.get("so", [])) for z in [G.sweep(m.so0, R[n].snaps["so"][-1].astype(float), m.pvref)]]


def _hname(c):
    a, b = c.date([0.0, float(c.times[-1]) - 20])
    return f"History ({a.year}–{b.year})"


# ================================================================== 3-D viewer
def viewer():
    k = U.key(); c = U.case(k); g = c.grid; R = U.runs(k); mh, rh = U.best_history(k)
    head("3D viewer", "Saturation, pressure, CO₂, polymer and temperature through time")
    HN = _hname(c)
    a = st.columns([1.7, 1.2, 1.6, 1.2])
    n = a[0].selectbox("Run", [HN] + list(R), index=min(1, len(R)), key=U.lk("v_r")); r = rh if n == HN else R[n]
    wells = c.wells if n == HN else r.meta["wells"]
    pr = a[1].selectbox("Property", ["tern"] * ("sg" in r.snaps) + [p for p in ("so", "sw", "sg", "ss", "p", "cp", "cs", "sal", "T", "trac") if p in r.snaps], format_func=V.pname, key=U.lk("v_p"))
    yrs = [d.year for d in c.date(r.snap_t)]
    it = a[2].select_slider("Year", range(len(yrs)), len(yrs) - 1, format_func=lambda i: str(yrs[i]), key=f"v_t{len(yrs)}")
    mode = a[3].segmented_control("Mode", ["abs", "diff"], default="abs", format_func=lambda x: "Value" if x == "abs" else "Difference", key="v_m", required=True)
    b = st.columns([1.2, 1.2, 1.6, 1])
    ly = b[0].slider("Layers", 1, g.nz, (1, g.nz), key=f"v_l{g.nz}"); cut = b[1].slider("Cut-away (Y row)", 0, g.ny - 2, 0, key=f"v_c{g.ny}")
    if pr == "tern":
        z = [r.snaps[q][it].astype(float) for q in ("so", "sw", "sg")]
        if "ss" in r.snaps:
            z[2] = z[2] + r.snaps["ss"][it]
        v = V.ternary(*z); vis = g.active.copy(); vis[:, :, :ly[0] - 1] = False; vis[:, :, ly[1]:] = False; vis[:, :cut] = False
        plot(V.reservoir3d(g, v, "tern", wells, vis, zx=b[3].slider("Vertical scale", 2, 14, 7, key="v_z"), height=700, title=f"{V.pname(pr)} · {n} · {yrs[it]}"), "view3d")
        F = np.full((*g.active.shape, 3), np.nan); F[g.active] = v; x1, x2 = st.columns(2)
        with x1:
            kk = st.selectbox("Layer", range(g.nz), min(1, g.nz - 1), format_func=lambda i: c.fs.layers[i].name, key=U.lk(f"v_kt{g.nz}")); plot(V.map2d(g, F[:, :, kk], "tern", wells, height=420, title=f"{c.fs.layers[kk].name} · {yrs[it]}"))
        with x2:
            ix = st.slider("Section (Y row)", 1, g.ny, g.ny // 2, key=f"v_st{g.ny}") - 1; plot(V.section(g, v, "tern", "x", ix, wells=wells, height=420, title="Longitudinal section"))
        return
    v = r.snaps[pr][it].astype(float); lo, hi = {"so": (0, .8), "sw": (.15, 1), "sg": (0, .5), "ss": (0, .6), "trac": (0, 1)}.get(pr, (float(np.percentile(r.snaps[pr], .5)), float(np.percentile(r.snaps[pr], 99.5))))
    base = U.base_of(R); ttl = f"{V.pname(pr)} · {n} · {yrs[it]}"
    un_ = V.PROPS[pr][2]; un_ = f", {un_}" if un_ != "–" else ""
    thr = num(b[2], "slider", "Shown value range" + un_, float(lo), float(hi) + 1e-6, (float(lo), float(hi) + 1e-6), key=f"v_f_{pr}_{lo:.2f}_{hi:.2f}")
    zx = b[3].slider("Vertical scale", 2, 14, 7, key="v_z")
    vis = g.active.copy(); vis[:, :, :ly[0] - 1] = False; vis[:, :, ly[1]:] = False; vis[:, :cut] = False
    if thr[0] > lo + 1e-9 or thr[1] < hi - 1e-6:
        fv = g.full(v, -1e30); vis &= (fv >= thr[0]) & (fv <= thr[1])
    if mode == "diff" and base is not None and pr in base.snaps:
        ib = int(np.argmin(np.abs(np.array(base.snap_t) - r.snap_t[it]))); d_ = v - base.snaps[pr][ib].astype(float); mx = max(float(np.percentile(np.abs(d_), 99)), 1e-3)
        V.PROPS["div"] = ("Difference from base",) * 2 + (V.PROPS[pr][2], "div")
        plot(V.reservoir3d(g, d_, "div", wells, vis, False, -mx, mx, zx, 700, f"Δ {ttl}"), "view3d"); shown, prm_, lo2, hi2 = d_, "div", -mx, mx
    else:
        plot(V.reservoir3d(g, v, pr, wells, vis, False, lo, hi, zx, 700, ttl), "view3d"); shown, prm_, lo2, hi2 = v, pr, lo, hi
    x1, x2 = st.columns(2)
    with x1:
        kk = st.selectbox("Layer", range(g.nz), min(1, g.nz - 1), format_func=lambda i: c.fs.layers[i].name, key=U.lk(f"v_k{g.nz}"))
        plot(V.map2d(g, g.full(shown)[:, :, kk], prm_, wells, False, lo2, hi2, 420, f"{c.fs.layers[kk].name} · {yrs[it]}"))
    with x2:
        ix = st.slider("Section (Y row)", 1, g.ny, g.ny // 2, key=f"v_s{g.ny}") - 1
        plot(V.section(g, shown, prm_, "x", ix, False, lo2, hi2, wells, 420, "Longitudinal section"))
    with st.expander("Animation (selected layer)"):
        if U.button("Build animation", "bt_6"):
            plot(_anim(g, r.snaps[pr], kk, pr, yrs, lo, hi, wells))


def _anim(g, sn, kk, pr, yrs, lo, hi, wells):
    import plotly.graph_objects as go
    fig = V.map2d(g, g.full(sn[0].astype(float))[:, :, kk], pr, wells, False, lo, hi, 660)
    x, y, q, out = V._raster(g)
    fr = []
    for i, yy in enumerate(yrs):
        z = np.where(out, np.nan, g.full(sn[i].astype(float))[:, :, kk].ravel()[q])
        fr.append(go.Frame(data=[go.Heatmap(z=z.astype(np.float32))], traces=[0], name=str(yy)))
    fig.frames = fr
    fig.update_layout(margin=dict(b=175), updatemenus=[dict(type="buttons", x=0, xanchor="left", y=-.14, yanchor="top", direction="left", showactive=False, bgcolor=V.C("accent"), font=dict(color="#0a0f1e"), buttons=[dict(label="▶", method="animate", args=[None, dict(frame=dict(duration=650, redraw=True), fromcurrent=True)]), dict(label="❚❚", method="animate", args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))])])],
                      sliders=[dict(x=.14, len=.84, y=-.12, yanchor="top", currentvalue=dict(prefix="Year: "), steps=[dict(label=str(yy), method="animate", args=[[str(yy)], dict(mode="immediate", frame=dict(duration=0, redraw=True))]) for yy in yrs])])
    return fig


# ================================================================== flow diagnostics
def flow():
    k = U.key(); c = U.case(k); g = c.grid; R = U.runs(k)
    head("Flow diagnostics", "Streamlines, injector–producer allocation, sweep and heterogeneity")
    HN = _hname(c)
    n = st.selectbox("Run", [HN] + list(R), index=min(1, len(R)), key=U.lk("f_r"))
    m, fd, sl, wells = _flow(k, n if n != HN else None, U.ver(k))
    t = st.tabs(["Streamlines", "Allocation", "F–Φ and Lorenz", "Swept zones and travel time"])
    with t[0]:
        plot(V.streamlines3d(g, sl, wells, 700, "Streamlines from the injectors"), "sl3d")
        note("Pollock tracing on the period-average flux field. At faults a line follows the largest flux.")
    A = fd["alloc"]
    with t[1]:
        if A.size:
            x1, x2 = st.columns([1.4, 1])
            with x1:
                plot(V.heat(A, fd["prod"], fd["inj"], "Injector-to-producer flow, m³/d (reservoir)", "m³/d", height=max(360, 30 * len(fd["inj"]) + 120), fmt=".0f", text=A.shape[1] <= 26))
            sup = 100 * A.sum(0) / np.maximum(fd["ptot"], 1e-9)
            with x2:
                plot(V.hbar(fd["prod"], list(np.minimum(sup, 100)), "Share of production supported by injection, %", "%", V.C("water"), fmt=".0f"))
        else:
            st.info("This case has no injectors.")
    with t[2]:
        L = [(n if n != HN else HN, fd["phi"][::15], fd["F"][::15], V.C("accent"), None), ("Piston-like", [0, 1], [0, 1], V.C("muted"), "dot")]
        x1, x2 = st.columns([1.2, 1])
        with x1:
            plot(V.lines(L, "Storage Φ", "Flow F", f"Dynamic F–Φ · Lorenz coefficient {fd['lorenz']:.2f}", 440))
        with x2:
            if len(R):
                Z = [(q, _lor(k, q)) for q in R]; Z = [z for z in Z if np.isfinite(z[1]) and z[1] >= 0]
                plot(V.hbar([z[0] for z in Z], [z[1] for z in Z], "Lorenz coefficient (lower = more even)", "", height=max(440, 24 * len(Z))))
    with t[3]:
        kk = st.selectbox("Layer", range(g.nz), 1, format_func=lambda i: c.fs.layers[i].name, key=U.lk("f_k"), width=260); x1, x2 = st.columns(2)
        with x1:
            plot(V.map2d(g, g.full(np.minimum(fd["tof"] / 365.25, 60))[:, :, kk], "tof", wells, False, 0, 40, 430, "Time of flight from injectors, years"))
        with x2:
            if fd["C"].shape[1]:
                own = np.where(fd["C"].sum(1) > .3, fd["C"].argmax(1), np.nan) if fd["C"].size else None
                f = g.full(own)[:, :, kk]; ni = len(fd["inj"]); cat = V.C("cat"); cs_ = []
                for q in range(ni):
                    col = cat[q % 8]; cs_ += [[q / ni, col], [(q + 1) / ni, col]]
                fig = V.map2d(g, f, "layer", wells, False, -.5, ni - .5, 430, "Region swept by each injector", scale=cs_, contours=True)
                fig.data[0].colorbar.update(tickvals=list(range(ni)), ticktext=fd["inj"], title=dict(text="")); plot(fig)


@st.cache_resource(show_spinner=False, max_entries=12)
def _flow(k, n, _v):
    c = U.case(k); b, prm, m0 = U.best_model(k)
    if n is None:
        m, r = U.best_history(k); roles = None; wells = c.wells
    else:
        r = U.runs(k)[n]; m = c.model(prm, _defs(r)); roles = {w["name"]: w["kind"] for w in r.meta["wells"]}; wells = r.meta["wells"]
    return m, G.flow_diagnostics(m, r.flux, roles), G.streamlines(m, r.flux, 260, roles), wells


def _defs(r):
    from weor.model import WellDef
    return [WellDef(w["name"], [tuple(q) for q in w["cells"]], w["kind"] or 1, direction=w["dir"], new=w["new"]) for w in r.meta["wells"]]


@st.cache_data(show_spinner=False)
def _lor(k, n, _v=0):
    c = U.case(k); r = U.runs(k)[n]; m = c.model(U.best_model(k)[1], _defs(r))
    return G.flow_diagnostics(m, r.flux, {w["name"]: w["kind"] for w in r.meta["wells"]})["lorenz"]

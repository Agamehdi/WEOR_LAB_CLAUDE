"""study_pages.py - screening, optimisation, uncertainty, validation, methodology, export."""
import io
import json
import os
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import streamlit as st

from weor import fluids as FL, hm, optimize as O, screening as SC, validation as VA
from weor.case import DATA
from weor.economics import summary
from weor.model import I, P
from weor.strategies import library

from . import common as U
from .common import T, V, plot, kpis, head, note, num, table, nf


# ================================================================== screening
def screening():
    k = U.key(); c = U.case(k); m, r = U.best_history(k); f = c.fluid
    head("EOR screening", "Against the Taber, Martin and Seright (1997) criteria")
    s = m.last["st"]; w = m.pvref * m.so0
    _, mu = FL.oil_props(m.tab, m.fp, min(m.rsi, float(np.interp(r.pavg[-1], m.pvtinfo["p"], m.tab[:, 0]))), r.pavg[-1])
    sand = m.rock.kx > 5
    d = dict(api=f.api, mu=float(mu), so=100 * float((s.so * w).sum() / w.sum()), perm=float(np.exp(np.average(np.log(m.rock.kx[sand]), weights=w[sand] + 1e-9))), depth=float(np.average(m.depth, weights=w)), temp=float(f.temp))
    lab = dict(api="°API", mu="Oil viscosity, cP", so="Oil saturation, %", perm="Permeability, mD", depth="Depth, m", temp="Temperature, °C")
    cs = st.columns(6)
    v = {p: num(cs[i], "number_input", lab[p], 0.0, 1e5, float(np.round(d[p], 1)), key=f"s_{k}_{p}") for i, p in enumerate(SC.PROPS)}
    S = SC.screen(**v)
    x1, x2 = st.columns([1, 1.25])
    with x1:
        plot(V.hbar([z["en"] for z in S], [z["score"] for z in S], "Suitability score, %", "%", colors=[V.C("good") if not z["fail"] else V.C("cat")[3] if z["score"] > 60 else V.C("muted") for z in S], fmt=".0f", height=430))
    with x2:
        Z = np.array([[z["detail"][p] for p in SC.PROPS] for z in S])
        plot(V.heat(Z, [lab[p].split(",")[0] for p in SC.PROPS], [z["en"] for z in S], "By criterion (1 = met, blank = not critical)", "", height=430, zmin=0, zmax=1, fmt=".2f"))
    note("The score falls linearly outside the published limits (zero at 40% beyond) and is the geometric mean. The limits come from the paper; the scoring rule is this tool's own.")
    fmt = lambda c_: "–" if c_ is None else (f"> {c_[0]:.0f}" if c_[0] is not None and c_[1] is None else f"< {c_[1]:g}" if c_[0] is None and c_[1] is not None else f"{c_[0]:g}–{c_[1]:g}")
    table(pd.DataFrame([{"Method": z["en"], **{U.units.lab(lab[p]): fmt(z["crit"][p] if p not in ("depth", "temp") or z["crit"][p] is None else tuple(None if q is None else round(U.units.val(lab[p], q)) for q in z["crit"][p])) for p in SC.PROPS}, "Score, %": round(z["score"])} for z in S]))


# ================================================================== optimisation
def _vl(n):
    if n.startswith("w:"):
        return "Injector " + n[2:]
    if n.startswith("p:"):
        return "Producer " + n[2:]
    return T(*O.VAR_INFO[n][2:4]) if n in O.VAR_INFO else n


@st.cache_resource(show_spinner=False)
def _proxy(_z, tag):
    return O.Proxy(_z["names"], _z["lo"], _z["hi"]).fit(_z["X"], _z["y"])


def show_study(z, tag, base_val=None):
    px = _proxy(z, tag); lb = [_vl(n) for n in z["names"]]; ob = z["objective"]; un = "M$" if ob == "NPV" else ""
    y = z["y"] if ob != "RF" else 100 * z["y"]; un = "%" if ob == "RF" else un
    p, q2 = px.loo()
    kpis([("Best", nf(y.max(), 1), un, ob, V.C("good")), ("Simulations", str(len(y)), "", "LHS + EI", V.C("accent")),
          ("Surrogate accuracy", f"{q2:.2f}", "Q²", "leave-one-out", V.C("good") if q2 > .8 else V.C("pres"))] + ([("Base", nf(base_val, 1), un, f"gain {y.max()-base_val:+.1f}", V.C("muted"))] if base_val is not None else []))
    x1, x2 = st.columns(2)
    rd = np.array([r["round"] for r in z["res"]]); i = np.arange(1, len(y) + 1)
    with x1:
        fig = V.lines([("Best so far", i, np.maximum.accumulate(y), V.C("cat")[1], None)], "Simulation no.", f"{ob}, {un}", "Optimisation progress", 380, "closest",
                      marks=[("Initial design (LHS)", i[rd == 0], y[rd == 0], V.C("muted"), 7), ("Surrogate proposals", i[rd > 0], y[rd > 0], V.C("accent"), 8)])
        plot(fig)
    with x2:
        S, Tt = px.sobol()
        plot(V.hbar([U.units.lab(x) for x in lb], list(Tt), "Sensitivity: total Sobol index", "", V.C("accent"), max(380, 24 * len(lb) + 90)))
    x1, x2 = st.columns(2)
    with x1:
        sc = 100 if ob == "RF" else 1
        plot(V.scatter(list(z["y"] * sc), list(p * sc), "Simulator" + f", {un}", "Surrogate" + f", {un}", "Surrogate cross-validation", diag=True, height=400, size=8))
    with x2:
        o = np.argsort(-Tt)[:2]
        if len(o) == 2:
            a, b = o; n = 45; g1, g2 = np.linspace(z["lo"][a], z["hi"][a], n), np.linspace(z["lo"][b], z["hi"][b], n)
            X = np.tile(z["X"][z["best_i"]], (n * n, 1)); A, B = np.meshgrid(g1, g2); X[:, a], X[:, b] = A.ravel(), B.ravel()
            import plotly.graph_objects as go
            fig = go.Figure(go.Contour(x=g1, y=g2, z=(px.predict(X) * sc).reshape(n, n), colorscale=V.RAMPS["ss"], ncontours=16, line=dict(width=.6, color="rgba(255,255,255,.35)"), colorbar=dict(thickness=11, outlinewidth=0, tickfont=dict(size=11), title=dict(text=un, font=dict(size=11)))))
            fig.add_trace(go.Scatter(x=z["X"][:, a], y=z["X"][:, b], mode="markers", marker=dict(size=6, color="rgba(255,255,255,.75)", line=dict(color="#0a0f1e", width=1)), showlegend=False))
            fig.add_trace(go.Scatter(x=[z["X"][z["best_i"], a]], y=[z["X"][z["best_i"], b]], mode="markers", marker=dict(size=17, symbol="star", color="#fbd36b", line=dict(color="#0a0f1e", width=1.2)), showlegend=False))
            V.layout(fig, "Response surface (two main variables)", 400, legend=False, hover="closest"); fig.update_xaxes(title=lb[a]); fig.update_yaxes(title=lb[b]); plot(fig)
    st.markdown("**" + "Best values" + "**")
    uv = lambda n, v: U.units.val(_vl(n), v)
    table(pd.DataFrame([{"Variable": U.units.lab(_vl(n)), "Optimum": round(uv(n, v), 2), "Range": f"{uv(n, lo):.4g} – {uv(n, hi):.4g}"} for (n, v), lo, hi in zip(z["best"].items(), z["lo"], z["hi"])]))
    edge = [U.units.lab(_vl(n)) for (n, v), lo, hi in zip(z["best"].items(), z["lo"], z["hi"]) if min(v - lo, hi - v) < .02 * (hi - lo)]
    if edge:
        note(f"Variables at the edge of their range: {', '.join(edge)}. Their true optimum may lie outside the chosen range.")
    if "liq_factor" in z["names"] and Tt[z["names"].index("liq_factor")] > .5:
        note("Most of the gain comes from producing more liquid. Surface facility capacity is not limited separately in the model; keep this in mind when interpreting the result.")


def optimise():
    k = U.key(); c = U.case(k); z = U.pkl(k, "studies.pkl") or {}; R = U.runs(k); base = U.base_of(R)
    from weor.economics import Econ, cashflow
    e0 = Econ()
    by = {r.meta["strategy"]["name_en"]: r for r in R.values()}
    npv = lambda n: cashflow(by[n], e0)["NPV"] if n in by else None
    head("Optimisation and machine learning", "Gaussian-process surrogate, expected improvement, Sobol sensitivity and robust EnOpt")
    t = st.tabs(["Waterflood control", "WAG", "Polymer", "Robust (EnOpt)", "New study"])
    for tb, n, b in ((t[0], "waterflood", "Base: current waterflood"), (t[1], "wag", "CO₂ WAG"), (t[2], "polymer", "Polymer flood")):
        with tb:
            if n in z:
                show_study(z[n], f"{k}_{n}", npv(b)); note("Shipped studies use the default economic assumptions.")
            else:
                st.info("No stored result for this field; start one under “New study”.")
    with t[3]:
        if "enopt" in z:
            h = z["enopt"]; it = [a for a, _ in h["hist"]]; J = [b for _, b in h["hist"]]
            kpis([("Initial NPV", nf(J[0], 0), "M$", "mean of 4 test models", V.C("muted")), ("Optimised NPV", nf(J[-1], 0), "M$", f"{J[-1]-J[0]:+.0f}", V.C("good"))])
            x1, x2 = st.columns(2)
            with x1:
                plot(V.lines([("NPV", it, J, V.C("accent"), None)], "Iteration", "M$", "Robust optimisation: mean NPV", 400))
            w = [(n[2:], v) for n, v in h["best"].items() if n[1:2] == ":"]
            with x2:
                plot(V.hbar([a for a, _ in w], [b for _, b in w], "Optimal multipliers (1 = unchanged)", "", colors=[V.C("inj") if a.startswith("I") else V.C("prod") for a, _ in w], base=1.0, height=max(400, 23 * len(w))))
            note("Each control vector is tested on a different geological model, so the result is not tuned to a single one (Chen, Oliver & Zhang, 2009).")
            if sum(v for a_, v in w if a_.startswith("P")) > 1.05 * sum(a_.startswith("P") for a_, _ in w):
                note("The optimum also raises total liquid, so the gain is not from water reallocation alone. Surface facility capacity is not limited separately.")
        else:
            st.info("No stored result for this field.")
    with t[4]:
        L = library(k); a = st.columns([2, 1, 1, 1])
        bi = a[0].selectbox("Base strategy", range(len(L)), format_func=lambda i: L[i].name_en, key=U.lk("o_b"))
        ob = a[1].selectbox("Objective", ["NPV", "RF"], format_func=lambda x: {"NPV": "NPV", "RF": "Recovery"}[x]); n0 = a[2].number_input("Initial runs", 8, 200, 16, 4); rn = a[3].number_input("Refinement rounds", 0, 10, 2)
        inj = [w.name for w in c.wells if w.kind == I]
        opts = list(O.VAR_INFO) + [f"w:{n}" for n in inj]
        rel = {"polymer": ["c_poly", "slug", "liq_factor"], "wag": ["wag_ratio", "wag_cycle", "vrr"], "swag": ["wag_ratio", "vrr"], "fawag": ["wag_ratio", "wag_cycle", "c_surf"], "asp": ["c_surf", "c_alk", "slug"], "sp": ["c_surf", "c_poly", "slug"], "surfactant": ["c_surf", "slug"], "lowsal": ["salt", "vrr"], "hotwater": ["t_inj", "vrr"]}.get(L[bi].method, ["vrr", "liq_factor"])
        vs = st.multiselect("Variables", opts, rel, format_func=_vl, key=f"o_v{bi}_{U.i18n.lang()}")
        rg = {}; cs = st.columns(3)
        for q, n in enumerate(vs):
            lo, hi = O.VAR_INFO[n][:2] if n in O.VAR_INFO else (0.0, 2.0)
            rg[n] = num(cs[q % 3], "slider", _vl(n), float(lo) * .5, float(hi) * 1.5, (float(lo), float(hi)), key=f"o_r{bi}_{n}")
        if len(vs) >= 1 and U.button("Start study", "bt_1", type="primary"):
            bar = st.progress(0.0, "Simulations running…")
            out = O.study(k, U.best_model(k)[0], L[bi], rg, int(n0), int(rn), min(os.cpu_count() or 4, 8), ob, U.econ(), progress=lambda f: bar.progress(min(f, 1.), f"{100*f:.0f}%")); bar.empty()
            st.session_state["study"] = (k, out, id(out))
        s = st.session_state.get("study")
        if s and s[0] == k:
            show_study(s[1], str(s[2]))


# ================================================================== uncertainty
def uncertainty():
    k = U.key(); c = U.case(k); z = U.pkl(k, "ensemble_forecast.pkl"); ref = U.pkl(k, "reference_forecast.pkl") or {}
    head("Forecast uncertainty", "The same plan on many calibrated models and on the hidden reference field")
    if not z:
        st.info("No stored ensemble forecast for this field."); return
    L = {s.name_en: s for s in library(k)}; nm = lambda n: L[n].name_en if n in L else n
    runs = {n: [r for r in v if r and "error" not in r] for n, v in z["runs"].items()}; runs = {n: v for n, v in runs.items() if v}
    bn = "Base: current waterflood"; ne = len(z["members"])
    t = st.tabs(["Fan chart", "P10–P90 by strategy", "Post-audit on the reference", "Distribution"])
    with t[0]:
        n = st.selectbox("Strategy", list(runs), format_func=nm, key=U.lk("u_n")); v = runs[n]; d = c.date(v[0]["t"]); x1, x2 = st.columns(2); rf = ref.get(n, {})
        A = np.array([r["qo"] for r in v]); B = np.array([r["np"] / r["stoiip"] * 100 for r in v]); W = np.array([100 * r["qw"] / np.maximum(r["qo"] + r["qw"], 1e-9) for r in v]); Pp = np.array([r["pavg"] for r in v])
        gt = lambda f: f(rf) if "qo" in rf else None
        with x1:
            plot(V.fan(d, None, A, None, "m³/d", "Oil rate", None, gt(lambda r: r["qo"]), height=400)); plot(V.fan(d, None, W, None, "%", "Water cut", None, gt(lambda r: 100 * r["qw"] / np.maximum(r["qo"] + r["qw"], 1e-9)), height=400))
        with x2:
            plot(V.fan(d, None, B, None, "%", "Recovery factor", None, gt(lambda r: 100 * r["np"] / r["stoiip"]), height=400)); plot(V.fan(d, None, Pp, None, "bar", "Average pressure", None, gt(lambda r: r["pavg"]), height=400))
        note(f"{ne} models. Dashed line: the same plan on the hidden reference. P10 is the low and P90 the high percentile here.")
    inc = {}
    for n in runs:
        if n == bn: continue
        a = z["runs"][n]; b = z["runs"][bn]
        inc[n] = np.array([100 * (x["dNp"] / x["stoiip"] - y["dNp"] / y["stoiip"]) for x, y in zip(a, b) if x and y and "error" not in x and "error" not in y])
    with t[1]:
        import plotly.graph_objects as go
        o = sorted(inc, key=lambda n: np.median(inc[n])); fig = go.Figure()
        for n in o:
            q = np.percentile(inc[n], [10, 50, 90]); fig.add_trace(go.Scatter(x=[q[0], q[2]], y=[nm(n)] * 2, mode="lines", line=dict(color=V.C("accent"), width=9), opacity=.45, showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[np.median(inc[n]) for n in o], y=[nm(n) for n in o], mode="markers", name="P50", marker=dict(size=12, color=V.C("accent"), line=dict(color=V.C("solid"), width=2)), hovertemplate="%{y}: P50 %{x:.2f}%<extra></extra>"))
        if bn in ref and "RF" in ref[bn]:
            f = [(n, 100 * (ref[n]["RF"] - ref[bn]["RF"])) for n in o if "RF" in ref.get(n, {})]
            fig.add_trace(go.Scatter(x=[a[1] for a in f], y=[nm(a[0]) for a in f], mode="markers", name="Actual on the reference", marker=dict(size=13, symbol="diamond-open", color=V.C("ref"), line=dict(width=2.4, color=V.C("ref")))))
        V.layout(fig, "Incremental recovery vs base: P10–P50–P90, % OOIP", 90 + 46 * len(o), hover="closest"); fig.update_yaxes(automargin=True)
        xs = np.concatenate([np.percentile(inc[n], [10, 90]) for n in o] + [[100 * (ref[n]["RF"] - ref[bn]["RF"]) for n in o if "RF" in ref.get(n, {}) and "RF" in ref.get(bn, {})]]); pad = .05 * (xs.max() - xs.min())
        fig.update_xaxes(title="%", range=[min(xs.min() - pad, 0), xs.max() + pad]); plot(fig)
        if bn in ref and "RF" in ref[bn] and f:
            hit = sum(np.percentile(inc[n], 10) <= y <= np.percentile(inc[n], 90) for n, y in f)
            note(f"The reference falls inside P10–P90 for {hit} of {len(f)} strategies (about 80% expected of an ideal ensemble). If fewer, the ensemble understates uncertainty; say so in the dissertation.")
        table(pd.DataFrame([{"Strategy": nm(n), "P10": round(np.percentile(inc[n], 10), 2), "P50": round(np.percentile(inc[n], 50), 2), "P90": round(np.percentile(inc[n], 90), 2), "Probability of gain, %": round(100 * np.mean(inc[n] > 0)),
                             "Reference": round(100 * (ref[n]["RF"] - ref[bn]["RF"]), 2) if "RF" in ref.get(n, {}) and "RF" in ref.get(bn, {}) else None} for n in reversed(o)]))
    with t[2]:
        R = {r.meta["strategy"]["name_en"]: r for r in U.runs(k).values()}; C = [n for n in ref if "RF" in ref[n] and n in R and n != bn]
        if C and bn in ref and bn in R:
            x = [100 * (R[n].cum["qo"][-1] - R[bn].cum["qo"][-1]) / R[bn].stoiip for n in C]; y = [100 * (ref[n]["RF"] - ref[bn]["RF"]) for n in C]
            from scipy.stats import spearmanr
            rh = spearmanr(x, y).statistic; g = ["Waterflood" if L[n].group == "wf" else "EOR" for n in C]
            plot(V.scatter(x, y, "Model forecast: ΔRF, %", "Reference field: ΔRF, %", "Does the model rank strategies correctly?", text=[nm(n) for n in C], groups=g, diag=True, height=600, labels=True))
            kpis([("Rank correlation", f"{rh:.2f}", "Spearman ρ", "1 = identical ranking", V.C("good")), ("Mean error", f"{np.mean(np.array(x)-y):+.2f}", "% OOIP", "model − reference", V.C("accent"))])
            note("Only possible on a model field, where the truth is known: the plan is designed on the calibrated model and then carried out on the hidden reference.")
    with t[3]:
        sel = st.multiselect("Strategies", list(runs), list(runs)[:3], format_func=nm, max_selections=5, key=f"u_s_{U.i18n.lang()}"); x1, x2 = st.columns(2)
        with x1:
            if sel:
                cu = [(nm(n), np.sort([100 * r["RF"] for r in runs[n]]), np.linspace(1, 0, len(runs[n])), V.C("cat")[i], None) for i, n in enumerate(sel)]
                plot(V.lines(cu, "Final recovery, %", "Exceedance probability", "Exceedance curve: recovery", 420, "closest", legend=True))
        with x2:
            if sel:
                cu = [(nm(n), np.sort([r["NPV"] for r in runs[n]]), np.linspace(1, 0, len(runs[n])), V.C("cat")[i], None) for i, n in enumerate(sel)]
                plot(V.lines(cu, "NPV, M$", "Exceedance probability", "Exceedance curve: NPV", 420, "closest", legend=True))


# ================================================================== validation
def validation():
    head("Simulator validation", "Against analytical solutions and the independent simulator OPM Flow")
    t1, t2 = st.tabs(["Analytical solutions (live)", "OPM Flow"])
    with t1:
        with st.spinner("Running…"):
            Z = _val()
        cs = st.columns(2)
        for q, r in enumerate(Z):
            with cs[q % 2]:
                L = [("Analytical", r["ax"], r["ana"], V.C("cat")[1], None)] if r["ana"] is not None else []
                fig = V.lines(L, r["xl"], r["yl"], r["en"], 350, "closest", marks=[("Simulator", r["x"][::3], r["sim"][::3], V.C("accent"), 5)]); fig.update_xaxes(range=[0, float(np.max(r["x"]))]); plot(fig)
                st.markdown(f'<span class="pill {"ok" if r["ok"] else "err"}">{"✓" if r["ok"] else "✗"} {r["metric"]:.2g}</span> <span class="caption">{r["unit"]} · {"limit"} {r["crit"]:g} {("· " + U.units.text(r["note"])) if r["note"] else ""}</span>', unsafe_allow_html=True)
    with t2:
        fn = os.path.join(DATA, "opm_check.npz")
        if not os.path.exists(fn):
            st.info("data/opm_check.npz " + "missing"); return
        with np.load(fn, allow_pickle=False) as z:
            z = {a: z[a] for a in z.files}
        nm = {"wf": "Waterflood", "wag": "Hydrocarbon WAG", "dep": "Depletion below bubble point"}
        rows = []
        for cs_ in ("wf", "wag", "dep"):
            st.markdown(f"##### {nm[cs_]}"); tt = z[cs_ + "_t"] / 365.25; cs = st.columns(4)
            for x, (v, l, col) in zip(cs, (("FOPT", "Cum. oil, 10⁶ m³", "oil"), ("FWPT", "Cum. water, 10⁶ m³", "water"), ("FGPT", "Cum. gas, 10⁶ m³", "gas"), ("FPR", "Pressure, bar", "pres"))):
                s = 1 if v == "FPR" else 1e6; a, b = z[f"{cs_}_opm_{v}"], z[f"{cs_}_{v}"]
                with x:
                    plot(V.lines([("WEOR Lab", tt, b / s, V.C(col), None)], "years", "", l, 300, "closest", marks=[("OPM Flow", tt[::5], a[::5] / s, None, 6)], legend=True))
            rows.append({"Case": nm[cs_], **{l: f"{100*(z[f'{cs_}_{v}'][-1]/z[f'{cs_}_opm_{v}'][-1]-1):+.2f}%" for v, l in (("FOPT", "Oil"), ("FWPT", "Water"), ("FGPT", "Gas"), ("FPR", "Pressure"))}})
        table(pd.DataFrame(rows))
        note(f"Same corner-point model (3 faults, {int(z['ncell'])} active cells, 11 wells, Fetkovich aquifer), 8 years. The table shows final differences. Polymer, solvent and thermal modules were checked only against analytical solutions, surfactant and foam only by mass balance.")


@st.cache_resource(show_spinner=False)
def _val():
    return VA.run_all()


# ================================================================== methodology
def method():
    head("Methodology", "Equations, assumptions, limitations and references")
    fn = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "method.md")
    with open(fn, encoding="utf-8") as f:
        for part in f.read().split("\n---\n"):
            ttl, _, body = part.strip().partition("\n")
            with st.expander(ttl.lstrip("# "), expanded=False):
                st.markdown(body)


# ================================================================== export
def export():
    k = U.key(); c = U.case(k); R = U.runs(k)
    head("Export", "Tables, figures, report and simulator decks")
    note("The camera button above every figure saves a high-resolution PNG. Choose “Background: White” in the sidebar for print. Tables and files use the selected units; the simulator deck is always metric.")
    x1, x2 = st.columns(2)
    with x1:
        st.markdown("##### " + "Excel report")
        st.caption("Comparison, yearly profiles, history, match quality, inputs")
        if U.button("Build Excel", "bt_2"):
            st.download_button("Download (.xlsx)", excel(k), f"weor_{k}.xlsx")
        st.markdown("##### " + "Interactive HTML report")
        st.caption("Main figures in one file")
        if U.button("Build HTML", "bt_3"):
            with st.spinner("…"):
                st.download_button("Download (.html)", html(k), f"weor_{k}.html")
    with x2:
        st.markdown("##### " + "Eclipse / OPM / tNavigator deck")
        st.caption("Grid, faults, rock, PVT, saturation tables, wells and schedule. For waterflood, depletion and hydrocarbon WAG only.")
        w = st.selectbox("Content", ["hist", "pred"], format_func=lambda x: "History" if x == "hist" else "History + base waterflood (20 years, fixed targets)")
        if U.button("Build deck", "bt_4"):
            st.download_button("Download (.DATA)", deck(k, w == "pred"), f"WEOR_{k}.DATA")
        st.markdown("##### " + "Geological model")
        _, _, m = U.best_model(k); g = c.grid
        df = pd.DataFrame(dict(I=g.ijk[:, 0] + 1, J=g.ijk[:, 1] + 1, K=g.ijk[:, 2] + 1, X=g.xc[g.ijk[:, 0], g.ijk[:, 1]], Y=g.yc[g.ijk[:, 0], g.ijk[:, 1]], DEPTH=m.depth, PORO=m.rock.poro, PERMX=m.rock.kx, PERMZ=m.rock.kz, NTG=m.rock.ntg, SWAT=m.sw0, SOIL=m.so0)).round(4)
        st.download_button("Cell properties (CSV)", "# WEOR Lab: calibrated model (metric units)\n" + df.to_csv(index=False), f"grid_{k}.csv")


def deck(k, pred):
    from weor.export_deck import deck as D
    from weor.case import MONTH, INJ_SALT
    c = U.case(k); o = c.obs; _, _, m = U.best_model(k); cs = c.cs; sch = []; R = U.runs(k); b = U.base_of(R)
    n = len(o.t) + (240 if pred else 0)
    for i in range(n):
        d = {}
        for q, w in enumerate(m.wells):
            if i < len(o.t):
                v = o.liq[i, q] if w.kind == P else o.inj[i, q]
            elif b is not None:
                j = b.wells.index(w.name); v = (b.rate["qo"][i - len(o.t), j] + b.rate["qw"][i - len(o.t), j]) if w.kind == P else b.rate["wi"][i - len(o.t), j]
            else:
                v = 0
            d[w.name] = dict(on=int(v > .1), kind=w.kind, target=float(v), bhplim=cs.bhp_prod if w.kind == P else cs.bhp_inj, qw=float(v), qg=0.)
        sch.append(d)
    return D(m, f"WEOR Lab {k}", "1 'JAN' 2012", sch, [MONTH] * n)


_SUM = {"qo_cum": "oil produced, 10⁶ m³", "pavg": "final pressure, bar", "wi": "water injected, 10⁶ m³", "gi": "gas injected, 10⁶ m³", "qw_cum": "water produced, 10⁶ m³", "inc": "incremental, 10⁶ m³", "gas_util": "gas utilisation, m³/m³"}


def excel(k):
    c = U.case(k); o = c.obs; R = U.runs(k); base = U.base_of(R); e = U.econ(); d = U.H(k); b = io.BytesIO()
    from .data_pages import _quality
    with pd.ExcelWriter(b, engine="openpyxl") as w:
        pd.DataFrame({"WEOR Lab": ["Synthetic field: observations are computed from a reference model plus measurement error.", f"Field: {c.fs.name}", f"Active cells: {c.grid.n}", "All forecasts are simulator output on the calibrated model."]}).to_excel(w, sheet_name="README", index=False)
        pd.DataFrame([dict(strategy=n, **{_SUM.get(q, q): (U.units.val(_SUM[q], v) if q in _SUM else v) for q, v in summary(r, e, base).items() if q != "name"}) for n, r in R.items()]).rename(columns=U.units.lab).to_excel(w, sheet_name="Comparison", index=False)
        Y = []
        for n, r in R.items():
            yr = np.array([x.year for x in c.date(r.t - 1)])
            for y in np.unique(yr):
                s = yr == y; Y.append(dict(strategy=n, year=int(y), oil_m3d=r.f("qo")[s].mean(), water_m3d=r.f("qw")[s].mean(), winj_m3d=r.f("wi")[s].mean(), gasinj_m3d=(r.f("gi") + r.f("si"))[s].mean(), wct=r.wct[s].mean(), pressure_bar=r.pavg[s].mean(), RF=r.rf[s][-1]))
        U.units.frame(pd.DataFrame(Y)).to_excel(w, sheet_name="Yearly forecast", index=False)
        from .data_pages import field_obs
        fo_ = field_obs(o)
        U.units.frame(pd.DataFrame({"date": [x.date() for x in c.date(o.t)], "oil_m3d": fo_["qo"], "water_m3d": fo_["qw"], "liquid_m3d": fo_["liq"], "gas_m3d": fo_["qg"], "gor": fo_["gor"], "winj_m3d": o.inj.sum(1)})).to_excel(w, sheet_name="History", index=False)
        pd.DataFrame(_quality(k)["post"]).to_excel(w, sheet_name="Match quality", index=False)
        pd.DataFrame(d["post_s"], columns=d["names"]).to_excel(w, sheet_name="Posterior parameters", index=False)
        pd.DataFrame([dict(parameter=a, value=str(v)) for a, v in {**asdict(e), **c.fluid.to_dict(), **U.best_model(k)[2].rf.to_dict()}.items()]).to_excel(w, sheet_name="Inputs", index=False)
        for s in w.sheets.values():
            for col in s.columns:
                s.column_dimensions[col[0].column_letter].width = min(46, max(len(str(x.value or "")) for x in col[:40]) + 2)
    return b.getvalue()


def html(k):
    import plotly.io as pio
    c = U.case(k); g = c.grid; o = c.obs; R = U.runs(k); base = U.base_of(R); e = U.econ(); d = U.H(k); dd = c.date(o.t); b = hm.best_member(d); _, _, m = U.best_model(k)
    old = V.theme(); V.set_theme("print")
    try:
        S = {n: summary(r, e, base) for n, r in R.items()}; ns = [n for n in R if R[n] is not base]; lq = np.maximum(o.liq.sum(1), 1e-9)
        fo = {q: np.where(np.isfinite(d[q + "_sim_qo"]), d[q + "_sim_qo"], 0).astype(float).sum(2) for q in ("prior", "post")}
        top = sorted(ns, key=lambda n: -S[n]["drf"])[:6]
        F = [V.reservoir3d(g, m.so0, "so", c.wells, height=620, cmin=0, cmax=.8, title="Initial oil saturation"),
             V.map2d(g, g.full(m.rock.kx)[:, :, 1], "k", c.wells, True, title="Permeability, layer A2"), V.section(g, m.rock.kx, "k", "x", g.ny // 2, True, wells=c.wells, title="Longitudinal section"),
             V.fan(dd, fo["prior"], fo["post"], o.qo.sum(1), "m³/d", "Oil rate: history match", fo["post"][b], None, dd[c.cs.n_hist - c.cs.n_blind - 1], 440),
             V.fan(dd, 100 * (1 - fo["prior"] / lq), 100 * (1 - fo["post"] / lq), 100 * o.qw.sum(1) / lq, "%", "Water cut", None, None, dd[c.cs.n_hist - c.cs.n_blind - 1], 440)]
        if ns:
            F += [V.hbar(ns, [S[n]["drf"] for n in ns], "Incremental recovery, % OOIP", "%", fmt="+.1f"), V.hbar(ns, [S[n]["dnpv"] for n in ns], "NPV change, M$", "", fmt="+.0f"),
                  V.lines([(U.label(base), c.date(base.t), 100 * base.rf, V.C("muted"), None)] + [(n, c.date(R[n].t), 100 * R[n].rf, V.C("cat")[i], None) for i, n in enumerate(top)], "", "%", "Recovery factor", 480)]
        for f in F:
            U.units.figure(f)
        H = "".join(pio.to_html(f, full_html=False, include_plotlyjs=(True if i == 0 else False), config=U.CFG) for i, f in enumerate(F))
    finally:
        V.set_theme(old)
    ttl = "Waterflood and EOR report"
    return f"<!doctype html><meta charset='utf-8'><title>WEOR Lab</title><body style='font-family:Segoe UI,Arial;max-width:1150px;margin:30px auto;color:#16181d'><h1>{ttl}: {c.fs.name}</h1><p style='color:#555b66;font-size:.9rem'>{'The field is a synthetic model: observation points are the reference model output with measurement error added.'}</p>{H}</body>"

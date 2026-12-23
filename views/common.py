"""common.py - shared state, caching and widgets of the Streamlit application."""
from __future__ import annotations

import os
import re
import threading
import pickle
from dataclasses import asdict

import numpy as np
import pandas as pd
import streamlit as st

from weor import hm, i18n, optimize as O, plots as V, store, units
from weor.case import DATA
from weor.economics import Econ, summary
from weor.i18n import T
from weor.model import I, P
from weor.strategies import Strategy, library, run_strategy

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, .stMarkdown, .stText, button, input, textarea, select {
  font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}
.stApp {
  background:
    radial-gradient(1200px 600px at 10% -10%, rgba(124,156,255,0.10), transparent 60%),
    radial-gradient(900px 500px at 100% 0%, rgba(34,211,238,0.07), transparent 60%),
    #0a0f1e;
}
.block-container { padding-top: 3.4rem; padding-bottom: 3rem; max-width: 1500px; }
h1, h2, h3, h4 { letter-spacing: -0.01em; }
h3 { font-weight: 650 !important; }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0d1428 0%, #0a0f1e 100%);
  border-right: 1px solid #1c2647;
}
.stTabs [data-baseweb="tab-list"] { gap: 2px; border-bottom: 1px solid #1f2a4d; flex-wrap: wrap; }
.stTabs [data-baseweb="tab"] {
  height: 42px; padding: 0 14px; border-radius: 10px 10px 0 0; color: #98a2bb; font-weight: 500;
}
.stTabs [aria-selected="true"] { color: #e8ecf6 !important; background: rgba(124,156,255,0.10); }
.stTabs [data-baseweb="tab-highlight"] { background: linear-gradient(90deg,#7c9cff,#22d3ee); height: 3px; }
div[data-testid="stExpander"] details { border: 1px solid #1f2a4d; border-radius: 12px; background: rgba(18,26,51,0.55); }
div[data-testid="stMetric"] { background: rgba(18,26,51,0.6); border: 1px solid #1f2a4d; border-radius: 14px; padding: 12px 14px; }
.hero {
  border: 1px solid #22305a; border-radius: 18px; padding: 16px 24px; margin-bottom: 14px;
  background: linear-gradient(135deg, rgba(124,156,255,0.13), rgba(34,211,238,0.06) 55%, rgba(10,15,30,0.2));
}
.hero h1 { font-size: 1.65rem; margin: 0 0 4px 0; padding: 0 !important; font-weight: 700; color: #f2f5ff; }
.hero p { margin: 0; color: #a8b2cc; font-size: 0.95rem; }
.pill { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.75rem; font-weight: 600;
        margin-right: 6px; border: 1px solid; vertical-align: middle; }
.pill.ok { color: #6ee7a0; border-color: rgba(10,172,35,0.55); background: rgba(10,172,35,0.10); }
.pill.warn { color: #fbd36b; border-color: rgba(251,179,21,0.55); background: rgba(251,179,21,0.10); }
.pill.err { color: #ff9a9a; border-color: rgba(220,60,61,0.6); background: rgba(220,60,61,0.12); }
.pill.info { color: #9fb6ff; border-color: rgba(124,156,255,0.55); background: rgba(124,156,255,0.10); }
.pill.mute { color: #98a2bb; border-color: #2a3557; background: rgba(42,53,87,0.25); }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(142px, 1fr)); gap: 10px; margin: 6px 0 14px 0; }
.kpi { position: relative; overflow: hidden; border: 1px solid #1f2a4d; border-radius: 14px; padding: 12px 14px 12px 16px;
       background: linear-gradient(180deg, rgba(21,31,59,0.85), rgba(14,21,42,0.85)); }
.kpi::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px; background: var(--accent, #7c9cff); }
.kpi .lab { color: #98a2bb; font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.06em; font-weight: 600; }
.kpi .val { color: #f2f5ff; font-size: 1.45rem; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
.kpi .unit { color: #98a2bb; font-size: 0.85rem; font-weight: 500; margin-left: 4px; }
.kpi .sub { color: #7f89a3; font-size: 0.78rem; margin-top: 2px; }
.card { border: 1px solid #1f2a4d; border-radius: 14px; padding: 14px 16px; background: rgba(18,26,51,0.55); margin-bottom: 10px; }
.card h4 { margin: 0 0 6px 0; font-size: 1.0rem; }
.vcard { border: 1px solid #1f2a4d; border-radius: 14px; padding: 12px 14px; background: rgba(18,26,51,0.55); height: 100%; }
.vcard .t { font-weight: 650; font-size: 0.98rem; color: #eef1fa; }
.vcard .m { color: #c9d1e6; font-size: 0.86rem; margin-top: 4px; }
.vcard .c { color: #8892ab; font-size: 0.78rem; margin-top: 2px; }
.section-title { font-size: 1.05rem; font-weight: 650; color: #e8ecf6; margin: 8px 0 2px 0; }
.caption { color: #8f99b3; font-size: 0.85rem; }
.cap-table td, .cap-table th { padding: 6px 10px; border-bottom: 1px solid #1f2a4d; font-size: 0.88rem; }
.cap-table { border-collapse: collapse; width: 100%; }
.cap-table th { text-align: left; color: #98a2bb; font-weight: 600; }
code { color: #b9c7ff !important; }
.kpi .sub b { color:#c9d1e6; }
.note { color:#98a2bb; font-size:.88rem; line-height:1.5; margin:2px 0 10px 0; }
.stTabs [data-baseweb="tab-list"] { gap: 2px; }
[data-testid="stSidebarNav"] span { font-size:.9rem; }
[data-testid="stSidebarNavLink"] { padding-top:2px !important; padding-bottom:2px !important; min-height:0 !important; height:27px !important; margin:1px 0 !important; }
[data-testid="stSidebarNavItems"] { padding-top:0 !important; margin-bottom:0 !important; }
[data-testid="stSidebarHeader"] { height:2.4rem !important; margin-bottom:0 !important; }
[data-testid="stNavSectionHeader"] { padding-top:6px !important; padding-bottom:2px !important; min-height:0 !important; }
[data-testid="stSidebarContent"] { display:flex; flex-direction:column; }   /* field, language, background and units above the page list */
[data-testid="stSidebarHeader"] { order:0; } [data-testid="stSidebarUserContent"] { order:1; padding-top:0 !important; padding-bottom:0 !important; padding-left:0 !important; padding-right:0 !important; margin:0; } [data-testid="stSidebarNav"] { order:2; margin-top:.9rem; }
[data-testid="stSidebarNavSeparator"] { display:none; }
[data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] { gap:.55rem; }
.flow { display:grid; grid-template-columns:repeat(auto-fit,minmax(156px,1fr)); gap:10px; margin:8px 0 16px 0; }
.flow div { border:1px solid #1f2a4d; border-radius:14px; padding:12px 14px; background:rgba(18,26,51,.55); }
.flow b { display:block; color:#f2f5ff; font-size:.95rem; margin-bottom:3px; } .flow span { display:block; color:#98a2bb; font-size:.83rem; line-height:1.4; }
[data-testid="stButtonGroup"] [role="toolbar"], [data-testid="stButtonGroup"] [role="radiogroup"] { flex-wrap:wrap !important; mask-image:none !important; -webkit-mask-image:none !important; overflow:visible !important; row-gap:6px; }
.stMarkdown table td, .stMarkdown table th { border-color:#1f2a4d !important; }
</style>
"""

# the white variant uses the same rules with light-surface steps of the same colours
_LIGHT = {"#0a0f1e": "#ffffff", "#0d1428": "#f7f9fc", "#1c2647": "#dfe4ee", "#1f2a4d": "#dde3ee", "#22305a": "#d3dcf0", "#98a2bb": "#5a6275", "#e8ecf6": "#1a1f2e",
          "#f2f5ff": "#121624", "#a8b2cc": "#4a5266", "#7f89a3": "#667085", "#c9d1e6": "#39415a", "#eef1fa": "#121624", "#8892ab": "#667085", "#8f99b3": "#5a6275",
          "#b9c7ff": "#2f4bb8", "#e9d7a6": "#6b4e00", "#2a3557": "#ccd4e2", "#6ee7a0": "#0a6b1e", "#fbd36b": "#8a5a00", "#ff9a9a": "#a61e1e", "#9fb6ff": "#2f4bb8",
          "#7c9cff": "#3b5bdb", "#22d3ee": "#0891b2",
          "rgba(18,26,51,0.55)": "#ffffff", "rgba(18,26,51,.55)": "#ffffff", "rgba(18,26,51,0.6)": "#ffffff", "rgba(21,31,59,0.85)": "#ffffff", "rgba(14,21,42,0.85)": "#f8fafd",
          "rgba(10,15,30,0.2)": "rgba(255,255,255,0.2)", "rgba(42,53,87,0.25)": "rgba(42,53,87,0.06)"}


def css(theme="dark"):
    if theme == "dark":
        return CSS
    return re.sub("|".join(map(re.escape, sorted(_LIGHT, key=len, reverse=True))), lambda m: _LIGHT[m.group(0)], CSS)


NATIVE = {"dark": dict(base="dark", primaryColor="#7c9cff", backgroundColor="#0a0f1e", secondaryBackgroundColor="#121a33", textColor="#e8ecf6"),
          "print": dict(base="light", primaryColor="#3b5bdb", backgroundColor="#ffffff", secondaryBackgroundColor="#f1f4f9", textColor="#1a1f2e")}


def native_theme(theme):
    """Streamlit's own widgets and tables take their colours from the server configuration, which reaches the
    browser at the start of a run: set it and run once more when it does not fit the chosen background."""
    from streamlit import config
    want, S = NATIVE[theme], st.session_state
    fits = all(config.get_option("theme." + n) == v for n, v in want.items())
    for n, v in want.items():
        config.set_option("theme." + n, v)
    S["_native"] = 0 if fits else S.get("_native", 0) + 1
    if 0 < S["_native"] < 4:            # another tab may use the other background: give up after three tries
        st.rerun()


def button(label, key, box=None, **kw):
    """Button whose click is kept in the session, so that a rerun for the theme cannot lose it."""
    S = st.session_state
    (box or st).button(label, key=key, on_click=lambda: S.update(_clicked=key), **kw)
    if S.get("_clicked") == key:
        del S["_clicked"]
        return True
    return False


FIELDS = {"anticline": ("Zirve-S · antiklinal", "Zirve-S · anticline"),
          "heavy": ("Dayaz-S · viscous oil", "Dayaz-S · viscous oil"),
          "gascap": ("Qraben-S · gas cap", "Qraben-S · gas cap")}


# ------------------------------------------------------------------ cached data
def is_project(k):
    return k.startswith("projects/")


def ver(k):
    """Changes whenever the results of a project change; part of the cache keys."""
    if not is_project(k):
        return 0
    f = os.path.join(DATA, k)
    return tuple(os.path.getmtime(os.path.join(f, n)) if os.path.exists(os.path.join(f, n)) else 0 for n in ("run.json", "history.npz"))


@st.cache_resource(show_spinner=False)
def _case(key):
    return hm.get_case(key)


def case(key):
    return hm.get_case(key) if is_project(key) else _case(key)


@st.cache_resource(show_spinner=False)
def hmdata(key, _stamp=0):
    return hm.load_hm(key)


def H(key):
    fn = os.path.join(DATA, key, "hm.npz")
    return hmdata(key, os.path.getmtime(fn) if os.path.exists(fn) else 0)


@st.cache_resource(show_spinner=False, max_entries=60)
def _load(fn, _stamp):
    return store.load_result(fn)


@st.cache_resource(show_spinner=False)
def reference(key):
    with np.load(os.path.join(DATA, key, "reference.npz")) as z:
        return {k: z[k] for k in z.files}


@st.cache_resource(show_spinner=False)
def _pkl(fn, _stamp):
    with open(fn, "rb") as f:
        return pickle.load(f)


def pkl(key, name):
    fn = os.path.join(DATA, key, name)
    return _pkl(fn, os.path.getmtime(fn)) if os.path.exists(fn) else None


def best_model(key):
    return _best_model(key, ver(key))


def best_history(key):
    return _best_history(key, ver(key))


@st.cache_resource(show_spinner=False, max_entries=8)
def _best_model(key, _v):
    c = case(key)
    if is_project(key):
        return 0, None, c.model()
    d = H(key)
    b = hm.best_member(d)
    return b, d["post"][b], c.model(d["post"][b])


@st.cache_resource(show_spinner=False, max_entries=8)
def _best_history(key, _v):
    c = case(key)
    if is_project(key):
        return c.simulate()
    b, prm, _ = best_model(key)
    nh = c.cs.n_hist
    m, r = c.run_history(prm, snap_times=[c.times[i] for i in range(11, nh, 12)], keep=["p", "sw", "so", "sg"], layers=True)
    return m, r


# ------------------------------------------------------------------ session
def key():
    S = st.session_state
    return "projects/" + S.ps if S.get("scope") == "project" else S.get("field", "anticline")


def econ() -> Econ:
    if "econ" not in st.session_state:
        st.session_state.econ = Econ()
    return st.session_state.econ


def runs(k=None):
    """All available forecasts of the field: shipped library plus the user's own runs."""
    k = k or key()
    out = {}
    for s, fn in store.list_runs(k).items():
        r = _load(fn, os.path.getmtime(fn))
        out[label(r)] = r
    ud = os.path.join(DATA, k, "user_runs")
    if os.path.isdir(ud):
        for f in sorted(os.listdir(ud)):
            if f.endswith(".npz"):
                fn = os.path.join(ud, f)
                r = _load(fn, os.path.getmtime(fn))
                out["★ " + label(r)] = r
    return out


def label(r):
    s = r.meta["strategy"]
    return s["name_en"]


def base_of(R):
    b = st.session_state.get("_base_case")
    if st.session_state.get("scope") == "project" and R:
        return R[b] if b in R else next((R[n] for w in ("Waterflood", "Depletion drive") for n in R if n.startswith(w)), next(iter(R.values())))
    for r in R.values():
        s = r.meta["strategy"]
        if s["name_en"] == "Base: current waterflood":
            return r
    return next(iter(R.values())) if R else None


def save_user(k, r):
    ud = os.path.join(DATA, k, "user_runs")
    os.makedirs(ud, exist_ok=True)
    fn = os.path.join(ud, store.slug(r.meta["strategy"]["name_en"]) + ".npz")
    store.save_result(fn, r)
    return fn


# ------------------------------------------------------------------ widgets
CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
       "toImageButtonOptions": {"format": "png", "scale": 4, "filename": "weor_figure"}}
_n = threading.local()


def new_page():
    _n.i = 0


def plot(fig, k=None):
    _n.i = getattr(_n, "i", 0) + 1
    f = dict(size=12.5, color=V.C("muted"))          # titles set after V.layout() would fall back to the template font
    fig.update_xaxes(title_font=f); fig.update_yaxes(title_font=f)
    for a in fig.select_xaxes(lambda a: a.type == "log"):
        a.update(dtick=1, exponentformat="power")
    for a in fig.select_yaxes(lambda a: a.type == "log"):
        a.update(dtick=1, exponentformat="power")
    units.figure(fig)
    if V.theme() == "print":
        fig.update_layout(paper_bgcolor="#ffffff")
    st.plotly_chart(fig, width="stretch", config=CFG, key=k or f"pl{_n.i}", theme=None)


def head(title, sub=""):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{units.text(sub)}</p></div>', unsafe_allow_html=True)


def kpis(items):
    """items: (label, value, unit, sub, colour); value and unit are metric and follow the unit system"""
    if units.is_field():
        z = []
        for a, v, u, sb, c in items:
            t = units.text(f"{v} {u}", a) if u in units.METRIC else None
            q = re.match(r"([+\-]?[\d., ]*\d) (.+)", t) if t else None
            z.append((a, *(q.groups() if q else (v, u)), units.text(sb, f"{a} {sb}"), c))
        items = z
    h = "".join(f'<div class="kpi" style="--accent:{c}"><div class="lab">{a}</div><div class="val">{v}<span class="unit">{u}</span></div><div class="sub">{s}</div></div>'
                for a, v, u, s, c in items)
    st.markdown(f'<div class="kpi-grid">{h}</div>', unsafe_allow_html=True)


def note(t):
    st.markdown(f'<div class="note">{units.text(t)}</div>', unsafe_allow_html=True)


def lk(key):
    """Key of a select box whose choices are translated: one widget per language, because the browser sends back the label."""
    return f"{key}_{i18n.lang()}"


def num(box, kind, label, lo, hi, value, step=None, key=None, **kw):
    """Slider or number input for a metric quantity, shown in the active units. Returns the metric value.
    The value entered by the user survives a change of the unit system."""
    S = st.session_state
    c = units.of_label(label) or units.Conv(None, 1, 0)
    fu = c.label is not None
    wk, m = key + ("_fu" if fu else ""), "_m_" + key
    stp = units.nice(step * c.a) if fu and step else step
    many = isinstance(value, (tuple, list))
    r = lambda x: units.snap(x * c.a + c.b, stp) if fu else x
    a, b = r(lo), r(hi)
    if wk not in S or m not in S:                                  # first time in this unit system
        cur = S[m][0] if m in S else value
        S[m] = [cur, tuple(min(max(r(q), a), b) for q in cur) if many else min(max(r(cur), a), b)]
        S[m].append(S[m][1])
    cur, seen, first = S[m]
    if "format" not in kw and stp:
        kw["format"] = f"%.{next((d for d in range(5) if abs(round(stp, d) - stp) < 1e-9), 5)}f"
    out = getattr(box, kind)(units.lab(label), a, b, first, stp, key=wk, **kw)
    if out != seen:
        lim = lambda q: min(max((q - c.b) / c.a, lo), hi) if fu else q
        S[m][:2] = [tuple(map(lim, out)) if many else lim(out), out]
    return S[m][0]


def table(df, **kw):
    st.dataframe(units.frame(df), width="stretch", hide_index=kw.pop("hide_index", True), **kw)


def nf(x, d=2):
    if x is None or not np.isfinite(x):
        return "–"
    return f"{x:,.{d}f}".replace(",", " ")


def dates(k, t):
    return case(k).date(t)


def well_list(r):
    return r.meta["wells"]

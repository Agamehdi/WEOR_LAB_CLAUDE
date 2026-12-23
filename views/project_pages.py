"""project_pages.py - the user's own study: geology, fluids, wells, history, ensemble, prediction, results."""
import copy
import datetime as dt
import io
import json
import os
import pickle
import threading
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from weor import fluids as FL, hm, project as J, store
from weor.case import MONTH, column_cells, oil_column
from weor.geology import SHAPES, GeologyError
from weor.model import I, P
from weor.strategies import LATTICES

from . import common as U
from .common import V, button, head, kpis, nf, note, num, plot, table

S = st.session_state
_LOCK = threading.Lock()


# ================================================================== current project
def activate():
    """Loads the project chosen in the sidebar; creates the default ones at the first start."""
    names = J.projects()
    if not names:
        with st.spinner("Preparing the default projects…"):
            with _LOCK:
                for k, (n, _) in J.TEMPLATES.items():
                    if n not in J.projects().values():
                        J.save(J.new_slug(n), J.template(k))
        names = J.projects()
    if S.get("ps") not in names:
        S.ps = "faulted_anticline" if "faulted_anticline" in names else next(iter(names))
    if S.get("_ps") != S.ps or "pj" not in S:
        open_project(S.ps)
    return names


def open_project(sl):
    S.ps = S._ps = sl
    S.pj = J.load(sl)
    S._saved = J.digest(S.pj)
    S.pv = S.get("pv", 0) + 1                   # new widget keys


def refresh():
    """Widgets take their values from the project again (after a change made by a button)."""
    S.pv += 1


def autosave():
    if "pj" in S and S.get("_ps") == S.get("ps"):
        h = J.digest(S.pj)
        if h != S.get("_saved"):
            J.save(S.ps, S.pj)
            S._saved = h


def pick():
    """Sidebar: project selector."""
    names = J.projects()
    o = list(names)
    sel = st.selectbox("Project", o, index=o.index(S.ps), format_func=names.get, key=f"side_p_{S.ps}_{len(o)}_{J.digest(names)}")
    if sel != S.ps:
        S.ps = sel
        st.rerun()


def k_(n):
    return f"p{S.pv}_{n}"


def field(box, kind, label, d, name, lo, hi, step=None, **kw):
    """Input bound to one entry of the project; metric inside, shown in the active units."""
    isint = isinstance(d[name], int) and not isinstance(d[name], bool) and kw.pop("whole", True)
    if isint and U.units.of_label(label) is None:
        d[name] = int(getattr(box, kind)(label, int(lo), int(hi), int(min(max(d[name], lo), hi)), int(step or 1), key=k_(name + label), **kw))
    else:
        d[name] = float(num(box, kind, label, float(lo), float(hi), float(min(max(d[name], lo), hi)), None if step is None else float(step), key=k_(name + label), **kw))
    return d[name]


def status():
    """(history state, stored inputs): none, stale or ok."""
    f = J.folder(S.ps)
    if not (os.path.exists(os.path.join(f, "history.npz")) and os.path.exists(os.path.join(f, "run.json"))):
        return "none"
    fn = os.path.join(f, "run.json")
    return "ok" if _stamp_of(fn, os.path.getmtime(fn)) == J.stamp(S.pj) else "stale"


@st.cache_data(show_spinner=False)
def _stamp_of(fn, _t):
    return J.stamp(J.upgrade(json.load(open(fn, encoding="utf8"))))


def title(t, sub):
    h = {"none": ("mute", "history not run"), "ok": ("ok", "history up to date"), "stale": ("warn", "inputs changed after the history run")}[status()]
    n = len(store.list_runs(J.key_of(S.ps)))
    head(t, f'{S.pj["name"]} &nbsp;<span class="pill {h[0]}">{h[1]}</span><span class="pill {"info" if n else "mute"}">{n} forecast{"" if n == 1 else "s"}</span><br>{sub}')


@st.cache_resource(show_spinner=False, max_entries=8)
def _static(_s, h):
    g = J.grid_of(_s["geology"])
    return g, J.base_model(_s, g, wells=J.wells_of(_s, g)[0])


def static(quiet=False):
    """(grid, initial model) of the edited project, or None with an explanation."""
    q = {k: S.pj[k] for k in ("geology", "channels", "seed", "fluid", "rock", "aquifer", "wells")}
    try:
        return _static(copy.deepcopy(S.pj), J.digest(q))
    except GeologyError as e:
        st.error(str(e), icon=":material/error:")
    except Exception as e:
        st.error(f"The model cannot be built with these inputs: {e}", icon=":material/error:")
    return None


def messages(grid=None, only=None):
    L = J.check(S.pj, grid)
    for lv, t in L[:8]:
        (st.error if lv == "error" else st.warning)(U.units.text(t), icon=":material/error:" if lv == "error" else ":material/warning:")
    return not any(lv == "error" for lv, _ in L)


# ------------------------------------------------------------------ editable table with units
def editor(rows, cols, name, default, height=None, fixed=False):
    """st.data_editor over a list of dictionaries kept in metric units. cols: key -> (label, kind, options)."""
    K = "_ed_" + name
    sig = (J.digest(rows), U.units.system(), S.pv)
    q = S.get(K)
    if q is None or q["out"] != sig[0] or q["ctx"] != sig[1:]:
        q = S[K] = dict(ver=S.get(K, {}).get("ver", 0) + 1, base=copy.deepcopy(rows), out=sig[0], ctx=sig[1:])
    base = q["base"]

    def show(k, v):
        lab, kind = cols[k][:2]
        if v is None or v == "":
            return None
        if kind == "num":
            x = float(U.units.val(lab, v)); d = cols[k][2].get("dec", 1)
            return round(x, d)
        return J.date(v) if kind == "date" else v
    df = pd.DataFrame([{k: show(k, r.get(k)) for k in cols} for r in base], columns=list(cols))
    cc = {}
    for k, (lab, kind, o) in cols.items():
        L, w, hp = U.units.lab(lab), o.get("width"), o.get("help")
        if kind == "num":
            lim = lambda x: None if x is None else float(U.units.val(lab, x))
            cc[k] = st.column_config.NumberColumn(L, min_value=lim(o.get("lo")), max_value=lim(o.get("hi")), format=f"%.{o.get('dec', 1)}f", width=w, help=hp)
        elif kind == "int":
            cc[k] = st.column_config.NumberColumn(L, min_value=o.get("lo"), max_value=o.get("hi"), step=1, format="%d", width=w, help=hp)
        elif kind == "sel":
            cc[k] = st.column_config.SelectboxColumn(L, options=o["options"], width=w, help=hp, required=True)
        elif kind == "date":
            cc[k] = st.column_config.DateColumn(L, format="YYYY-MM-DD", width=w, help=hp)
        else:
            cc[k] = st.column_config.TextColumn(L, width=w, help=hp)
    out = st.data_editor(df, column_config=cc, num_rows="fixed" if fixed else "dynamic", hide_index=True, width="stretch", key=f"{K}_{q['ver']}", **(dict(height=height) if height else {}))
    res = []
    for n, (ix, r) in enumerate(out.iterrows()):
        old = base[ix] if isinstance(ix, (int, np.integer)) and ix < len(base) else None
        d = dict(old) if old else default(len(res), res)
        for k, (lab, kind, o) in cols.items():
            v = r[k]
            if v is None or (not isinstance(v, str) and pd.isna(v)):
                if kind == "date" or (kind == "str" and old):
                    d[k] = None if kind == "date" else d.get(k)
                continue
            if kind == "num":
                if old is not None and old.get(k) is not None and show(k, old[k]) == v:
                    continue
                d[k] = float(U.units.back(lab, float(v)))
            elif kind == "int":
                d[k] = int(v)
            elif kind == "date":
                d[k] = str(J.date(v))
            else:
                d[k] = str(v)
        res.append(d)
    q["out"] = J.digest(res)
    return res


# ================================================================== project page
def home():
    s = S.pj
    title("WEOR Lab", "Build a reservoir, drill it, run its history, overlay observation data and test recovery methods")
    st_ = status()
    f = J.folder(S.ps)
    q = static()
    a, b = st.columns([1.75, 1], gap="large")
    with a:
        if q:
            g, m = q
            W = J.wells_of(s, g)[0]
            c = V.ternary(m.so0, m.sw0, m.sg0)
            fig = V.reservoir3d(g, c, "tern", W, height=540, title="Initial fluids: ternary saturation", edges=False)
            fig.update_layout(scene_camera=dict(eye=dict(x=-1.12, y=-2.05, z=1.2), center=dict(x=-0.05, y=0.0, z=-0.2)))
            plot(fig, "ph3d")
    with b:
        done = lambda x: ("✓", V.C("good")) if x else ("○", V.C("muted"))
        n = len(store.list_runs(J.key_of(S.ps)))
        T_ = s["time"]
        rows = [("Geological model", True, f"{SHAPES[s['geology']['shape']][0]}, {len(s['geology']['faults'])} faults, {len(s['geology']['layers'])} layers"),
                ("PVT and rel perm", True, f"{s['fluid']['api']:.0f} °API, Pi {s['geology']['pi']:.0f} bar"),
                ("Wells", bool(s["wells"]), f"{sum(w['type'][0] == 'P' for w in s['wells'])} producers, {sum(w['type'][0] == 'I' for w in s['wells'])} injectors"),
                ("History run", st_ == "ok", f"{T_['start'][:7]} to {T_['hist_end'][:7]}"),
                ("Ensemble and history match (optional)", os.path.exists(os.path.join(f, "hm.npz")) or os.path.exists(os.path.join(f, "ensemble.pkl")), "an ensemble is ready" if os.path.exists(os.path.join(f, "ensemble.pkl")) else "run only if you need uncertainty"),
                ("Prediction", n > 0, f"{n} scenarios to {T_['pred_end'][:7]}")]
        st.markdown('<div class="section-title">Workflow</div>' + "".join(
            f'<div class="card" style="padding:9px 14px;margin-bottom:7px"><b style="color:{done(ok)[1]}">{done(ok)[0]}</b>&nbsp; <b>{i}. {t}</b><div class="caption">{U.units.text(d)}</div></div>'
            for i, (t, ok, d) in enumerate(rows, 1)), unsafe_allow_html=True)
    if q:
        volumes(g, m)
    st.markdown("#### Manage projects")
    t = st.tabs(["New from a template", "Copy or rename", "Save and open files", "Delete"])
    with t[0]:
        x = st.columns([1.2, 1.4, .8], vertical_alignment="bottom")
        tk = x[0].selectbox("Template", list(J.TEMPLATES), format_func=lambda k: J.TEMPLATES[k][0], key="new_t")
        nm = x[1].text_input("Project name", f"My {J.TEMPLATES[tk][0].lower()}", key="new_n_" + tk)
        if button("Create", "new_b", x[2], type="primary", width="stretch") and nm.strip():
            nm = J.new_name(nm.strip()); sl = J.new_slug(nm); J.save(sl, J.template(tk, nm)); open_project(sl); st.rerun()
        note(J.TEMPLATES[tk][1] + ". Every value can be changed afterwards.")
    with t[1]:
        x = st.columns([1.4, .8, .8], vertical_alignment="bottom")
        nm = x[0].text_input("Name", s["name"], key=k_("rn"))
        if button("Rename", "ren_b", x[1], width="stretch") and nm.strip():
            s["name"] = nm.strip(); s["geology"]["name"] = nm.strip(); autosave(); st.rerun()
        if button("Save as a copy", "cp_b", x[2], width="stretch") and nm.strip():
            n2 = nm.strip() if nm.strip() != s["name"] else s["name"] + " (copy)"; n2 = J.new_name(n2)
            q2 = copy.deepcopy(s); q2["name"] = q2["geology"]["name"] = n2
            sl = J.new_slug(n2); J.save(sl, q2); open_project(sl); st.rerun()
        note("A copy keeps all inputs. Runs are not copied.")
        x = st.columns([1.4, .8, .8], vertical_alignment="bottom")
        tk = x[0].selectbox("Return every input to the template", list(J.TEMPLATES), list(J.TEMPLATES).index(s.get("template", "anticline")), format_func=lambda k: J.TEMPLATES[k][0], key=k_("rst"))
        if button("Reset inputs", "rst_b", x[1], width="stretch"):
            n = s["name"]; S.pj = J.template(tk, n); refresh(); autosave(); st.rerun()
    with t[2]:
        x = st.columns(2)
        with x[0]:
            st.download_button("Download the project (JSON)", json.dumps(s, ensure_ascii=False, indent=1, default=str), f"{S.ps}.json", key="dl_pj", width="stretch")
            note("One file with every input. It can be opened on another computer.")
        with x[1]:
            up = st.file_uploader("Open a project file", ["json"], key=f"up_pj_{S.pv}")
            if up is not None:
                try:
                    q2 = J.upgrade(json.loads(up.getvalue().decode("utf8")))
                    q2["name"] = J.new_name(q2["name"]); sl = J.new_slug(q2["name"]); J.save(sl, q2); open_project(sl); st.rerun()
                except (ValueError, KeyError, TypeError) as e:
                    st.error(f"The file could not be opened: {e}")
    with t[3]:
        x = st.columns([1.6, .8], vertical_alignment="bottom")
        ok = x[0].checkbox(f"Yes, delete “{s['name']}” with its runs. This cannot be undone.", key=k_("del_ok"))
        if button("Delete project", "del_b", x[1], disabled=not ok or len(J.projects()) < 2, width="stretch"):
            J.delete(S.ps); S.pop("pj", None); S.pop("ps", None); st.rerun()
    note("Every reservoir here is a simulation model, not a measured field. Observation points are generated from the model or imported by you.")


def volumes(g, m):
    s = S.pj["geology"]
    hc = m.so0 + m.sg0 > 0.05
    area = g.area[(g.full(hc.astype(float), 0) > 0).any(2)].sum() / 1e6
    top = g.zc[g.active.any(2)][:, 0].min()
    w = m.pvref * m.so0
    items = [("Oil in place (STOIIP)", nf(m.stoiip / 1e6, 2), "10⁶ m³", f"pore volume {m.pvref[hc].sum() / 1e6:.0f} 10⁶ m³", V.C("oil")),
             ("Gas in place", nf(m.giip / 1e6, 0), "10⁶ m³", "dissolved and free gas", V.C("gas")),
             ("Oil-zone area", nf(area, 1), "km²", f"crest {top:.0f} m", V.C("accent")),
             ("Oil column", nf(s["owc"] - max(top, s["goc"]), 0), "m", f"OWC {s['owc']:.0f} m", V.C("water")),
             ("Mean porosity", nf(100 * np.average(m.rock.poro, weights=w), 1), "%", "in the oil zone", V.C("cat")[2]),
             ("Mean permeability", nf(np.exp(np.average(np.log(m.rock.kx), weights=w)), 0), "mD", f"grid {g.nx} × {g.ny} × {g.nz}, {g.n:,} active", V.C("cat")[3])]
    kpis(items)


# ================================================================== 1 geology
FC = {"name": ("Name", "str", dict(width="small")), "axis": ("Direction", "sel", dict(options=["Across", "Along"], help="Across: cuts the long axis of the model. Along: parallel to it.")),
      "pos": ("Position, %", "num", dict(lo=4, hi=96, dec=0, help="Distance of the trace from the left (Across) or lower (Along) edge")),
      "angle": ("Angle, °", "num", dict(lo=-40, hi=40, dec=0)), "throw": ("Throw, m", "num", dict(lo=0, hi=300, dec=0)),
      "side": ("Downthrown side", "sel", dict(options=["Right / upper", "Left / lower"])), "mult": ("Transmissibility 0–1", "num", dict(lo=0, hi=1, dec=3, help="0 = sealing, 1 = open")),
      "start": ("Trace from, %", "num", dict(lo=0, hi=95, dec=0)), "end": ("Trace to, %", "num", dict(lo=5, hi=100, dec=0)), "decay": ("Throw dies out over, m", "num", dict(lo=100, hi=20000, dec=0))}
LC = {"name": ("Layer", "str", dict(width="small")), "unit": ("Unit", "str", dict(width="small")), "h": ("Thickness, m", "num", dict(lo=.3, hi=100, dec=1)),
      "poro": ("Porosity, fraction", "num", dict(lo=.03, hi=.36, dec=3)), "perm": ("Permeability, mD", "num", dict(lo=.01, hi=6000, dec=1)),
      "ntg": ("Net-to-gross, fraction", "num", dict(lo=0, hi=1, dec=2)), "channel": ("Channel sand, 0–1", "num", dict(lo=0, hi=1, dec=2, help="Share of sinuous high-permeability channels"))}


def _fault_rows(g):
    out = []
    for f in g["faults"]:
        n, da, db = (g["ny"], g["dx"], g["dy"]) if f["axis"] == "x" else (g["nx"], g["dy"], g["dx"])
        out.append(dict(name=f["name"], axis="Across" if f["axis"] == "x" else "Along", pos=100 * f["pos"], angle=float(np.degrees(np.arctan(f["slant"] * da / (n * db)))), throw=f["throw"],
                        side="Right / upper" if f["down"] > 0 else "Left / lower", mult=f["mult"], start=100 * f["start"], end=100 * f["end"], decay=f["decay"]))
    return out


def _faults_back(rows, g):
    out = []
    for r in rows:
        ax = "x" if r["axis"] == "Across" else "y"
        n, da, db = (g["ny"], g["dx"], g["dy"]) if ax == "x" else (g["nx"], g["dy"], g["dx"])
        out.append(dict(name=r["name"], axis=ax, pos=r["pos"] / 100, slant=float(np.tan(np.radians(r["angle"])) * n * db / da), throw=r["throw"], start=min(r["start"], r["end"] - 5) / 100,
                        end=r["end"] / 100, down=1 if r["side"].startswith("Right") else -1, decay=r["decay"], mult=r["mult"]))
    return out


def geology():
    s, g = S.pj, S.pj["geology"]
    title("Geological model", "Shape, faults, layers, contacts and pressure. Every change is shown at once")
    t = st.tabs(["Shape and size", "Faults", "Layers and petrophysics", "Contacts, pressure, aquifer", "Heterogeneity", "Local corrections"])
    with t[0]:
        x = st.columns([1.35, 1, 1, 1])
        with x[0]:
            sh = st.selectbox("Trap type", [k for k in SHAPES], list(SHAPES).index(g["shape"]), format_func=lambda k: SHAPES[k][0], key=k_("shape"))
            if sh != g["shape"]:
                g["shape"] = sh; g.update(SHAPES[sh][2])
                if sh == "dome":
                    g["half_width"] = g["half_length"] = float(round(min(g["nx"] * g["dx"], g["ny"] * g["dy"]) * .43, -1))
                refresh(); st.rerun()
            note(SHAPES[sh][1] + ".")
            if sh == "surface":
                up = st.file_uploader("Top surface, CSV with X, Y, depth in m", ["csv", "txt"], key=k_("surf"))
                if up is not None:
                    _surface(up, g)
                if not g["surface"]:
                    st.info("Import at least 4 points. Until then the anticline is shown.")
        with x[1]:
            field(st, "slider", "Crest depth, m", g, "crest", 200, 5500, 5)
            field(st, "slider", "Relief (height of the structure), m", g, "relief", 20, 600, 5)
            field(st, "slider", "Azimuth, °", g, "azimuth", -90, 90, 5)
        with x[2]:
            field(st, "slider", "Half-length, m", g, "half_length", 300, 12000, 50)
            field(st, "slider", "Half-width, m", g, "half_width", 200, 8000, 50)
            field(st, "slider", "Asymmetry of the flanks", g, "asym", -.6, .6, .05)
        with x[3]:
            field(st, "slider", "Axis curvature, m", g, "bend", 0, 800, 10)
            field(st, "slider", "Second culmination, share of relief", g, "second", 0, .6, .01)
            field(st, "slider", "Undulation, share of relief", g, "rough", 0, .15, .005)
        with st.expander("Grid size and position of the structure"):
            x = st.columns(6)
            f = {}
            with st.form(k_("gridf"), border=False):
                x = st.columns(6)
                f["nx"] = x[0].number_input("Cells along X", 16, 100, g["nx"]); f["ny"] = x[1].number_input("Cells along Y", 12, 80, g["ny"])
                f["dx"] = num(x[2], "number_input", "Cell size X, m", 20., 300., float(g["dx"]), 5., key=k_("dx")); f["dy"] = num(x[3], "number_input", "Cell size Y, m", 20., 300., float(g["dy"]), 5., key=k_("dy"))
                f["xc"] = x[4].number_input("Centre X, % of length", 10, 90, int(round(100 * g["xc"]))) / 100; f["yc"] = x[5].number_input("Centre Y, % of width", 10, 90, int(round(100 * g["yc"]))) / 100
                if st.form_submit_button("Apply grid") and any(g[a] != b for a, b in f.items()):
                    _move_wells(g, f); g.update(f); refresh(); st.rerun()
            note(f"Model size {g['nx'] * g['dx'] / 1000:.1f} × {g['ny'] * g['dy'] / 1000:.1f} km. More cells make every run slower. Wells keep their place on the map.")
    with t[1]:
        rows = editor(_fault_rows(g), FC, "faults", lambda n, r: dict(name=f"F{n + 1}", axis="Across", pos=50., angle=8., throw=20., side="Right / upper", mult=.1, start=0., end=100., decay=1200.))
        g["faults"] = _faults_back(rows, g)
        x = st.columns([1, 1, 1, 3])
        if button("Add a fault", "flt_add", x[0], icon=":material/add:", width="stretch"):
            used = [f["pos"] for f in g["faults"] if f["axis"] == "x"]
            c = max(np.linspace(.1, .9, 33), key=lambda q: min([abs(q - u) for u in used] or [1 - abs(q - .5)]))
            g["faults"].append(dict(name=_free("F", [f["name"] for f in g["faults"]]), axis="x", pos=float(c), slant=2.0, throw=20.0, start=0.0, end=1.0, down=1, decay=1200.0, mult=.1)); refresh(); st.rerun()
        if button("Remove the last", "flt_del", x[1], icon=":material/remove:", disabled=not g["faults"], width="stretch"):
            g["faults"].pop(); refresh(); st.rerun()
        if button("No faults", "flt_no", x[2], disabled=not g["faults"], width="stretch"):
            g["faults"] = []; refresh(); st.rerun()
        note("Edit any cell. Tick a row and press the bin icon to remove it, or type into the empty row to add one. Layers are displaced by the throw, so sand can face shale or another sand across the fault.")
    with t[2]:
        x = st.columns([1, 1, 1, 3], vertical_alignment="bottom")
        nl = x[0].number_input("Number of layers", 1, 25, len(g["layers"]), key=k_("nl"))
        if button("Apply number", "lay_n", x[1], width="stretch") and nl != len(g["layers"]):
            _resize_layers(g, int(nl)); _fix_perf(); refresh(); st.rerun()
        if button("Add a shale", "lay_s", x[2], width="stretch"):
            g["layers"].append(dict(name=_free("S", [l["name"] for l in g["layers"]]), unit="Shale", h=4.0, poro=.11, perm=1.5, ntg=.2, channel=0.0)); _fix_perf(); refresh(); st.rerun()
        g["layers"] = editor(g["layers"], LC, "layers", lambda n, r: dict(r[-1] if r else dict(unit="A", h=8., poro=.2, perm=150., ntg=.8, channel=.3), name=f"L{n + 1}"), height=min(38 * len(g["layers"]) + 78, 420))
        x = st.columns(4)
        mul = lambda b, lab, k, f: (button(lab, k, b, width="stretch") and ([l.update({f[0]: float(np.clip(l[f[0]] * f[1], f[2], f[3]))}) for l in g["layers"]], refresh(), st.rerun()))
        mul(x[0], "Permeability × 1.5", "m1", ("perm", 1.5, .01, 6000)); mul(x[1], "Permeability ÷ 1.5", "m2", ("perm", 1 / 1.5, .01, 6000))
        mul(x[2], "Porosity + 5 %", "m3", ("poro", 1.05, .03, .36)); mul(x[3], "Thickness + 10 %", "m4", ("h", 1.1, .3, 100))
        note("Layers are listed from top to bottom. Connate water, residual oil and other saturations are on the page “PVT and rel perm”.")
    with t[3]:
        x = st.columns(4)
        with x[0]:
            field(st, "number_input", "Oil–water contact (OWC), m", g, "owc", 210, 6500, 1)
            cap = st.checkbox("Initial gas cap", g["goc"] > 0, key=k_("cap"))
            if cap:
                if g["goc"] <= 0:
                    g["goc"] = round(g["crest"] + .25 * (g["owc"] - g["crest"]))
                field(st, "number_input", "Gas–oil contact (GOC), m", g, "goc", 205, 6500, 1)
            else:
                g["goc"] = 0.0
        with x[1]:
            field(st, "number_input", "Initial reservoir pressure at OWC, bar", g, "pi", 20, 640, 1)
            field(st, "number_input", "Reservoir temperature, °C", g, "temp", 20, 160, 1)
            note(f"Pressure gradient {g['pi'] / g['owc'] * 10:.2f} bar per 10 m ({'normal' if .95 < g['pi'] / g['owc'] * 10 < 1.15 else 'overpressured' if g['pi'] / g['owc'] * 10 >= 1.15 else 'underpressured'}).")
        with x[2]:
            field(st, "number_input", "Aquifer size, × hydrocarbon volume", s["aquifer"], "size", 0, 300, 1)
            field(st, "number_input", "Aquifer strength, m³/d/bar", s["aquifer"], "pi", 0, 1000, 1)
            note("Zero = no aquifer, closed reservoir.")
        with x[3]:
            field(st, "number_input", "Water leg kept in the model, m", g, "margin", 5, 200, 1)
            note("Cells deeper than the OWC by more than this are left out. The aquifer replaces them.")
    with t[4]:
        x = st.columns(4)
        with x[0]:
            field(st, "slider", "Permeability variation, std of ln k", g, "perm_std", 0, 1.5, .05); field(st, "slider", "Porosity variation, std", g, "phi_std", 0, .06, .002)
        with x[1]:
            field(st, "slider", "Correlation length, m", g, "corr_len", 100, 3000, 50); field(st, "slider", "Correlation ratio across / along", g, "corr_ratio", .1, 1, .05)
        with x[2]:
            field(st, "slider", "Vertical / horizontal permeability", g, "kvkh", .005, .5, .005); field(st, "slider", "Areal anisotropy ky / kx", g, "kykx", .1, 1, .05)
        with x[3]:
            field(st, "slider", "Wedge: thickness lost towards +Y", g, "thinning", 0, .95, .05)
            s["channels"] = st.checkbox("Sinuous channels", s["channels"], key=k_("chn"))
            if button("New random realisation", "geo_seed", icon=":material/casino:", width="stretch"):
                s["seed"] = int(np.random.default_rng().integers(1, 99999)); st.rerun()
    with t[5]:
        g["bumps"] = editor(g["bumps"], {"x": ("X, m", "num", dict(lo=0, hi=30000, dec=0)), "y": ("Y, m", "num", dict(lo=0, hi=30000, dec=0)),
                                         "dz": ("Shift down (+) or up (−), m", "num", dict(lo=-400, hi=400, dec=0)), "r": ("Radius, m", "num", dict(lo=50, hi=8000, dec=0))}, "bumps",
                            lambda n, r: dict(x=g["nx"] * g["dx"] / 2, y=g["ny"] * g["dy"] / 2, dz=-20.0, r=500.0))
        note("Raises or lowers the top around a point, for example to add a small dome or a saddle. X and Y are read from the map below.")
    q = static()
    if q is None:
        return
    gr, m = q
    messages(gr)
    if any("skipped" in t for _, t in J.check(s, gr)) and button("Place the wells again on this structure", "geo_place", icon=":material/grid_on:"):
        s["wells"], S["_wmsg"] = J.place(s, gr); refresh(); st.rerun()
    volumes(gr, m)
    _model_view(gr, m)


def _model_view(gr, m):
    s = S.pj
    prop = {"tern": lambda: V.ternary(m.so0, m.sw0, m.sg0), "so": lambda: m.so0, "sw": lambda: m.sw0, "sg": lambda: m.sg0, "p": lambda: m.p0, "k": lambda: m.rock.kx, "poro": lambda: m.rock.poro,
            "ntg": lambda: m.rock.ntg, "depth": lambda: m.depth, "layer": lambda: gr.ijk[:, 2] + 1.0}
    x = st.columns([1.3, 1.2, 1.1, .9, .9], vertical_alignment="bottom")
    pr = x[0].selectbox("Show", list(prop), format_func=V.pname, key="gv_p")
    ly = x[1].slider("Layers", 1, gr.nz, (1, gr.nz), key=f"gv_l{gr.nz}") if gr.nz > 1 else (1, 1)
    cut = x[2].slider("Cut-away (Y row)", 0, gr.ny - 2, 0, key=f"gv_c{gr.ny}")
    zx = x[3].slider("Vertical scale", 2, 14, 7, key="gv_z")
    con = x[4].checkbox("Contacts", False, key="gv_o"); wl = x[4].checkbox("Wells", True, key="gv_w")
    v = prop[pr](); W = J.wells_of(s, gr)[0] if wl else []
    vis = gr.active.copy(); vis[:, :, :ly[0] - 1] = False; vis[:, :, ly[1]:] = False; vis[:, :cut] = False
    lim = {"so": (0, .85), "sw": (0, 1), "sg": (0, .85)}.get(pr, (None, None))
    plot(V.reservoir3d(gr, v, pr, W, vis, pr == "k", *lim, zx=zx, height=640, title=V.pname(pr), owc=con), "gv3d")
    x1, x2 = st.columns(2)
    names = [l["name"] for l in s["geology"]["layers"]]
    lg = pr == "k"
    if pr != "tern" and lim[0] is None:
        q = np.log10(np.maximum(v, 1e-3)) if lg else v
        lim = float(np.percentile(q, 1)), float(np.percentile(q, 99))
        lim = lim if lim[1] - lim[0] > 1e-9 else (lim[0], lim[0] + 1e-3)
    with x1:
        kk = st.selectbox("Layer on the map", range(gr.nz), format_func=lambda i: f"{i + 1} · {names[i]}", key=f"gv_k{gr.nz}")
        F = full3(gr, v)[:, :, kk]
        plot(V.map2d(gr, F, pr, W, lg, *lim, height=430, title=f"{V.pname(pr)} · {names[kk]}"), "gvmap")
    with x2:
        a, b = st.columns([1, 1.5])
        ax = a.segmented_control("Section", ["x", "y"], default="x", format_func=lambda q: "Along X" if q == "x" else "Along Y", key="gv_ax", required=True)
        n = gr.ny if ax == "x" else gr.nx
        ix = b.slider("Position", 1, n, n // 2, key=f"gv_ix{ax}{n}") - 1
        plot(V.section(gr, v, pr, ax, ix, lg, *lim, wells=W, height=430, title=f"Section · {V.pname(pr)}"), "gvsec")


def full3(g, v):
    """Cell values, or ternary colours, on the full grid."""
    if np.ndim(v) == 1:
        return g.full(v)
    F = np.full((*g.active.shape, 3), np.nan); F[g.active] = v
    return F


def _free(pre, used):
    n = 1
    while f"{pre}{n}" in used:
        n += 1
    return f"{pre}{n}"


def _surface(up, g):
    try:
        t = up.getvalue().decode("utf8", "ignore")
        d = pd.read_csv(io.StringIO(t), sep=None, engine="python", comment="#", header=None if t.lstrip()[:1] in "0123456789-." else 0).iloc[:, :3].astype(float).dropna().to_numpy()
        if len(d) < 4:
            raise ValueError("at least 4 points are needed")
        d[:, 2] = np.abs(d[:, 2])
        if len(d) > 4000:
            d = d[np.random.default_rng(0).choice(len(d), 4000, replace=False)]
        d[:, 0] -= d[:, 0].min(); d[:, 1] -= d[:, 1].min()
        h = J.digest(d.tolist())
        if S.get("_surf") != h:
            S["_surf"] = h
            f = dict(dx=float(np.clip(d[:, 0].max() / g["nx"], 20, 300)), dy=float(np.clip(d[:, 1].max() / g["ny"], 20, 300)))
            _move_wells(g, f); g.update(f)
            g["surface"] = d.round(2).tolist(); g["crest"] = float(d[:, 2].min()); g["relief"] = float(np.ptp(d[:, 2]))
            if not d[:, 2].min() + 5 < g["owc"] < d[:, 2].max():
                g["owc"] = float(round(d[:, 2].min() + .55 * np.ptp(d[:, 2])))
            refresh(); st.rerun()
    except (ValueError, IndexError) as e:
        st.error(f"The surface could not be read: {e}")


def _move_wells(g, f):
    """Keeps the map position of the wells when the grid changes."""
    n = {**g, **f}
    for w in S.pj["wells"]:
        w["i"] = int(np.clip(round((w["i"] - .5) * g["dx"] / n["dx"] + .5), 1, n["nx"])); w["j"] = int(np.clip(round((w["j"] - .5) * g["dy"] / n["dy"] + .5), 1, n["ny"]))


def _resize_layers(g, n):
    L = g["layers"]
    while len(L) > n:
        L.pop()
    base = len(L)
    for q in range(base, n):
        d = dict(L[(q - base) % max(base, 1)]); d["name"] = _free("L", [l["name"] for l in L]); L.append(d)


def _fix_perf():
    """Perforations that reached the old last layer follow the new number of layers."""
    for w in S.pj["wells"]:
        w["bottom"] = len(S.pj["geology"]["layers"]) if w["top"] == 1 else min(w["bottom"], len(S.pj["geology"]["layers"]))


# ================================================================== 2 fluids
def fluids():
    s, f, r, g = S.pj, S.pj["fluid"], S.pj["rock"], S.pj["geology"]
    title("PVT and relative permeability", "Black-oil properties, relative permeability, capillary pressure and EOR parameters")
    t = st.tabs(["PVT", "Water–oil relative permeability", "Gas–oil relative permeability", "EOR parameters"])
    with t[0]:
        x = st.columns(4)
        with x[0]:
            field(st, "number_input", "Oil gravity, °API", f, "api", 8, 50, 1)
            field(st, "number_input", "Solution GOR, m³/m³", f, "rsi", 2, 350, 1)
            field(st, "number_input", "Gas gravity (air = 1)", f, "gas_sg", .56, 1.3, .01)
        with x[1]:
            field(st, "number_input", "Initial reservoir pressure at OWC, bar", g, "pi", 20, 640, 1)
            field(st, "number_input", "Reservoir temperature, °C", g, "temp", 20, 160, 1)
            fl = J.fluid_of(s); tab, fp, info = FL.build_pvt(fl)
            mu = lambda F: float(FL.oil_props(*FL.build_pvt(F)[:2], min(fl.rsi, np.interp(g["pi"], info["p"], tab[:, 0])), g["pi"])[1])
            m0 = mu(fl); vis = {"v": m0}
            new = field(st, "number_input", "Oil viscosity at initial conditions, cP", vis, "v", .05, 5000, .1, format="%.2f")
            if abs(new / m0 - 1) > .004:
                f["visc_mult"] = float(np.clip(f["visc_mult"] * new / m0, .02, 100))
        with x[2]:
            field(st, "number_input", "Formation water salinity, g/l", f, "salinity", 1, 300, 1)
            field(st, "number_input", "Water volume factor Bw", f, "bw", .98, 1.12, .001, format="%.3f")
            c = {"co": f["co"] * 1e5, "cw": f["cw"] * 1e5, "cr": f["cr"] * 1e5}
            field(st, "number_input", "Rock compressibility, 10⁻⁵ 1/bar", c, "cr", .5, 60, .5)
        with x[3]:
            field(st, "number_input", "Oil compressibility, 10⁻⁵ 1/bar", c, "co", 2, 60, .5); field(st, "number_input", "Water compressibility, 10⁻⁵ 1/bar", c, "cw", 1, 10, .1)
            field(st, "number_input", "CO₂ minimum miscibility pressure, bar", f, "mmp", 60, 600, 5)
            for k in c:
                if abs(c[k] * 1e-5 / f[k] - 1) > 1e-6:
                    f[k] = c[k] * 1e-5
        fl = J.fluid_of(s); tab, fp, info = FL.build_pvt(fl)
        pb, pi = info["pb"], g["pi"]
        rs = min(fl.rsi, float(np.interp(pi, info["p"], tab[:, 0]))); bo, mo = FL.oil_props(tab, fp, rs, pi)
        kpis([("Bubble point", nf(pb, 0), "bar", "gas cap: equals the pressure at the GOC" if g["goc"] else f"{pi - pb:.0f} bar below initial" if pb < pi else "above initial pressure", V.C("pres")),
              ("Oil viscosity", nf(float(mo), 2), "cP", "at initial pressure", V.C("oil")), ("Oil volume factor", nf(float(bo), 3), "m³/m³", "Bo at initial pressure", V.C("oil")),
              ("Water viscosity", nf(info["muw"], 2), "cP", "at reservoir temperature", V.C("water")), ("End-point mobility ratio", nf(r["krwe"] / info["muw"] / (r["kroe"] / float(mo)), 1), "", "water displacing oil", V.C("accent"))])
        messages()
        p = np.linspace(5, max(1.25 * pi, pb * 1.2), 140); R_ = np.minimum(np.interp(p, info["p"], tab[:, 0]), fl.rsi); B, M = FL.oil_props(tab, fp, R_, p); q = lambda c: np.interp(p, info["p"], tab[:, c])
        x = st.columns(3)
        for n, (y, yl, tt, col, lg) in enumerate(((R_, "Rs, m³/m³", "Solution GOR", "gas", 0), (B, "Bo, m³/m³", "Oil volume factor", "oil", 0), (M, "Oil viscosity, cP", "Oil viscosity", "oil", 0),
                                                  (q(3), "Bg, m³/m³", "Gas volume factor", "gas", 1), (q(4), "Gas viscosity, cP", "Gas viscosity", "gas", 0), (1 / q(5) * float(FL.solvent_table(fl.solvent, fl.temp, 1.0)[2]), "CO₂ density, kg/m³", "CO₂ density", "solv", 0))):
            with x[n % 3]:
                h = V.lines([(tt, p, y, V.C(col), None)], "Pressure, bar", yl, tt, 290, logy=bool(lg), legend=False)
                V.vline(h, pi, "Pi"); V.vline(h, pb, "Pb") if n < 3 and pb < p[-1] else None
                plot(h, f"pvt{n}")
        note("Correlations: Standing (Rs, Bo), Beggs–Robinson (viscosity, scaled to your value), Dranchuk–Abou-Kassem (gas Z), Lee–Gonzalez–Eakin (gas viscosity). CO₂, N₂ and CH₄ use tabulated equations of state.")
    with t[1]:
        x1, x2 = st.columns([1, 1.9], gap="large")
        with x1:
            a, b = st.columns(2)
            for q, (n, l, lo, hi, sp) in enumerate((("swc", "Connate water Swc", .05, .45, .01), ("sorw", "Residual oil Sorw", .05, .45, .01), ("krwe", "krw at Sorw", .02, 1, .01), ("kroe", "kro at Swc", .2, 1, .01),
                                                    ("nw", "Corey exponent, water", 1, 6, .1), ("now", "Corey exponent, oil", 1, 6, .1), ("pc_entry", "Capillary pressure scale, bar", 0, 2, .01), ("swc_slope", "Swc change per ln k", 0, .1, .005))):
                field((a, b)[q % 2], "number_input", l, r, n, lo, hi, sp)
            x = st.columns(3)
            for q, (n, d) in enumerate({"Water-wet": dict(krwe=.22, nw=3.2, now=1.9, sorw=.30), "Mixed-wet": dict(krwe=.40, nw=2.5, now=2.6, sorw=.24), "Oil-wet": dict(krwe=.65, nw=1.9, now=3.4, sorw=.20)}.items()):
                if button(n, "wet" + n, x[q], width="stretch"):
                    r.update(d); refresh(); st.rerun()
        with x2:
            sw = np.linspace(r["swc"], 1 - r["sorw"], 90); u = (sw - r["swc"]) / max(1 - r["swc"] - r["sorw"], 1e-6)
            kw, ko = r["krwe"] * u ** r["nw"], r["kroe"] * (1 - u) ** r["now"]
            fig = V.lines([("krw", sw, kw, V.C("water"), None), ("kro", sw, ko, V.C("oil"), None)], "Water saturation Sw", "Relative permeability", "Water–oil relative permeability", 370)
            fig.update_xaxes(range=[0, 1]); fig.update_yaxes(range=[0, 1.02]); plot(fig, "krwo")
            y1, y2 = st.columns(2)
            muw = info["muw"]; fw = (kw / muw) / np.maximum(kw / muw + ko / float(mo), 1e-12)
            with y1:
                fig = V.lines([("fw", sw, fw, V.C("water"), None)], "Water saturation Sw", "Fractional flow of water", "Fractional flow", 280, legend=False); fig.update_xaxes(range=[0, 1]); plot(fig, "frf")
            with y2:
                h = np.linspace(0, max(g["owc"] - g["crest"], 10), 90); pc = h * 9.81e-5 * 280
                sat = r["swc"] + (1 - r["swc"]) * np.maximum((1 + pc / r["pc_entry"]) ** -2.0, .02) if r["pc_entry"] > 0 else np.full(90, r["swc"])
                fig = V.lines([("Sw", sat, h, V.C("water"), None)], "Initial water saturation", "Height above OWC, m", "Transition zone", 280, legend=False, hover="closest"); fig.update_xaxes(range=[0, 1]); plot(fig, "trz")
        if r["swc"] + r["sorw"] > .85:
            st.warning("Connate water and residual oil leave almost no mobile oil.")
    with t[2]:
        x1, x2 = st.columns([1, 1.9], gap="large")
        with x1:
            a, b = st.columns(2)
            for q, (n, l, lo, hi, sp) in enumerate((("sgc", "Critical gas Sgc", 0, .2, .01), ("sorg", "Residual oil to gas Sorg", .02, .4, .01), ("krge", "krg end point", .1, 1, .01), ("land", "Land trapping constant", 0, 8, .1), ("ng", "Corey exponent, gas", 1, 6, .1), ("nog", "Corey exponent, oil", 1, 6, .1))):
                field((a, b)[q % 2], "number_input", l, r, n, lo, hi, sp)
            note("The Land constant sets how much gas is trapped when water follows gas (WAG hysteresis). 0 switches it off.")
        with x2:
            sg = np.linspace(0, 1 - r["swc"] - r["sorg"], 90); ug = np.clip((sg - r["sgc"]) / max(1 - r["swc"] - r["sorg"] - r["sgc"], 1e-6), 0, 1)
            fig = V.lines([("krg", sg, r["krge"] * ug ** r["ng"], V.C("gas"), None), ("krog", sg, r["kroe"] * np.clip(1 - sg / max(1 - r["swc"] - r["sorg"], 1e-6), 0, 1) ** r["nog"], V.C("oil"), None)],
                          "Gas saturation Sg", "Relative permeability", "Gas–oil relative permeability", 400)
            fig.update_xaxes(range=[0, 1]); fig.update_yaxes(range=[0, 1.02]); plot(fig, "krgo")
    with t[3]:
        st.caption("Defaults are typical laboratory values. Change them when you have core data.")
        G_ = {"Miscible gas (Todd–Longstaff)": (("omega", "Mixing parameter ω", 0, 1, .05), ("sorm", "Residual oil to miscible gas", 0, .25, .01), ("misc_width", "Miscibility develops over, bar", 5, 150, 5)),
              "Low-salinity water": (("ls_dsor", "Largest reduction of Sorw", 0, .2, .01), ("ls_krw", "krw multiplier at full effect", .2, 1, .05), ("ls_hi", "No effect above, g/l", 2, 20, .5), ("ls_lo", "Full effect below, g/l", .2, 5, .1)),
              "Polymer": (("rrf", "Residual resistance factor", 1, 8, .1), ("p_ads", "Adsorption, kg/m³", 0, 1, .01), ("ipv", "Inaccessible pore volume", 0, .4, .01), ("sal_exp", "Viscosity–salinity exponent", -1, 0, .02)),
              "Surfactant and alkali": (("ift0", "Oil–water tension, mN/m", 5, 60, 1), ("ift_min", "Tension with surfactant, mN/m", .0005, 1, .001), ("ift_alk", "Tension with alkali, mN/m", .0001, 1, .0005), ("sf_ads", "Surfactant adsorption, kg/m³", 0, 3, .05)),
              "Foam": (("foam_mrf", "Gas mobility reduction factor", 1, 200, 1), ("foam_cref", "Reference concentration, kg/m³", .2, 8, .1), ("foam_sw", "Foam collapses below Sw", .1, .6, .01))}
        x = st.columns(len(G_))
        for b, (n, L) in zip(x, G_.items()):
            b.markdown(f"**{n}**")
            for (k, l, lo, hi, sp) in L:
                field(b, "number_input", l, r, k, lo, hi, sp, **(dict(format="%.4f") if sp < .005 else {}))
    x = st.columns([1, 3])
    if button("Restore template values", "fl_reset", x[0], width="stretch"):
        b = J.template(s.get("template", "anticline")); s["fluid"], s["rock"] = b["fluid"], b["rock"]; refresh(); st.rerun()


# ================================================================== 3 wells
def wells():
    s, d, g = S.pj, S.pj["design"], S.pj["geology"]
    title("Wells", "How many producers and injectors, in which pattern, where and when")
    q = static()
    if q is None:
        return
    gr, m = q
    st.markdown("##### 1. Design")
    x = st.columns([1.5, .8, .8, 1, 1, 1])
    pt = d["pattern"] = x[0].selectbox("Well pattern", list(J.DESIGNS), list(J.DESIGNS).index(d["pattern"]), format_func=lambda k: J.DESIGNS[k][0], key=k_("pat"))
    d["n_prod"] = x[1].number_input("Producers", 1, 80, int(d["n_prod"]), key=k_("np")); d["n_inj"] = x[2].number_input("Water injectors", 0, 80, int(d["n_inj"]), key=k_("ni"))
    field(x[3], "number_input", "Liquid rate per producer, m³/d", d, "q_liq", 1, 5000, 5); field(x[4], "number_input", "Water rate per injector, m³/d", d, "q_inj", 1, 10000, 10)
    if pt in J.LATTICE:
        field(x[5], "number_input", "Well spacing (0 = automatic), m", d, "spacing", 0, 2500, 10)
    x = st.columns([1.5, .8, .8, 1, 1, 1], vertical_alignment="bottom")
    x[0].caption(J.DESIGNS[pt][1] + (f". A complete pattern has {J.RATIO[pt]:.2g} injectors per producer." if pt in J.RATIO else "."))
    d["every"] = x[1].number_input("New producer every, months", 0, 36, int(d["every"]), key=k_("ev")); d["inj_start"] = x[2].number_input("Injection starts after, months", 0, 480, int(d["inj_start"]), key=k_("is"))
    field(x[3], "number_input", "Lowest flowing pressure, bar", d, "bhp_prod", 1, 600, 1); field(x[4], "number_input", "Highest injection pressure, bar", d, "bhp_inj", 10, 900, 1)
    if button("Place wells", "place", x[5], type="primary", width="stretch", icon=":material/grid_on:"):
        rows, msg = J.place(s, gr)
        s["wells"] = rows; S["_wmsg"] = msg; refresh(); st.rerun()
    if pt in J.RATIO and d["n_inj"] and button(f"Use the pattern's own ratio: {max(1, round(J.RATIO[pt] * d['n_prod']))} injectors", "ratio"):
        d["n_inj"] = max(1, round(J.RATIO[pt] * d["n_prod"])); s["wells"], S["_wmsg"] = J.place(s, gr); refresh(); st.rerun()
    if S.get("_wmsg"):
        st.info(U.units.text(S.pop("_wmsg")))
    st.markdown("##### 2. Place and time of every well")
    x1, x2 = st.columns([1.25, 1], gap="medium")
    with x1:
        names = [w["name"] for w in s["wells"]]
        a, b = st.columns([2.6, 1], vertical_alignment="bottom")
        act = a.segmented_control("Click on the map to", ["move", "prod", "inj", "del"], default="move", format_func=lambda k: {"move": "Move well", "prod": "Add producer", "inj": "Add injector", "del": "Delete"}[k], key="w_act", required=True)
        sel = b.selectbox("Well", names, key=k_("w_sel")) if act == "move" and names else None
        _map(gr, m, act, sel)
    with x2:
        _gantt()
    _well_table(gr)
    ok = messages(gr)
    p, i = [sum(w["type"][0] == t for w in s["wells"]) for t in "PI"]
    lq, qi = [sum(w["rate"] for w in s["wells"] if w["type"][0] == t) for t in "PI"]
    kpis([("Producers", str(p), "", "", V.C("prod")), ("Water injectors", str(i), "", "", V.C("inj")), ("Planned liquid rate", nf(lq, 0), "m³/d", "all producers", V.C("liq")), ("Planned water rate", nf(qi, 0), "m³/d", "all injectors", V.C("water")),
          ("Yearly liquid offtake", nf(100 * lq * 365 / m.stoiip, 1), "% of STOIIP", "typical plateau: 3–10 %", V.C("oil"))])


def _map(gr, m, act, sel):
    s = S.pj
    so = np.maximum(m.so0 - m.rf.sorw, 0) * m.pvref
    M = np.where(gr.active.any(2), np.nansum(gr.full(so, 0.), 2) / gr.area, np.nan)
    fig = V.map2d(gr, M, "mob", J.wells_of(s, gr)[0], height=470, title="Mobile oil thickness and wells, m", cmin=0, cmax=float(np.nanpercentile(M, 99.5)))
    ok = np.argwhere(gr.active.any(2))
    X, Y = gr.xc[ok[:, 0], ok[:, 1]], gr.yc[ok[:, 0], ok[:, 1]]
    fig.add_trace(go.Scatter(x=X, y=Y, mode="markers", marker=dict(size=9, color="rgba(255,255,255,0.01)", symbol="square"), customdata=ok + 1, hovertemplate="I %{customdata[0]}, J %{customdata[1]}<extra></extra>", showlegend=False))
    if sel:
        w = next((w for w in s["wells"] if w["name"] == sel), None)
        if w and 1 <= w["i"] <= gr.nx and 1 <= w["j"] <= gr.ny:
            fig.add_trace(go.Scatter(x=[gr.xc[w["i"] - 1, w["j"] - 1]], y=[gr.yc[w["i"] - 1, w["j"] - 1]], mode="markers", marker=dict(size=24, color="rgba(0,0,0,0)", line=dict(color="#fbd36b", width=3)), hoverinfo="skip", showlegend=False))
    U.units.figure(fig)
    fig.update_layout(clickmode="event+select", dragmode="pan")
    if V.theme() == "print":
        fig.update_layout(paper_bgcolor="#ffffff")
    ev = st.plotly_chart(fig, width="stretch", config=U.CFG, key=f"wmap_{S.get('_wm', 0)}", theme=None, on_select="rerun", selection_mode="points")
    pts = [p for p in (ev.selection.points if ev else []) if isinstance(p.get("customdata"), (dict, list, tuple)) and len(p["customdata"]) >= 2]
    if pts:
        c = pts[-1]["customdata"]; c = list(c.values()) if isinstance(c, dict) else list(c); i, j = int(c[0]), int(c[1])
        W = s["wells"]
        if act == "move" and sel:
            next(w for w in W if w["name"] == sel).update(i=i, j=j)
        elif act == "del" and W:
            W.remove(min(W, key=lambda w: (w["i"] - i) ** 2 + (w["j"] - j) ** 2))
        elif act in ("prod", "inj"):
            W.append(_new_well("Producer" if act == "prod" else "Injector", i, j))
        S["_wm"] = S.get("_wm", 0) + 1; refresh(); st.rerun()


def _new_well(kind, i, j):
    s, d = S.pj, S.pj["design"]; pr = kind == "Producer"
    return dict(name=_free("P-" if pr else "I-", [w["name"] for w in s["wells"]]), type=kind, i=i, j=j, start=str(J.add_months(s["time"]["start"], 0 if pr else d["inj_start"])), stop=None, convert=None,
                rate=float(d["q_liq"] if pr else d["q_inj"]), bhp=float(d["bhp_prod"] if pr else d["bhp_inj"]), skin=1.0, top=1, bottom=len(s["geology"]["layers"]))


def _gantt():
    s = S.pj; T_ = s["time"]; end, he = J.date(T_["pred_end"]), J.date(T_["hist_end"])
    fig = go.Figure(); W = s["wells"][::-1]
    seg = {"Producer": ([], [], [], V.C("prod")), "Injector": ([], [], [], V.C("inj"))}
    for w in W:
        a = max(J.date(w["start"] or T_["start"]), J.date(T_["start"])); b = min(J.date(w["stop"]), end) if w.get("stop") else end
        c = J.date(w["convert"]) if w.get("convert") else None
        parts = [(w["type"], a, min(b, c))] + ([("Injector", max(a, c), b)] if c < b else []) if c and w["type"] == "Producer" else [(w["type"], a, b)]
        for k, u, v in parts:
            if v > u:
                q = seg[k]; q[0].append(w["name"]); q[1].append(str(u)); q[2].append((v - u).days * 864e5)
    for k, (n, b, L, col) in seg.items():
        if n:
            fig.add_trace(go.Bar(y=n, x=L, base=b, orientation="h", name=k + "s", marker=dict(color=col, cornerradius=3), hovertemplate="%{y}: from %{base|%b %Y}<extra></extra>"))
    V.layout(fig, "Drilling and injection schedule", max(500, 17 * len(W) + 120), hover="closest")
    fig.update_xaxes(type="date"); fig.update_yaxes(categoryorder="array", categoryarray=[w["name"] for w in W], dtick=1, tickfont=dict(size=10.5)); fig.update_layout(bargap=.3, barmode="overlay")
    V.vline(fig, str(he)); fig.add_annotation(x=str(he), y=1.0, yref="paper", yanchor="bottom", text="history ends", showarrow=False, font=dict(size=11, color=V.C("muted"))); plot(fig, "gantt")


def _well_table(gr):
    s = S.pj; nz = gr.nz
    C = {"name": ("Well", "str", dict(width="small")), "type": ("Type", "sel", dict(options=["Producer", "Injector"], width="small")), "i": ("I", "int", dict(lo=1, hi=gr.nx, width="small")), "j": ("J", "int", dict(lo=1, hi=gr.ny, width="small")),
         "start": ("Start", "date", dict(width="small")), "stop": ("Shut in", "date", dict(width="small", help="Empty = stays in service")), "convert": ("Injector from", "date", dict(width="small", help="Date of conversion of a producer to water injection")),
         "rate": ("Rate, m³/d", "num", dict(lo=0, hi=20000, dec=0, help="Liquid or oil rate of a producer, water rate of an injector")), "bhp": ("BHP limit, bar", "num", dict(lo=1, hi=900, dec=0, help="Lowest flowing or highest injection pressure")),
         "skin": ("Skin", "num", dict(width="small", lo=-6, hi=50, dec=1)), "top": ("Top", "int", dict(lo=1, hi=nz, width="small", help="Perforated layers")), "bottom": ("Base", "int", dict(lo=1, hi=nz, width="small", help="Perforated layers"))}
    def new(n, r):
        c = np.unravel_index(np.argmax(oil_column(gr)), (gr.nx, gr.ny))
        d = _new_well("Producer", int(c[0]) + 1, int(c[1]) + 1); d["name"] = _free("P-", [w["name"] for w in s["wells"]] + [w["name"] for w in r]); return d
    s["wells"] = editor(s["wells"], C, "wells", new, height=min(36 * len(s["wells"]) + 78, 560))
    note("Edit any cell, or type into the empty last row to add a well. Wells that start after the history are drilled during the prediction. Producers are perforated only above the OWC.")


# ================================================================== 4 history
@st.cache_resource(show_spinner=False, max_entries=6)
def _hist(sl, name, _t):
    return store.load_result(os.path.join(J.folder(sl), name))


def hist(name="history.npz"):
    fn = os.path.join(J.folder(S.ps), name)
    return _hist(S.ps, name, os.path.getmtime(fn)) if os.path.exists(fn) else None


def days(t, start=None):
    d0 = dt.datetime.fromisoformat(str(start or run_spec()["time"]["start"])[:10])
    return [d0 + dt.timedelta(days=float(x)) for x in t]


def run_spec():
    fn = os.path.join(J.folder(S.ps), "run.json")
    return _spec(fn, os.path.getmtime(fn)) if os.path.exists(fn) else S.pj


@st.cache_data(show_spinner=False)
def _spec(fn, _t):
    return J.upgrade(json.load(open(fn, encoding="utf8")))


def history():
    s = S.pj; T_, C = s["time"], s["control"]
    title("History run", "Choose the period, run the simulator, then lay the observation data over the result")
    x = st.columns([1, 1, 1, 1, 1, 1.1], vertical_alignment="bottom")
    lo, hi = dt.date(1900, 1, 1), dt.date(2150, 1, 1)
    a = x[0].date_input("History from", J.date(T_["start"]), lo, hi, format="YYYY-MM-DD", key=k_("t0")); b = x[1].date_input("History to", J.date(T_["hist_end"]), lo, hi, format="YYYY-MM-DD", key=k_("t1"))
    if a and str(a) != T_["start"]:
        sh = (a - J.date(T_["start"])).days
        for w in s["wells"]:
            for n in ("start", "stop", "convert"):
                if w.get(n):
                    w[n] = str(J.date(w[n]) + dt.timedelta(days=sh))
        T_["start"] = str(a); S["_hmsg"] = "The well dates were moved together with the start of the history."
        refresh(); st.rerun()
    if b:
        if J.date(T_["pred_end"]) <= b:
            T_["pred_end"] = str(J.add_months(b, 240))
        T_["hist_end"] = str(b)
    C["prod"] = x[2].selectbox("Producers controlled by", ["liquid", "oil"], ["liquid", "oil"].index(C["prod"]), format_func=lambda v: {"liquid": "Liquid rate", "oil": "Oil rate"}[v], key=k_("cp"))
    C["inj"] = x[3].selectbox("Injection controlled by", ["rate", "vrr"], ["rate", "vrr"].index(C["inj"]), format_func=lambda v: {"rate": "Well rates", "vrr": "Voidage replacement"}[v], key=k_("ci"))
    if C["inj"] == "vrr":
        field(x[4], "number_input", "Voidage replacement ratio", C, "vrr", 0, 2, .05)
    else:
        C["variability"] = x[4].slider("Rate variation, %", 0, 30, int(round(100 * C["variability"])), 1, key=k_("var"), help="Choke changes and short shut-ins, as in field operation. 0 = constant rates") / 100
    if S.get("_hmsg"):
        st.info(S.pop("_hmsg"))
    q = static()
    if q is None or not messages(q[0]):
        return
    stt = status()
    if button("Run history", "run_h", x[5], type="primary", width="stretch", icon=":material/play_arrow:"):
        bar = st.progress(0., "Starting the simulator…"); t0 = time.time(); y0 = J.date(T_["start"])
        try:
            autosave()
            J.run_history(S.ps, s, lambda f, i: bar.progress(min(f, 1.), U.units.text(f"{y0 + dt.timedelta(days=float(i['t'])):%b %Y} · oil {i['qo']:.0f} m³/d · {i['p']:.0f} bar")))
            S["_ht"] = time.time() - t0; bar.empty(); st.toast(f"History finished in {S['_ht']:.0f} s"); st.rerun()
        except (GeologyError, ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
            bar.empty(); st.error(f"The run stopped: {e}")
    if stt == "none":
        st.info("The history has not been run yet. Press “Run history”.", icon=":material/info:"); return
    if stt == "stale":
        st.warning("The inputs were changed after the run shown below. Run the history again to update it. Forecasts and ensembles of the earlier model are then set aside.", icon=":material/update:")
    r = hist(); d = days(r.t)
    wp = [n for q, n in enumerate(r.wells) if (r.kind[:, q] > 0).any()]
    kpis([("Oil produced", nf(r.cum["qo"][-1] / 1e6, 2), "10⁶ m³", f"recovery {100 * r.rf[-1]:.1f} %", V.C("oil")), ("Oil rate at the end", nf(r.f("qo")[-1], 0), "m³/d", f"peak {r.f('qo').max():.0f} m³/d", V.C("oil")),
          ("Water cut at the end", nf(100 * r.wct[-1], 1), "%", "", V.C("water")), ("GOR at the end", nf(r.gor[-1], 0), "m³/m³", f"start {r.gor[min(3, len(r.gor) - 1)]:.0f} m³/m³", V.C("gas")),
          ("Average pressure", nf(r.pavg[-1], 0), "bar", f"start {r.pavg[0]:.0f} bar", V.C("pres")), ("Water injected", nf(r.cum["wi"][-1] / 1e6, 2), "10⁶ m³", "", V.C("inj"))])
    t = st.tabs(["Observation data", "All variables", "Wells", "Saturation in 3D", "Data"])
    with t[0]:
        _obs_panel(r, d)
    with t[1]:
        _overview(r, d)
    with t[2]:
        _wells_hist(r, d, wp)
    with t[3]:
        _hist3d(r, d)
    with t[4]:
        _hist_data(r, d)


def lab(v):
    n, u, _ = J.VARS[v]
    return f"{n}, {u}"


def points(r, v, q=None):
    """Observation points of a field variable (or of well q): imported data first, otherwise generated."""
    c = S.pj["obs"][v]
    own = c.get("own")
    if q is None and own:
        y = np.full(len(r.t), np.nan)
        for m, val in own:
            if m < len(y):
                y[m] = val
        return y
    return J.observe(J.field_series(r, v) if q is None else J.well_series(r, v, q), c, v, 0 if q is None else q + 1)


def _obs_dots(fig, d, y, c, **kw):
    fig.add_trace(V.dots(d, y, "Observed", size=c["size"], **kw))
    if c.get("fill"):
        fig.data[-1].marker.color = V.C("obs")


PRE = {"Excellent": (.25, .5), "Good": (1., 1.), "Fair": (2.6, 1.6), "Poor": (5.5, 2.4)}


@st.fragment
def _obs_panel(r, d):
    s = S.pj
    v = st.pills("Variable", J.FIELD_VARS, default="qo", format_func=lambda x: J.VARS[x][0], key="ob_v", required=True)
    c = s["obs"][v]; y = J.field_series(r, v)
    x1, x2 = st.columns([2.5, 1], gap="medium")
    with x2:
        st.markdown(f"**{J.VARS[v][0]}: observation points**")
        c["show"] = st.toggle("Show the points", c["show"], key=k_(f"ob_s_{v}"))
        c["every"] = st.slider("One point every, months", 1, 24, int(c["every"]), key=k_(f"ob_e_{v}"), help="Smaller = more points")
        c["size"] = st.slider("Point size", 2, 20, int(c["size"]), key=k_(f"ob_z_{v}"))
        c["fill"] = st.checkbox("Filled points", c.get("fill", False), key=k_(f"ob_f_{v}"))
        if c.get("own"):
            st.info("Imported points are shown.")
            if button("Return to generated points", "ob_own"):
                c.pop("own"); autosave(); st.rerun()
        else:
            z = st.segmented_control("Match quality", list(PRE), default=None, key=k_(f"ob_q_{v}"))
            if z and S.get(f"_obq_{v}") != (z, S.pv):
                b = {**J.OBS0, **J.OBS[v]}
                c["dev"], c["noise"], c["shift"] = round(b["dev"] * PRE[z][0], 2), round(b["noise"] * PRE[z][1], 2), 0.0
                S.pv += 1; S[f"_obq_{v}"] = (z, S.pv); S[k_(f"ob_q_{v}")] = z; st.rerun(scope="fragment")
            un = "percentage points" if v == "wct" else "%"
            c["dev"] = st.slider(f"Mismatch, {un}", 0., 40., float(min(c["dev"], 40)), .25, key=k_(f"ob_d_{v}"), help="Slow drift of the points away from the simulated curve")
            c["noise"] = st.slider(f"Scatter, {un}", 0., 25., float(min(c["noise"], 25)), .25, key=k_(f"ob_n_{v}"), help="Random error of single points")
            c["shift"] = st.slider(f"Constant offset, {un}", -30., 30., float(c["shift"]), .5, key=k_(f"ob_b_{v}"))
            if len(d) > 13:
                w = st.slider("Mismatch only in this part of the history, %", 0, 100, (int(100 * c["t0"]), int(100 * c["t1"])), 5, key=k_(f"ob_w_{v}"))
                c["t0"], c["t1"] = w[0] / 100, w[1] / 100
            if button("Another set of points", f"ob_r_{v}", icon=":material/casino:", width="stretch"):
                c["seed"] = int(np.random.default_rng().integers(1, 99999))
    o = points(r, v); f = J.fit(y, o); gr = J.grade(v, f)
    with x1:
        fig = V.lines([("Simulated", d, y, V.C(J.VARS[v][2]), None, 2.6)], "", lab(v), f"{J.VARS[v][0]}: history run and observation data", 560, legend=True)
        if c["show"]:
            _obs_dots(fig, d, o, c, hovertemplate="%{y:.4g}")
        ok = np.isfinite(y)
        if v in ("pavg", "bhp") and ok.any():
            z = np.r_[y[ok], o[np.isfinite(o)]]; pad = .12 * max(np.ptp(z), .04 * z.max()); fig.update_yaxes(range=[z.min() - pad, z.max() + pad])
        else:
            fig.update_yaxes(rangemode="tozero")
        plot(fig, "ob_main")
        if f:
            col = {"Excellent": "good", "Good": "good", "Fair": "pres", "Poor": "bad"}[gr]
            u = J.VARS[v][1]
            kpis([("Match", gr, "", "of the points shown", V.C(col)), ("Mean error (RMSE)", nf(f["rmse"], 1 if f["rmse"] > 5 else 2), u, f"{f['nrmse']:.1f} % of the mean" if v != "wct" else "percentage points", V.C("accent")), ("R²", nf(f["r2"], 3), "", "", V.C("accent")), ("Points", str(f["n"]), "", f"of {len(y)} months", V.C("muted"))])
        note("Imported observation points." if c.get("own") else "The points are generated around the simulated curve with the settings on the right. They are not field measurements, so say so in the thesis. Real measurements can be imported on the tab “Data”.")
    autosave()


def _overview(r, d):
    V_ = [v for v in J.FIELD_VARS if not (v == "wi" and r.f("wi").max() <= 0)]
    n = int(np.ceil(len(V_) / 2))
    fig = make_subplots(rows=n, cols=2, subplot_titles=[lab(v) for v in V_], vertical_spacing=.27 / n / 1.6, horizontal_spacing=.075, shared_xaxes=True)
    for q, v in enumerate(V_):
        c = S.pj["obs"][v]; k = dict(row=q // 2 + 1, col=q % 2 + 1)
        fig.add_trace(V.line(d, J.field_series(r, v), "Simulated", V.C(J.VARS[v][2]), 2.2, showlegend=False, hovertemplate="%{y:.4g}"), **k)
        if c["show"]:
            _obs_sub(fig, d, points(r, v), c, q == 0, k)
        fig.update_yaxes(rangemode="normal" if v == "pavg" else "tozero", **k)
    plot(V.layout(fig, None, 265 * n + 60), "ob_all")


def _obs_sub(fig, d, y, c, leg, k, scale=.75):
    t = V.dots(d, y, "Observed", size=max(2.5, c["size"] * scale), showlegend=leg, legendgroup="obs", hovertemplate="%{y:.4g}")
    if c.get("fill"):
        t.marker.color = V.C("obs")
    fig.add_trace(t, **k)


def _wells_hist(r, d, wp, key="hw", split=None):
    v = st.pills("Variable", J.WELL_VARS, default="qo", format_func=lambda x: J.VARS[x][0], key=key + "_v", required=True)
    L = [n for q, n in enumerate(r.wells) if np.isfinite(J.well_series(r, v, q)).any()]
    if not L:
        st.info("No well has this variable."); return
    sel = st.multiselect("Wells", L, L[:12], key=f"{key}_s_{v}_{len(L)}") or L[:1]
    c = S.pj["obs"][v]; cols = min(4, len(sel)); rows = int(np.ceil(len(sel) / cols))
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=sel, shared_xaxes=True, vertical_spacing=.34 / max(rows, 2) / 1.6, horizontal_spacing=.04)
    for q, n in enumerate(sel):
        w = r.wells.index(n); k = dict(row=q // cols + 1, col=q % cols + 1)
        fig.add_trace(V.line(d, J.well_series(r, v, w), "Simulated", V.C(J.VARS[v][2]), 1.9, showlegend=q == 0, legendgroup="s", hovertemplate="%{y:.4g}"), **k)
        if c["show"]:
            _obs_sub(fig, d, points(r, v, w), c, q == 0, k, .62)
        fig.update_yaxes(rangemode="normal" if v == "bhp" else "tozero", **k)
    V.layout(fig, lab(v), 190 * rows + 110, hover="closest"); fig.update_xaxes(tickformat="%Y", nticks=4)
    plot(fig, key + "_f")
    note("Points of the wells use the settings of the same variable" + (" (bottom-hole pressure has its own settings below)." if v == "bhp" else "."))
    if v == "bhp":
        x = st.columns(4)
        c["every"] = x[0].slider("One point every, months", 1, 24, int(c["every"]), key=k_("bh_e")); c["size"] = x[1].slider("Point size", 2, 20, int(c["size"]), key=k_("bh_z"))
        c["dev"] = x[2].slider("Mismatch, %", 0., 40., float(c["dev"]), .25, key=k_("bh_d")); c["noise"] = x[3].slider("Scatter, %", 0., 25., float(c["noise"]), .25, key=k_("bh_n"))


@st.cache_resource(show_spinner=False, max_entries=6)
def _grid_run(_s, h):
    return J.grid_of(_s["geology"])


def grid_run():
    s = run_spec()
    return _grid_run(s, J.digest(s["geology"]))


def _hist3d(r, d):
    g = grid_run(); D = days(r.snap_t)
    x = st.columns([1.2, 2, 1.2])
    pr = x[0].selectbox("Show", ["tern", "so", "sw", "sg", "p"], format_func=V.pname, key="h3_p")
    it = x[1].select_slider("Date", range(len(D)), len(D) - 1, format_func=lambda i: f"{D[i]:%b %Y}", key=f"h3_t{len(D)}")
    cut = x[2].slider("Cut-away (Y row)", 0, g.ny - 2, 0, key=f"h3_c{g.ny}")
    q = lambda n: r.snaps[n][it].astype(float)
    v = V.ternary(q("so"), q("sw"), q("sg")) if pr == "tern" else q(pr)
    vis = g.active.copy(); vis[:, :cut] = False
    k = r.kind[min(int(round(r.snap_t[it] / MONTH)), len(r.kind)) - 1]
    W = _wells_at(r, k)
    lim = {"so": (0, .85), "sw": (0, 1), "sg": (0, .6)}.get(pr, (float(np.percentile(r.snaps["p"], 1)), float(np.percentile(r.snaps["p"], 99))))
    plot(V.reservoir3d(g, v, pr, W, vis, False, *lim, height=640, title=f"{V.pname(pr)} · {D[it]:%B %Y}"), "h3d")


def _wells_at(r, k):
    W = J.wells_of(run_spec(), grid_run())[0]
    return [dict(name=w.name, i=w.ij[0], j=w.ij[1], kind=int(k[r.wells.index(w.name)]) if w.name in r.wells else 0, cells=w.cells, dir="z") for w in W]


def _hist_data(r, d):
    s = S.pj
    df = pd.DataFrame({"Date": [f"{x:%Y-%m-%d}" for x in d]})
    for v in J.FIELD_VARS:
        df[lab(v)] = np.round(J.field_series(r, v), 4 if v == "cumo" else 2)
        o = points(r, v)
        if s["obs"][v]["show"]:
            n, u, _ = J.VARS[v]; df[f"{n} (points), {u}"] = np.round(o, 4 if v == "cumo" else 2)
    table(df, height=420)
    own = any(c.get("own") for c in s["obs"].values())
    st.download_button("Download CSV", "# WEOR Lab simulation result. Columns with (points) are " + ("generated from the model or imported" if own else "generated from the model, not measured") + "\n" + U.units.frame(df).to_csv(index=False), f"{S.ps}_history.csv", key="hd_dl")
    st.markdown("##### Import your own observation points")
    up = st.file_uploader("CSV with a “date” column (YYYY-MM-DD) and any of: " + ", ".join(J.FIELD_VARS) + " (metric units)", ["csv"], key=f"ob_up_{S.pv}")
    if up is not None:
        try:
            Q = J.read_points(up.getvalue().decode("utf-8-sig"), run_spec()["time"]["start"], len(r.t))
            for v, y in Q.items():
                s["obs"][v]["own"] = [(int(i), float(y[i])) for i in np.nonzero(np.isfinite(y))[0]]
            autosave(); refresh(); st.toast("Imported: " + ", ".join(J.VARS[v][0] for v in Q)); st.rerun()
        except ValueError as e:
            st.error(str(e))


# ================================================================== 5 ensemble and history match
def _epath(n):
    return os.path.join(J.folder(S.ps), n)


@st.cache_resource(show_spinner=False, max_entries=3)
def _ens(fn, _t):
    with open(fn, "rb") as f:
        return pickle.load(f)


def ens(n):
    fn = _epath(n)
    if not os.path.exists(fn):
        return None
    e = _ens(fn, os.path.getmtime(fn))
    return e if e["stamp"] == J.stamp(run_spec()) else None


def ensemble():
    s = S.pj
    title("Ensemble and history match", "Optional. First run many equally possible models, then let the ES-MDA algorithm fit them to the observation points")
    if status() == "none":
        st.info("Run the history first: the ensemble uses its rates and observation points."); return
    if status() == "stale":
        st.warning("The inputs were changed after the last history run. The ensemble uses the model of that run.")
    key = J.key_of(S.ps); r = hist(); d = days(r.t)
    E = ens("ensemble.pkl"); M = ens("match.pkl")
    sec = max(S.get("_ht", 8.0), 2.0) * 1.5 / max(min(os.cpu_count() or 1, 8), 1)
    st.markdown("##### 1. Ensemble run")
    x = st.columns([1, 1, 1, 1], vertical_alignment="bottom")
    ne = x[0].slider("Number of models", 10, 150, 40, 5, key="en_n"); sp = x[1].slider("Uncertainty of the inputs, %", 25, 200, 100, 25, key="en_u", help="100 % = typical spread: ln k 0.55 and 0.22 per layer, faults ± 0.45 log units, rel perm end points ± 0.03–0.05")
    sd = x[2].number_input("Random seed", 1, 9999, 1, key="en_s")
    if button("Run ensemble", "en_run", x[3], type="primary", width="stretch", icon=":material/scatter_plot:"):
        autosave(); bar = st.progress(0., "Preparing the models…"); t0 = time.time()
        c = hm.get_case(key); c.spread = sp / 100
        P_ = [c.prior(sd * 1000 + i) for i in range(ne)]
        sims = hm.run_ensemble(key, P_, None, lambda f: bar.progress(min(f, 1.), f"{int(round(f * ne))} of {ne} models"))
        ok = [i for i, z in enumerate(sims) if z is not None]
        with open(_epath("ensemble.pkl"), "wb") as f:
            pickle.dump(dict(stamp=J.stamp(run_spec()), prior=[P_[i] for i in ok], sims=[sims[i] for i in ok], seed=sd, spread=sp / 100), f)
        if os.path.exists(_epath("match.pkl")):
            os.remove(_epath("match.pkl"))
        bar.empty(); st.toast(f"{len(ok)} models in {time.time() - t0:.0f} s"); st.rerun()
    x[3].caption(f"about {max(ne * sec / 60, .5):.0f} min on this computer")
    st.markdown("##### 2. History match (ES-MDA)")
    x = st.columns([1, 1, 1, 1], vertical_alignment="bottom")
    na = x[0].slider("Iterations", 1, 6, 4, key="hm_na"); inf = x[1].slider("Tolerance to the observations", .5, 4., 1.6, .1, key="hm_in", help="Larger = looser match: the assumed measurement error is multiplied by this number")
    s["control"]["blind"] = x[2].number_input("Last months kept for a blind test", 0, 120, int(s["control"].get("blind", 0)), 6, key=k_("bl"))
    if button("Run history match", "hm_run", x[3], type="primary", width="stretch", disabled=E is None, icon=":material/tune:"):
        autosave(); bar = st.progress(0., "Starting…"); t0 = time.time()
        try:
            H = hm.esmda(key, len(E["prior"]), na, inf, seed=int(E["seed"]), start=(E["prior"], E["sims"]), log=lambda *_: None, progress=lambda f, it: bar.progress(min(f, 1.), f"Iteration {it} of {na}"))
            with open(_epath("match.pkl"), "wb") as f:
                pickle.dump(dict(stamp=J.stamp(run_spec()), H={k: v for k, v in H.items() if k not in ("prior", "prior_sim")}, na=na), f)
            hm.save_hm(key, H); bar.progress(1., "Running the best model…"); J.use_matched(S.ps)
            bar.empty(); st.toast(f"History match finished in {(time.time() - t0) / 60:.1f} min"); st.rerun()
        except (ValueError, np.linalg.LinAlgError) as e:
            bar.empty(); st.error(f"The match stopped: {e}")
    x[3].caption(f"about {max(ne * sec * na / 60, 1):.0f} min" if E is not None else "run the ensemble first")
    if E is None:
        return
    nw = E["sims"][0]["qo"].shape[1]
    F = lambda sims, v: np.array([_simvar(z, v) for z in sims])
    pr = E["sims"]; po = M["H"]["post_sim"] if M else None
    jb = None
    if M:
        J_ = M["H"]["J"]; jb = int(np.nanargmin(J_[-1]))
        kpis([("Models", str(len(po)), "", "", V.C("accent")), ("Mismatch before", nf(np.median(J_[0]), 1), "", "median, normalised", V.C("muted")), ("Mismatch after", nf(np.median(J_[-1]), 2), "", f"best model {np.nanmin(J_[-1]):.2f}", V.C("good")),
              ("Oil in place", f"{np.percentile([z['stoiip'] for z in po], 10) / 1e6:.1f}–{np.percentile([z['stoiip'] for z in po], 90) / 1e6:.1f}", "10⁶ m³", "P90–P10 of the matched models", V.C("oil"))])
    t = st.tabs(["Field", "Wells", "Parameters", "Convergence"])
    split = d[-int(s["control"]["blind"])] if M and s["control"]["blind"] else None
    with t[0]:
        mode = st.segmented_control("Show", ["band", "lines"], default="band", format_func=lambda q: {"band": "P10–P90 range", "lines": "Every model"}[q], key="en_m", required=True)
        for a in (("qo", "ql"), ("qw", "qg"), ("wct", "gor"), ("pavg", "cumo")):
            for b, v in zip(st.columns(2), a):
                with b:
                    A = F(pr, v); B = F(po, v) if po else None; c = s["obs"][v]
                    fig = go.Figure()
                    if mode == "lines":
                        for Z, col, n, a_ in ((A, V.C("prior"), "Ensemble", .35), (B, V.C("band"), "Matched models", .45)):
                            if Z is not None:
                                for q, z in enumerate(Z):
                                    fig.add_trace(go.Scatter(x=d, y=z, mode="lines", line=dict(color=f"rgba({col},{a_})", width=1), name=n, legendgroup=n, showlegend=q == 0, hoverinfo="skip"))
                    else:
                        with np.errstate(all="ignore"):
                            f = lambda Z, q: np.nan_to_num(np.nanpercentile(np.where(np.isfinite(Z), Z, np.nan), q, 0)) if np.isfinite(Z).any() else np.zeros(len(d))
                            fig.add_trace(V.band(d, f(A, 10), f(A, 90), V.C("prior") if B is not None else V.C("band"), .22 if B is not None else .34, "Ensemble P10–P90"))
                            if B is not None:
                                fig.add_trace(V.band(d, f(B, 10), f(B, 90), V.C("band"), .45, "Matched P10–P90"))
                            fig.add_trace(V.line(d, f(B if B is not None else A, 50), "Median", V.C("accent"), 2.2))
                    if B is not None:
                        fig.add_trace(V.line(d, B[jb], "Best model", V.C("cat")[1], 2))
                    if c["show"]:
                        _obs_dots(fig, d, points(r, v), c)
                    if split:
                        V.vline(fig, split, "blind test")
                    V.layout(fig, J.VARS[v][0], 330); fig.update_yaxes(title=lab(v), rangemode="normal" if v == "pavg" else "tozero"); plot(fig, "en_" + v)
    with t[1]:
        v = st.pills("Variable", ["wct", "gor", "bhp", "qo", "qw"], default="wct", format_func=lambda q: J.VARS[q][0], key="en_wv", required=True)
        L = [q for q, n in enumerate(r.wells) if np.isfinite(J.well_series(r, v, q)).any()][:16]
        k = 100 if v == "wct" else 1
        def get(n):
            q = r.wells.index(n); on = np.isfinite(J.well_series(r, v, q))
            z = lambda S_: np.where(on, np.array([m[v][:, q] for m in S_], float) * k, np.nan)
            with np.errstate(all="ignore"):
                pc = lambda Z: tuple(np.nanpercentile(np.where(np.isfinite(Z), Z, np.nan), p, 0) for p in (10, 90))
                A = z(pr); B = z(po) if po else None
                return dict(prior=pc(A), post=pc(B) if B is not None else None, best=B[jb] if B is not None else np.nanmedian(A, 0), obs=points(r, v, q) if s["obs"][v]["show"] else None, tozero=v != "bhp")
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plot(V.small_multiples(d, [r.wells[q] for q in L], get, lab(v), split), "en_w")
        note("The match uses water cut, GOR and bottom-hole pressure of the wells with the observation settings of the history page.")
    with t[2]:
        nm = dict(kvkh="log₁₀ kv/kh", sorw="Sorw", krwe="krw end point", nw="Corey nw", now="Corey now", sorg="Sorg", aqs="log₁₀ aquifer size", aqj="log₁₀ aquifer strength")
        g = grid_run()
        for q, (f, _) in enumerate(g.fault_lines):
            nm[f"f{q}"] = f"log₁₀ T, {f.name}"
        cs = st.columns(4)
        for q, k in enumerate(E["prior"][0].s):
            with cs[q % 4]:
                H_ = [("Ensemble", np.array([p.s[k] for p in E["prior"]]), V.C("muted"))]
                if M:
                    H_.append(("Matched", np.array([p.s[k] for p in M["H"]["post"]]), V.C("accent")))
                plot(V.hist_compare(H_, nm.get(k, k), nm.get(k, k), height=250), "ep_" + k)
    with t[3]:
        if not M:
            st.info("Run the history match to see how the mismatch falls.")
        else:
            fig = go.Figure()
            for q, j in enumerate(M["H"]["J"]):
                fig.add_trace(go.Box(y=j, name="Ensemble" if q == 0 else f"Iteration {q}", marker_color=V.C("muted") if q == 0 else V.C("accent"), boxpoints="outliers", showlegend=False))
            V.layout(fig, "Normalised data mismatch", 420, legend=False, hover="closest"); fig.update_yaxes(type="log", title="Mismatch (1 = measurement error)"); plot(fig, "en_j")


def _simvar(z, v):
    qo, qw = z["qo"].astype(float), z["qw"].astype(float); o, w = qo.sum(1), qw.sum(1)
    with np.errstate(all="ignore"):
        g = (np.where(np.isfinite(z["gor"]), z["gor"], 0) * qo).sum(1)
        return {"qo": o, "qw": w, "ql": o + w, "qg": g / 1e3, "wct": np.where(o + w > 0, 100 * w / (o + w), np.nan), "gor": np.where(o > 1e-6, g / o, np.nan), "pavg": z["pavg"], "cumo": z["cumo"] / 1e6}[v]


# ================================================================== 6 prediction
GR = {"Natural drive": ":material/arrow_downward:", "Waterflood": ":material/water_drop:", "Chemical EOR": ":material/science:", "Water–gas EOR": ":material/air:", "Gas EOR": ":material/bubble_chart:", "Thermal EOR": ":material/local_fire_department:"}
PAT = {"existing": "Existing wells", "none": "No injection", "peripheral": "Denser peripheral row", "crestal": "Crestal conversion", "fivespot": "Five-spot", "inv9": "Inverted nine-spot", "ninespot": "Normal nine-spot", "sevenspot": "Inverted seven-spot", "norm7": "Normal seven-spot",
       "dline": "Direct line drive", "line": "Staggered line drive"}


def prediction():
    s = S.pj; T_ = s["time"]
    title("Prediction", "Depletion drive, waterflood or any EOR method, each with its own default parameters")
    if status() == "none":
        st.info("Run the history first: the prediction starts from its last day."); return
    if status() == "stale":
        st.warning("The inputs were changed after the last history run. The prediction continues that run. Run the history again to use the new inputs.")
    rs = run_spec()
    has = os.path.exists(_epath("restart_hm.pkl")) and ens("match.pkl") is not None
    x = st.columns([1, 1, 1.6, 1.2], vertical_alignment="bottom")
    x[0].date_input("Prediction from", J.date(rs["time"]["hist_end"]), disabled=True, format="YYYY-MM-DD", key=f"pr_a_{rs['time']['hist_end']}", help="The prediction starts where the history run ends")
    h1 = J.date(rs["time"]["hist_end"])
    b = x[1].date_input("Prediction to", max(J.date(T_["pred_end"]), J.add_months(h1, 12)), J.add_months(h1, 12), J.add_months(h1, 600), format="YYYY-MM-DD", key=k_("pr_b"))
    if b:
        T_["pred_end"] = str(b)
    yrs = max(1, int(round((J.date(T_["pred_end"]) - h1).days / 365.25)))
    mod = x[2].segmented_control("Model", ["base", "hm"] if has else ["base"], default="base", format_func=lambda q: {"base": "Project model", "hm": "Best matched model"}[q], key=f"pr_m{has}", required=True)
    st.markdown("##### Recovery methods to test")
    L = s["scenarios"]
    if not L:
        L += [J.scenario(s, "depletion"), J.scenario(s, "water"), J.scenario(s, "wag_co2")]
    G_ = {}
    for k, (n, g, *_) in J.SCENARIOS.items():
        G_.setdefault(g, []).append(k)
    a, b = st.columns(2)
    for q, (g, K) in enumerate(G_.items()):
        with (a, a, a, b, b, b)[q]:
            on = [k for k in K if any(d["key"] == k and not d.get("variant") for d in L)]
            now = st.pills(f"{GR[g]} {g}", K, default=on, selection_mode="multi", format_func=lambda k: J.SCENARIOS[k][0], key=k_("pl_" + g))
            for k in K:
                if k in now and k not in on:
                    L.append(J.scenario(s, k))
                elif k in on and k not in now:
                    L[:] = [d for d in L if d["key"] != k or d.get("variant")]
    L.sort(key=lambda d: list(J.SCENARIOS).index(d["key"]))
    if not L:
        st.info("Choose at least one method."); return
    for d in L:
        d["years"] = yrs
    R = store.list_runs(J.key_of(S.ps))
    done = {n: _run_strategy(fn, os.path.getmtime(fn)) for n, fn in R.items()}
    def state(d):
        q = done.get(store.slug(d["name_en"] + (" · matched" if mod == "hm" else "")))
        return "new" if q is None else "ok" if _same(q, d) else "changed"
    todo = [d for d in L if state(d) != "ok"]
    x = st.columns([1.2, 1.2, 2.6], vertical_alignment="center")
    go1 = button(f"Run {len(todo)} scenario{'s' if len(todo) != 1 else ''}", "pr_run", x[0], type="primary", width="stretch", disabled=not todo, icon=":material/play_arrow:")
    go2 = button("Run all again", "pr_all", x[1], width="stretch", disabled=len(todo) == len(L))
    x[2].caption(("Everything selected has been run." if not todo else f"{len(L) - len(todo)} of {len(L)} are up to date.") + " Scenarios run in parallel on all processor cores.")
    tb = st.tabs([{"ok": "✓ ", "changed": "● ", "new": "○ "}[state(d)] + d["name_en"] for d in L])
    for t, (q, d) in zip(tb, enumerate(list(L))):
        with t:
            _params(d, f"{d['key']}_{d.get('variant', 0)}", L)
    if go1 or go2:
        run = todo if go1 else L
        autosave(); bar = st.progress(0., "Starting…"); t0 = time.time()
        cb = lambda f, n: bar.progress(min(max(f, 0.), 1.), f"{n}" + (f" · {int(round(f * len(run)))} of {len(run)}" if len(run) > 1 else ""))
        try:
            err = {n: e for n, e in J.run_many(S.ps, [dict(d) for d in run], mod, cb).items() if e}
            bar.empty()
            for n, e in err.items():
                st.error(f"{n} stopped: {e}")
            if not err:
                st.toast(f"{len(run)} scenarios in {time.time() - t0:.0f} s"); autosave(); st.rerun()
        except Exception as e:
            bar.empty(); st.error(f"The run stopped: {e}")
    if R:
        st.divider(); together(short=True)


@st.cache_data(show_spinner=False)
def _run_strategy(fn, _t):
    with np.load(fn) as z:
        return json.loads(str(z["meta"]))["meta"]["strategy"]


def _same(a, d):
    return all(a.get(k) == v or (isinstance(v, float) and isinstance(a.get(k), (int, float)) and abs(a[k] - v) < 1e-9) for k, v in d.items() if k in a and k not in ("name", "name_en", "group"))


def _params(d, w, L):
    kk = lambda n: k_(f"sc_{w}_{n}")
    sl = lambda b, lab, n, lo, hi, sp, **kw: d.__setitem__(n, type(d[n])(b.slider(lab, lo, hi, type(lo)(min(max(d[n], lo), hi)), sp, key=kk(n), **kw)))
    nu = lambda b, kind, lab, n, lo, hi, sp, **kw: d.__setitem__(n, float(num(b, kind, lab, float(lo), float(hi), float(d[n]), float(sp), key=kk(n), **kw)))
    note(J.SCENARIOS[d["key"]][2] + ".")
    me = d["method"]
    x1, x2, x3 = st.columns(3, gap="medium")
    with x1:
        st.markdown("**Method**")
        if d["key"] == "depletion":
            st.caption("All injectors are shut at the start of the prediction. Pressure support comes from the reservoir itself.")
        elif me == "water":
            if d["cyclic"]:
                sl(st, "Half-cycle, months", "cyclic", 1, 24, 1)
            elif d["flowdir"]:
                sl(st, "Half-cycle of each injector group, months", "flowdir", 1, 24, 1)
            elif d["gel"]:
                nu(st, "slider", "Resistance factor in thief layers", "gel_rrf", 1.5, 30, .5)
            else:
                st.caption("Sea water, no additives.")
        if me != "water":
            sl(st, "Starts after, months", "delay", 0, 180, 3)
        if me in ("polymer", "surfactant", "sp", "asp", "hotwater"):
            sl(st, "Slug length, months", "slug", 3, 360, 3)
        if me in ("polymer", "sp", "asp") or d["wag_water"] == "polymer":
            nu(st, "slider", "Polymer, kg/m³", "c_poly", .1, 4, .1)
        if me in ("surfactant", "sp", "asp", "fawag"):
            nu(st, "slider", "Surfactant, kg/m³", "c_surf", .2, 15, .1)
        if me == "asp":
            nu(st, "slider", "Alkali, kg/m³", "c_alk", 1, 25, .5)
        if me in ("sp", "asp"):
            sl(st, "Polymer drive after the slug, months", "chase", 0, 120, 3)
        if me == "hotwater":
            nu(st, "slider", "Water temperature, °C", "t_inj", 50, 200, 5)
        if me == "solvent":
            o = ["co2", "n2", "ch4"]; d["solvent"] = st.selectbox("Injected gas", o, o.index(d["solvent"]), format_func=lambda q: FL.SOLVENTS[q]["en"], key=kk("solv"))
        if me in ("wag", "swag", "fawag"):
            o = ["co2", "hc", "n2", "ch4"]; d["wag_gas"] = st.selectbox("Injected gas", o, o.index(d["wag_gas"]), format_func=lambda q: "Hydrocarbon gas" if q == "hc" else FL.SOLVENTS[q]["en"], key=kk("wg"))
            nu(st, "slider", "Water : gas ratio (reservoir volumes)", "wag_ratio", .2, 6, .1)
            if me != "swag":
                sl(st, "Full water + gas cycle, months", "wag_cycle", 2, 48, 1)
            nu(st, "slider", "Taper: yearly growth of the ratio", "taper", 0, .8, .05)
            o = ["water", "lowsal", "polymer"]; d["wag_water"] = st.selectbox("Water in the cycle", o, o.index(d["wag_water"]), format_func=lambda q: {"water": "Sea water", "lowsal": "Low-salinity water", "polymer": "Polymer solution"}[q], key=kk("ww"))
        if me == "lowsal" or (d["wag_water"] == "lowsal" and me in ("wag", "swag", "fawag")):
            nu(st, "slider", "Salinity of the injected water, g/l", "salt", .2, 12, .1)
        if me in ("gas", "solvent", "wag", "swag", "fawag"):
            sl(st, "Gas supply lasts, months (0 = to the end)", "gas_stop", 0, 480, 6)
            nu(st, "slider", "Producers are choked above a GOR of, m³/m³", "gor_limit", 100, 5000, 50)
    with x2:
        st.markdown("**Rates and limits**")
        if d["pattern"] != "none":
            nu(st, "slider", "Voidage replacement ratio", "vrr", 0, 2, .05); nu(st, "number_input", "Highest rate per injector (reservoir volume), m³/d", "max_inj", 10, 20000, 10)
        nu(st, "slider", "Liquid rate relative to the end of history", "liq_factor", .2, 3, .05); nu(st, "slider", "Shut a well above water cut (fraction)", "wct_limit", .7, 1, .005, format="%.3f"); nu(st, "number_input", "Shut a well below oil rate, m³/d", "qo_min", 0, 200, .5)
    with x3:
        st.markdown("**Wells in the prediction**")
        o = list(PAT); pat = st.selectbox("Pattern", o, o.index(d["pattern"]), format_func=PAT.get, key=kk("pat"), disabled=d["key"] == "depletion")
        d["pattern"] = pat
        if pat in LATTICES:
            nu(st, "slider", "Well spacing, m", "spacing", 120, 1500, 10)
        a, b = st.columns(2)
        d["infill"] = a.number_input("Infill producers", 0, 30, d["infill"], key=kk("inf")); d["infill_inj"] = b.number_input("Infill injectors", 0, 30, d["infill_inj"], key=kk("inj"), disabled=d["key"] == "depletion")
        d["horizontal"] = st.checkbox("Horizontal infill producers", d["horizontal"], key=kk("hor"))
        if d["infill"] or pat in LATTICES:
            nu(st, "number_input", "Liquid rate of a new producer, m³/d", "q_new", 1, 5000, 5)
        if d["key"] != "depletion":
            d["smart"] = st.checkbox("Zonal (smart) control", d["smart"], key=kk("sm")); d["gel"] = st.checkbox("Gel treatment of thief layers", d["gel"], key=kk("gl"))
        if not any(z["type"][0] == "I" for z in run_spec()["wells"]) and pat in ("existing", "peripheral") and not d["infill_inj"] and d["key"] != "depletion":
            st.warning("The history has no injectors. Choose a pattern or add infill injectors.")
    x = st.columns([1.6, 1, 1, 1], vertical_alignment="bottom")
    nm = x[0].text_input("Scenario name", d["name_en"], key=kk("nm")).strip()
    if nm and nm != d["name_en"] and nm not in [z["name_en"] for z in L]:
        d["name"] = d["name_en"] = nm
    if button("Add a variant", f"v_{w}", x[1], width="stretch", help="A copy whose parameters you can change, to compare it with this one"):
        n = 1 + max([z.get("variant", 0) for z in L if z["key"] == d["key"]]); z = copy.deepcopy(d); z["variant"] = n; z["name"] = z["name_en"] = f"{J.SCENARIOS[d['key']][0]} · variant {n}"
        L.append(z); refresh(); st.rerun()
    if button("Default values", f"r_{w}", x[2], width="stretch"):
        z = J.scenario(S.pj, d["key"]); z.update(name=d["name"], name_en=d["name_en"], variant=d.get("variant", 0)); d.clear(); d.update(z); refresh(); st.rerun()
    if d.get("variant") and button("Remove", f"x_{w}", x[3], width="stretch"):
        L.remove(d); refresh(); st.rerun()


# ================================================================== 7 results
def together(short=False):
    """History and prediction on one time axis."""
    k = J.key_of(S.ps); R = U.runs(k); rh = hist()
    if rh is None:
        st.info("Run the history first."); return
    if not short:
        st.markdown("")
    names = list(R)
    x = st.columns([2.2, 1.6], vertical_alignment="bottom")
    sel = x[0].multiselect("Scenarios", names, names[:7], max_selections=8, key=f"tg_s{short}_{J.digest(names)}")
    with x[1]:
        a, b, c = st.columns(3)
        h = a.toggle("History", True, key=f"tg_h{short}"); o = b.toggle("Observed", True, key=f"tg_o{short}"); pr = c.toggle("Prediction", True, key=f"tg_p{short}")
    V_ = ["qo", "ql", "qw", "qg", "wct", "gor", "pavg", "wi", "gi", "cumo", "rf"]
    nm = lambda v: {"gi": "Gas injection rate", "rf": "Oil recovery"}.get(v) or J.VARS[v][0]
    lb = lambda v: {"gi": "Gas injection rate, 10³ m³/d", "rf": "Oil recovery, %"}.get(v) or lab(v)
    vs = st.pills("Variables", V_, default=["qo", "wct", "pavg", "rf"] if short else ["qo", "ql", "wct", "gor", "pavg", "rf"], selection_mode="multi", format_func=nm, key=f"tg_v{short}") or ["qo"]
    vs = [v for v in V_ if v in vs]
    D = days(rh.t); te = D[-1]; mh = hist("history_hm.npz")
    cols = 1 if len(vs) == 1 else 2; n = int(np.ceil(len(vs) / cols))
    fig = make_subplots(rows=n, cols=cols, subplot_titles=[lb(v) for v in vs] if len(vs) > 1 else None, vertical_spacing=.3 / n / 1.7 if n > 1 else 0, horizontal_spacing=.07, shared_xaxes=True)
    alln = list(R)
    for q, v in enumerate(vs):
        kw = dict(row=q // cols + 1, col=q % cols + 1)
        y = J.field_series(rh, v)
        if h:
            fig.add_trace(V.line(D, y, "History run", V.C("liq"), 2.4, showlegend=q == 0, legendgroup="h", hovertemplate="%{y:.4g}"), **kw)
            if mh is not None and any(R[s_].meta.get("model") == "hm" for s_ in sel):
                fig.add_trace(V.line(D, J.field_series(mh, v), "Matched model", V.C("ref"), 1.8, "dash", showlegend=q == 0, legendgroup="hm", hovertemplate="%{y:.4g}"), **kw)
            if o and v in J.FIELD_VARS and S.pj["obs"][v]["show"]:
                _obs_sub(fig, D, points(rh, v), S.pj["obs"][v], q == 0, kw, .75 if len(vs) > 1 else 1)
        if pr:
            for s_ in sel:
                r = R[s_]; z = J.field_series(r, v); X = days(r.t)
                if h and r.meta.get("model") != "hm":           # joins the history line
                    X, z = [D[-1]] + X, np.r_[y[-1], z]
                fig.add_trace(V.line(X, z, s_, V.C("cat")[alln.index(s_) % 8], 2.2, None if alln.index(s_) < 8 else "dot", showlegend=q == 0, legendgroup=s_, hovertemplate="%{y:.4g}"), **kw)
        if h and pr:
            V.vline(fig, te, "prediction" if q < cols else None, **kw)
        fig.update_yaxes(rangemode="normal" if v == "pavg" else "tozero", **kw)
    V.layout(fig, lb(vs[0]) if len(vs) == 1 else None, 560 if len(vs) == 1 else 300 * n + 90)
    if len(sel) > 4:
        fig.update_layout(margin_t=fig.layout.margin.t + 26)
    plot(fig, f"tg_f{short}")
    if sel:
        rows = []
        for s_ in sel:
            r = R[s_]
            rows.append({"Scenario": s_, "Oil in the prediction, 10⁶ m³": round((r.cum["qo"][-1] - r.meta["cum0"]["qo"]) / 1e6, 3), "Final recovery, %": round(100 * r.rf[-1], 2), "Oil rate at the end, m³/d": round(r.f("qo")[-1], 1),
                         "Water cut at the end, %": round(100 * r.wct[-1], 1), "Pressure at the end, bar": round(r.pavg[-1], 1), "Water injected, 10⁶ m³": round((r.cum["wi"][-1] - r.meta["cum0"]["wi"]) / 1e6, 2), "New wells": r.meta["n_new"], "Ends": f"{days(r.t[-1:])[0]:%Y-%m}"})
        table(pd.DataFrame(rows).sort_values("Final recovery, %", ascending=False))
    return fig


def results():
    from . import forecast_pages as B
    title("Results and comparison", "History and prediction together, ranking of the tested methods, economics")
    if status() == "none":
        st.info("Run the history first."); return
    if not U.runs(J.key_of(S.ps)):
        st.info("No prediction has been run yet. The history is shown alone."); together(); return
    B.compare(first=("History + prediction", together), headless=True)
    delete_runs()


def delete_runs():
    R = store.list_runs(J.key_of(S.ps))
    names = {}
    for f, fn in R.items():
        names[_run_strategy(fn, os.path.getmtime(fn))["name_en"]] = fn
    with st.expander("Remove runs from the comparison"):
        x = st.columns([3, 1], vertical_alignment="bottom")
        z = x[0].multiselect("Runs", list(names), key=f"dr_{len(names)}")
        if button("Remove", "dr_b", x[1], disabled=not z, width="stretch"):
            for n in z:
                os.remove(names[n])
            st.rerun()

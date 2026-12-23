"""
plots.py - all figures of the application (Plotly).

Two themes: "dark" for the screen and "print" (white background, light-surface colour steps) for the thesis.
Colour meaning is fixed: oil green, water blue, gas red, solvent violet, pressure amber; producers green, injectors cyan.
Observations are always hollow points, simulations are lines. Different units never share one axis.
"""
from __future__ import annotations

import threading
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.spatial import cKDTree

from .i18n import T

_S = threading.local()          # per browser tab: every session runs in its own thread
FONT = "Inter, 'Segoe UI', system-ui, sans-serif"
_C = {
    "dark": dict(bg="rgba(0,0,0,0)", solid="#0a0f1e", text="#e8ecf6", muted="#98a2bb", grid="rgba(160,175,210,0.10)", axis="rgba(160,175,210,0.35)",
                 oil="#1fbf4a", water="#3b93f0", gas="#ef5a5b", solv="#9887ef", liq="#c9d1e6", pres="#f2a93b", prod="#1fbf4a", inj="#22d3ee",
                 obs="#f5f7ff", ref="#fbd36b", accent="#7c9cff", band="124,156,255", prior="152,162,187",
                 cat=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"], good="#0aac23", bad="#dc3c3d",
                 hover="#141c34", hoverb="#2b3760", scene="#1c2747", fault="#ff9f6b"),
    "print": dict(bg="#ffffff", solid="#ffffff", text="#16181d", muted="#555b66", grid="rgba(40,50,70,0.10)", axis="rgba(40,50,70,0.55)",
                  oil="#008a17", water="#257de0", gas="#d23a3b", solv="#6a4ce2", liq="#444a55", pres="#c77800", prod="#008a17", inj="#0891b2",
                  obs="#16181d", ref="#16181d", accent="#3b5bdb", band="59,91,219", prior="110,118,135",
                  cat=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"], good="#008a17", bad="#c92a2a",
                  hover="#ffffff", hoverb="#aab2c0", scene="#dfe3ea", fault="#b4450f"),
}
RAMPS = {
    "p": [[0, "#2c115f"], [.2, "#5b1e83"], [.4, "#8c2981"], [.6, "#c43c75"], [.8, "#f1605d"], [.9, "#fe9f6d"], [1, "#fde3a7"]],
    "sw": [[0, "#1a2a4a"], [.25, "#174a8c"], [.5, "#1f6fd0"], [.75, "#58a3f2"], [1, "#cfe6ff"]],
    "so": [[0, "#13301c"], [.25, "#0d5c25"], [.5, "#11902f"], [.75, "#3fcf62"], [1, "#d4f7dc"]],
    "sg": [[0, "#2a1418"], [.25, "#6e1a22"], [.5, "#b92f33"], [.75, "#f0716f"], [1, "#ffd9d6"]],
    "k": [[0, "#1d2b52"], [.25, "#33507a"], [.5, "#6a7a83"], [.75, "#b8a463"], [1, "#fde06b"]],
    "poro": [[0, "#0e2b33"], [.25, "#0f5560"], [.5, "#11878f"], [.75, "#4cc3c0"], [1, "#cff5ef"]],
    "ss": [[0, "#241a46"], [.33, "#4b3a9a"], [.66, "#8a78e8"], [1, "#e3ddff"]],
    "depth": [[0, "#fff1d6"], [.25, "#e8b77a"], [.5, "#a86f57"], [.75, "#5b4668"], [1, "#22264f"]],
    "tof": [[0, "#fde3a7"], [.3, "#f1605d"], [.6, "#8c2981"], [1, "#241a46"]],
    "T": [[0, "#241a2e"], [.35, "#7a1f3d"], [.65, "#e0572a"], [1, "#ffe08a"]],
    "div": [[0, "#e76624"], [.25, "#a3664a"], [.5, "#8a909c"], [.75, "#4f80b8"], [1, "#338ced"]],
}
PROPS = {   # key: (az, en, unit, ramp)
    "p": ("Pressure", "Pressure", "bar", "p"), "sw": ("Water saturation", "Water saturation", "–", "sw"),
    "so": ("Oil saturation", "Oil saturation", "–", "so"), "sg": ("Gas saturation", "Gas saturation", "–", "sg"),
    "ss": ("Solvent saturation", "Solvent saturation", "–", "ss"), "k": ("Permeability kx", "Permeability kx", "mD", "k"),
    "poro": ("Porosity", "Porosity", "–", "poro"), "ntg": ("Effektivlik (NTG)", "Net-to-gross", "–", "poro"),
    "depth": ("Depth", "Depth", "m", "depth"), "layer": ("Lay", "Layer", "–", "depth"), "cp": ("Polymer", "Polymer", "kg/m³", "ss"),
    "cs": ("Surfactant", "Surfactant", "kg/m³", "ss"), "sal": ("Salinity", "Salinity", "g/l", "sw"), "T": ("Temperatur", "°C", "°C", "T"),
    "trac": ("Injected-water fraction", "Injected-water fraction", "–", "sw"), "tof": ("Time of flight", "Time of flight", "il", "tof"),
    "tern": ("Ternary saturation", "Ternary saturation", "–", "so"),
    "mob": ("Mobile oil thickness", "Mobile oil thickness", "m", "so"),
}


TERN = np.array([[31, 191, 74], [47, 122, 240], [239, 74, 70]], float)      # oil, water, gas corners


def ternary(so, sw, sg):
    """Colours of a three-phase mixture, n x 3 (0-255): green = oil, blue = water, red = gas."""
    w = np.clip(np.stack([so, sw, sg], -1).astype(float), 0, 1)
    w = w / np.maximum(w.sum(-1, keepdims=True), 1e-9)
    return np.clip(w @ TERN, 0, 255)


def _png(rgb, mask):
    """PIL image with transparent pixels where `mask` is true."""
    from PIL import Image
    a = np.zeros((*rgb.shape[:2], 4), np.uint8)
    a[..., :3] = np.nan_to_num(rgb).astype(np.uint8)
    a[..., 3] = np.where(mask, 0, 255)
    return Image.fromarray(a)


_LEG = {}


def _legend_png(n=220):
    """Triangle with the mixture colours."""
    if n not in _LEG:
        y, x = np.mgrid[0:n, 0:n] / (n - 1.0)
        g = 1 - y                                   # gas at the top, water left, oil right
        o = x - 0.5 * g
        w = 1 - g - o
        _LEG[n] = _png(ternary(np.clip(o, 0, 1), np.clip(w, 0, 1), np.clip(g, 0, 1)), (o < 0) | (w < 0))
    return _LEG[n]


def tern_legend(fig, x=0.985, y=0.95, size=0.13, height=640, width=1100):
    """Triangular colour key in the corner of a figure (paper coordinates)."""
    h = size * width / height * 0.9
    fig.add_layout_image(source=_legend_png(), xref="paper", yref="paper", x=x - size, y=y, sizex=size, sizey=h, xanchor="left", yanchor="top", sizing="stretch", layer="above")
    for t, u, v, xa, ya in (("Gas", x - size / 2, y, "center", "bottom"), ("Water", x - size, y - h, "center", "top"), ("Oil", x, y - h, "center", "top")):
        fig.add_annotation(xref="paper", yref="paper", x=u, y=v, text=t, showarrow=False, xanchor=xa, yanchor=ya, font=dict(size=12, color=C("text"), family=FONT))
    return fig


def set_theme(t):
    _S.theme = t


def theme():
    return getattr(_S, "theme", "dark")


def C(k):
    return _C[theme()][k]


def pname(k):
    p = PROPS[k]
    return p[1]


def rgba(h, a):
    h = h.lstrip("#")
    return f"rgba({int(h[:2],16)},{int(h[2:4],16)},{int(h[4:],16)},{a})"


def layout(fig, title=None, height=400, legend=True, hover="x unified", margin=None, legend_y=None):
    ann = bool(fig.layout.annotations)
    top = (54 if title else 26) + (26 if legend else 0) + (16 if ann else 0)
    fig.update_layout(template="plotly_dark" if theme() == "dark" else "plotly_white", paper_bgcolor=C("bg"), plot_bgcolor=C("bg"),
                      font=dict(family=FONT, size=13, color=C("text")), height=height, hovermode=hover, colorway=C("cat"),
                      title=dict(text=f"<b>{title}</b>" if title else None, x=0, xanchor="left", yref="container", y=1, yanchor="top",
                                 pad=dict(t=12, l=6), font=dict(size=15.5, color=C("text"))),
                      margin=margin or dict(l=62, r=20, t=top, b=48), showlegend=legend,
                      hoverlabel=dict(bgcolor=C("hover"), bordercolor=C("hoverb"), font=dict(family=FONT, color=C("text"), size=12)),
                      legend=dict(orientation="h", yref="container", yanchor="top", y=legend_y or (1 - (34 if title else 6) / height), x=0, xanchor="left",
                                  bgcolor="rgba(0,0,0,0)", font=dict(size=12, color=C("muted"))))
    fig.update_xaxes(gridcolor=C("grid"), zeroline=False, linecolor=C("axis"), ticks="outside", ticklen=4, tickcolor=C("axis"),
                     tickfont=dict(color=C("muted")), title_font=dict(color=C("muted"), size=12.5), showline=True)
    fig.update_yaxes(gridcolor=C("grid"), zeroline=False, linecolor=C("axis"), ticks="outside", ticklen=4, tickcolor=C("axis"),
                     tickfont=dict(color=C("muted")), title_font=dict(color=C("muted"), size=12.5), showline=theme() == "print")
    for a in fig.layout.annotations:
        if a.font.size is None or a.font.size == 16:
            a.font = dict(size=13, color=C("text"), family=FONT)
    return fig


def line(x, y, name, color, width=2, dash=None, **kw):
    return go.Scatter(x=x, y=y, name=name, mode="lines", line=dict(color=color, width=width, dash=dash), **kw)


def dots(x, y, name, color=None, size=6, **kw):
    c = color or C("obs")
    return go.Scatter(x=x, y=y, name=name, mode="markers", marker=dict(size=size, color=rgba(c, 0.18) if c.startswith("#") else c,
                                                                      line=dict(color=c, width=1.3)), **kw)


def band(x, lo, hi, color, a=0.2, name=None, **kw):
    x = list(x)
    return go.Scatter(x=x + x[::-1], y=list(hi) + list(lo)[::-1], fill="toself", fillcolor=f"rgba({color},{a})", line=dict(width=0),
                      hoverinfo="skip", name=name or "", showlegend=name is not None, **kw)


def vline(fig, x, text=None, color=None, row=None, col=None, yref="paper"):
    kw = dict(row=row, col=col) if row else {}
    fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, xref="x", yref="y domain" if row else "paper",
                  line=dict(color=color or C("muted"), width=1.2, dash="dot"), **kw)
    if text:
        fig.add_annotation(x=x, y=1, xref="x", yref="y domain" if row else "paper", text=text, showarrow=False, xanchor="left", yanchor="top",
                           xshift=5, font=dict(size=11, color=C("muted")), **kw)


# ================================================================== geometry
_FACES = [((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1), (-1, 0, 0)), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1), (1, 0, 0)),
          ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1), (0, -1, 0)), ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1), (0, 1, 0)),
          ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, -1)), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1), (0, 0, 1))]


def surface_quads(g, vis):
    """Corner coordinates and owner cell of every visible face of the cell set `vis` (nx,ny,nz bool)."""
    pad = np.pad(vis, 1)
    Q, O = [], []
    fx = {nd for f, nd in g.fault_lines if f.axis == "x"}
    fy = {nd for f, nd in g.fault_lines if f.axis == "y"}
    for (a, b, c, d, n) in _FACES:
        nb = pad[1 + n[0]:pad.shape[0] - 1 + n[0], 1 + n[1]:pad.shape[1] - 1 + n[1], 1 + n[2]:pad.shape[2] - 1 + n[2]]
        show = vis & ~nb
        if n[0]:                      # faces on fault planes stay visible because the layers are offset
            for nd in fx:
                i = nd if n[0] < 0 else nd - 1
                show[i] |= vis[i]
        if n[1]:
            for nd in fy:
                j = nd if n[1] < 0 else nd - 1
                show[:, j] |= vis[:, j]
        i, j, k = np.nonzero(show)
        if not len(i):
            continue
        P_ = [np.stack([g.cx[i, j, u, v], g.cy[i, j, u, v], g.zc[i, j, k + w, u, v]], -1) for (u, v, w) in (a, b, c, d)]
        Q.append(np.stack(P_, 1)); O.append(g.idx[i, j, k])
    if not Q:
        return np.zeros((0, 4, 3)), np.zeros(0, int)
    return np.concatenate(Q), np.concatenate(O)


def cell_mesh(g, val, vis, prop, cmin=None, cmax=None, log=False, edges=True, opacity=1.0, scale=None, ctitle=None, showscale=True):
    Q, own = surface_quads(g, vis)
    rgb = val if np.ndim(val) == 2 else None
    if rgb is not None:
        val, showscale = np.zeros(len(val)), False
    v = np.log10(np.maximum(val, 1e-3)) if log else val
    n = len(Q)
    X = Q.reshape(-1, 3)
    b = 4 * np.arange(n)
    I_ = np.concatenate([b, b]); J = np.concatenate([b + 1, b + 2]); K = np.concatenate([b + 2, b + 3])
    lab, en, unit, ramp = PROPS[prop]
    cb = dict(title=dict(text=(ctitle or f"{en}<br>{unit if unit != '–' else ''}"), font=dict(size=12, color=C("muted"))), thickness=12, len=0.62,
              x=1.0, tickfont=dict(color=C("muted"), size=11), outlinewidth=0)
    if log:
        tv = np.array([0.1, 1, 3, 10, 30, 100, 300, 1000, 3000])
        cb.update(tickvals=np.log10(tv), ticktext=[f"{t:g}" for t in tv])
    out = [go.Mesh3d(x=X[:, 0], y=X[:, 1], z=X[:, 2], i=I_, j=J, k=K, intensity=np.tile(v[own], 2), intensitymode="cell",
                     colorscale=scale or RAMPS[ramp], cmin=cmin, cmax=cmax, flatshading=True, opacity=opacity, showscale=showscale, colorbar=cb,
                     lighting=dict(ambient=0.74, diffuse=0.55, specular=0.06, roughness=0.9, fresnel=0.04),
                     lightposition=dict(x=-4e4, y=-5e4, z=-9e4), hoverinfo="skip", name=en)]
    if rgb is not None:
        t = out[0]
        t.intensity = t.intensitymode = t.colorscale = t.cmin = t.cmax = t.colorbar = None
        t.vertexcolor = np.repeat([f"rgb({a},{b},{c})" for a, b, c in rgb[own].astype(int)], 4)
        t.lighting = dict(ambient=0.88, diffuse=0.4, specular=0.04, roughness=0.9, fresnel=0.02)
    if edges and n < 26000:
        E = np.full((n * 6, 3), np.nan)
        for q in range(5):
            E[q::6] = Q[:, q % 4]
        out.append(go.Scatter3d(x=E[:, 0], y=E[:, 1], z=E[:, 2] - 0.15, mode="lines", hoverinfo="skip", showlegend=False,
                                line=dict(color="rgba(5,8,18,0.42)" if theme() == "dark" else "rgba(20,25,40,0.35)", width=1)))
    return out


def scene(fig, g, zx=7.0, height=640, title=None, camera=None):
    z0, z1 = float(g.zc[g.active.any(2)][:, 0].min()), float(g.depth[g.active].max())
    Lx, Ly = g.X.max() - g.X.min(), g.Y.max() - g.Y.min()
    ax = dict(backgroundcolor="rgba(0,0,0,0)", gridcolor=C("scene"), zerolinecolor=C("scene"), color=C("muted"), title_font=dict(size=12),
              tickfont=dict(size=10.5), showspikes=False)
    fig.update_layout(paper_bgcolor=C("bg"), height=height, margin=dict(l=0, r=0, t=44 if title else 6, b=0), font=dict(family=FONT, color=C("text")),
                      title=dict(text=f"<b>{title}</b>" if title else None, x=0.0, pad=dict(l=6, t=6), font=dict(size=15.5), y=0.99, yanchor="top"),
                      legend=dict(orientation="h", y=0.0, x=0.0, bgcolor="rgba(0,0,0,0)", font=dict(color=C("muted"), size=12)),
                      hoverlabel=dict(bgcolor=C("hover"), bordercolor=C("hoverb"), font=dict(family=FONT, color=C("text"))),
                      uirevision="scene",
                      scene=dict(xaxis=dict(ax, title="X, m"), yaxis=dict(ax, title="Y, m"),
                                 zaxis=dict(ax, title="Depth, m", range=[z1 + 12, z0 - 60]),
                                 aspectmode="manual", aspectratio=dict(x=1.9, y=1.9 * Ly / Lx, z=1.9 * (z1 - z0 + 72) / Lx * zx),
                                 camera=camera or dict(eye=dict(x=-0.93, y=-1.71, z=1.0), center=dict(x=0.02, y=0.0, z=-0.27))))
    return fig


def wells3d(g, wells, roles=None, labels=True):
    """wells: list of dict(name, i, j, kind, cells, dir) or WellDef."""
    out = []
    zt = float(g.zc[g.active.any(2)][:, 0].min()) - 42
    for kind, col, nm in ((1, C("prod"), "Producers"), (-1, C("inj"), "Injectors"),
                          (0, C("muted"), "Shut wells")):
        L, P_, txt = [], [], []
        for w in wells:
            d = w if isinstance(w, dict) else dict(name=w.name, i=w.ij[0], j=w.ij[1], kind=w.kind, cells=w.cells, dir=w.direction)
            if d["kind"] != kind or not d["cells"]:
                continue
            c0 = d["cells"][0]
            x, y = g.xc[c0[0], c0[1]], g.yc[c0[0], c0[1]]
            L += [(x, y, zt)] + [(g.xc[a, b], g.yc[a, b], g.depth[a, b, k]) for a, b, k in d["cells"]] + [(np.nan,) * 3]
            P_.append((x, y, zt)); txt.append(d["name"])
        if not P_:
            continue
        L, P_ = np.array(L), np.array(P_)
        out.append(go.Scatter3d(x=L[:, 0], y=L[:, 1], z=L[:, 2], mode="lines", line=dict(color=col, width=6), hoverinfo="skip", showlegend=False))
        out.append(go.Scatter3d(x=P_[:, 0], y=P_[:, 1], z=P_[:, 2], mode="markers+text" if labels else "markers", text=txt, textposition="top center",
                                textfont=dict(size=11, color=C("text")), marker=dict(size=5.5, color=col, symbol="circle" if kind == 1 else "diamond" if kind else "x",
                                                                                     line=dict(color=C("solid"), width=1)), name=nm, hovertext=txt, hoverinfo="text"))
    return out


def faults3d(g):
    out = []
    lo, hi = float(g.zc[g.active.any(2)][:, 0].min()) - 25, float(g.depth[g.active].max()) + 5
    for q, (f, nd) in enumerate(g.fault_lines):
        x, y = (g.X[nd], g.Y[nd]) if f.axis == "x" else (g.X[:, nd], g.Y[:, nd])
        t = np.linspace(0, 1, len(x))
        s = (t >= f.start - 1e-9) & (t <= f.end + 1e-9)
        x, y = x[s], y[s]
        out.append(go.Surface(x=np.stack([x, x]), y=np.stack([y, y]), z=np.stack([np.full(len(x), lo), np.full(len(x), hi)]), showscale=False, opacity=0.28,
                              surfacecolor=np.zeros((2, len(x))), colorscale=[[0, C("fault")], [1, C("fault")]], name=f.name, showlegend=q == 0,
                              legendgroup="f", hovertemplate=f"{f.name}: {'max throw'} {f.throw:.0f} m<extra></extra>"))
        if q == 0:
            out[-1].name = "Faults"
    return out


def contacts(spec):
    """Initial fluid contacts: (depth, colour, label, 3D opacity)."""
    c = [(spec.owc, C("water"), "OWC", 0.22)]
    if spec.goc > 0:
        c.append((spec.goc, C("gas"), "GOC", 0.16))
    return c


def reservoir3d(g, val, prop, wells=(), vis=None, log=False, cmin=None, cmax=None, zx=7.0, height=640, title=None, faults=True, edges=True, owc=False,
                labels=True, lines=None, opacity=1.0):
    vis = g.active if vis is None else (vis & g.active)
    fig = go.Figure()
    tern = np.ndim(val) == 2
    v = val[g.idx[vis]]
    if cmin is None and len(v) and not tern:
        q = np.log10(np.maximum(v, 1e-3)) if log else v
        cmin, cmax = float(np.nanpercentile(q, 1)), float(np.nanpercentile(q, 99))
        if cmax - cmin < 1e-9:
            cmax = cmin + 1e-3
    if vis.any():
        for t in cell_mesh(g, val, vis, prop, cmin, cmax, log, edges, opacity):
            fig.add_trace(t)
    if faults:
        for t in faults3d(g):
            fig.add_trace(t)
    if owc:
        s = g.spec
        for z, col, nm, op in contacts(s):
            fig.add_trace(go.Surface(x=[[g.X.min(), g.X.max()]] * 2, y=[[g.Y.min()] * 2, [g.Y.max()] * 2], z=[[z] * 2] * 2, opacity=op, showscale=False,
                                     colorscale=[[0, col], [1, col]], name=nm, showlegend=True, hovertemplate=f"{nm} {z:.0f} m<extra></extra>"))
    for t in wells3d(g, wells, labels=labels):
        fig.add_trace(t)
    scene(fig, g, zx, height, title)
    return tern_legend(fig, height=height) if tern else fig


def streamlines3d(g, lines, wells, height=640, title=None, zx=7.0, tmax=None):
    fig = go.Figure()
    allt = np.concatenate([t for _, t in lines]) / 365.25 if lines else np.array([1.0])
    tmax = tmax or float(np.percentile(allt, 90))
    X, V = [], []
    for p, t in lines:
        X.append(p); X.append(np.full((1, 3), np.nan))
        V.append(np.minimum(t / 365.25, tmax)); V.append([0])
    if X:
        X, V = np.concatenate(X), np.concatenate(V)
        fig.add_trace(go.Scatter3d(x=X[:, 0], y=X[:, 1], z=X[:, 2], mode="lines", showlegend=False, hoverinfo="skip",
                                   line=dict(width=3, color=V, colorscale=RAMPS["tof"], cmin=0, cmax=tmax,
                                             colorbar=dict(title=dict(text="Time of flight,<br>years", font=dict(size=12)), thickness=12, len=0.6))))
    m = g.active.any(2)
    z = np.where(m, g.depth[:, :, 0], np.nan)
    fig.add_trace(go.Surface(x=g.xc, y=g.yc, z=z, opacity=0.16, showscale=False, colorscale=[[0, C("muted")], [1, C("muted")]], hoverinfo="skip"))
    for t in faults3d(g) + wells3d(g, wells):
        fig.add_trace(t)
    return scene(fig, g, zx, height, title)


# ------------------------------------------------------------------ maps and sections
_RAST = {}


def _raster(g, n=26):
    k = id(g)
    if k not in _RAST:
        x = np.arange(g.X.min(), g.X.max(), n); y = np.arange(g.Y.min(), g.Y.max(), n)
        xx, yy = np.meshgrid(x, y)
        d, q = cKDTree(np.c_[g.xc.ravel(), g.yc.ravel()]).query(np.c_[xx.ravel(), yy.ravel()])
        _RAST.clear()
        _RAST[k] = (x, y, q.reshape(xx.shape), (d > g.spec.dx * 0.85).reshape(xx.shape))
    return _RAST[k]


def map2d(g, v2, prop, wells=(), log=False, cmin=None, cmax=None, height=420, title=None, contours=True, scale=None, zmid=None, unit=None, labels=True,
          showscale=True):
    """v2: (nx, ny) with nan where inactive."""
    x, y, q, out = _raster(g)
    rgb = None
    if np.ndim(v2) == 3:                    # ternary colours: (nx, ny, 3)
        rgb = v2.reshape(-1, 3)[q]
        out = out | np.isnan(rgb[..., 0])
        v2, showscale, cmin, cmax = np.zeros(v2.shape[:2]), False, 0, 1
    v = np.where(out, np.nan, v2.ravel()[q])
    if log:
        v = np.log10(np.maximum(v, 1e-3))
    az, en, un, ramp = PROPS[prop]
    cb = dict(thickness=11, outlinewidth=0, title=dict(text=unit or (un if un != "–" else ""), font=dict(size=11, color=C("muted"))), tickfont=dict(size=10.5, color=C("muted")))
    if log:
        tv = np.array([1, 3, 10, 30, 100, 300, 1000, 3000]); cb.update(tickvals=np.log10(tv), ticktext=[f"{t:g}" for t in tv])
    fig = go.Figure(go.Heatmap(x=x, y=y, z=v, colorscale=scale or RAMPS[ramp], zmin=cmin, zmax=cmax, zmid=zmid, colorbar=cb, showscale=showscale,
                               customdata=10 ** v if log else v, hovertemplate="X %{x:.0f} m, Y %{y:.0f} m<br>" + en + ": %{customdata:.3g}<extra></extra>"))
    if rgb is not None:
        fig.data[0].update(opacity=0, customdata=None, hovertemplate="X %{x:.0f} m, Y %{y:.0f} m<extra></extra>")
        fig.add_layout_image(source=_png(rgb[::-1], out[::-1]), xref="x", yref="y", x=x[0], y=y[-1], sizex=x[-1] - x[0], sizey=y[-1] - y[0], xanchor="left", yanchor="top",
                             sizing="stretch", layer="below")
    if contours:
        d = np.where(g.active.any(2), g.depth[:, :, 0], np.nan)
        z = np.where(out, np.nan, d.ravel()[q])
        fig.add_trace(go.Contour(x=x, y=y, z=z, contours=dict(coloring="none", size=20, start=float(np.floor(np.nanmin(z) / 20) * 20), end=float(np.nanmax(z))),
                                 line=dict(color="rgba(255,255,255,0.28)", width=0.8), hoverinfo="skip", showscale=False, showlegend=False))
        fig.add_trace(go.Contour(x=x, y=y, z=z, contours=dict(coloring="none", start=g.spec.owc, end=g.spec.owc, size=1), line=dict(color="#7fd4ff", width=1.8, dash="dash"),
                                 hoverinfo="skip", showscale=False, showlegend=False))
    _faults2d(fig, g)
    wells2d(fig, g, wells, labels)
    layout(fig, title, height, legend=False, hover="closest", margin=dict(l=66, r=64, t=44 if title else 12, b=42, autoexpand=False))
    fig.update_xaxes(title="X, m", showgrid=False, constrain="domain")
    fig.update_yaxes(title="Y, m", showgrid=False, scaleanchor="x", scaleratio=1, constrain="domain")
    return fig


def _faults2d(fig, g):
    for f, nd in g.fault_lines:
        x, y = (g.X[nd], g.Y[nd]) if f.axis == "x" else (g.X[:, nd], g.Y[:, nd])
        t = np.linspace(0, 1, len(x)); s = (t >= f.start - 1e-9) & (t <= f.end + 1e-9)
        fig.add_trace(go.Scatter(x=x[s], y=y[s], mode="lines", line=dict(color="rgba(5,8,18,0.85)", width=5), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x[s], y=y[s], mode="lines", line=dict(color=_C["dark"]["fault"], width=2.4), hovertemplate=f"{f.name}<extra></extra>", showlegend=False))


def wells2d(fig, g, wells, labels=True):
    for kind, col, sym in ((1, _C["dark"]["prod"], "circle"), (-1, _C["dark"]["inj"], "triangle-down"), (0, "#aab2c0", "x")):
        X, Y, N, H = [], [], [], []
        for w in wells:
            d = w if isinstance(w, dict) else dict(name=w.name, i=w.ij[0], j=w.ij[1], kind=w.kind, cells=w.cells, dir=w.direction)
            if d["kind"] != kind:
                continue
            X.append(g.xc[d["i"], d["j"]]); Y.append(g.yc[d["i"], d["j"]]); N.append(d["name"])
            if d.get("dir", "z") != "z":
                H += [(g.xc[a, b], g.yc[a, b]) for a, b, _ in d["cells"]] + [(None, None)]
        if H:
            fig.add_trace(go.Scatter(x=[h[0] for h in H], y=[h[1] for h in H], mode="lines", line=dict(color=col, width=4), hoverinfo="skip", showlegend=False))
        if X:
            fig.add_trace(go.Scatter(x=X, y=Y, text=N, mode="markers+text" if labels else "markers", textposition="top center",
                                     textfont=dict(size=10, color="#ffffff", shadow="0px 0px 4px #000, 0px 0px 3px #000"),
                                     marker=dict(symbol=sym, size=11, color=col, line=dict(color="#05080f", width=1.6)), hovertemplate="%{text}<extra></extra>", showlegend=False))


def section(g, val, prop, axis="x", index=0, log=False, cmin=None, cmax=None, wells=(), height=380, title=None, scale=None):
    """Vertical section along a grid row; exact layer geometry with fault offsets."""
    n = g.nx if axis == "x" else g.ny
    zc = g.zc[:, index] if axis == "x" else g.zc[index, :]          # n, nz+1, 2, 2
    if axis == "x":
        a, b = zc[:, :, 0, :].mean(-1), zc[:, :, 1, :].mean(-1)
        X = g.X[:, index:index + 2].mean(1); act = g.active[:, index]; idx = g.idx[:, index]
    else:
        a, b = zc[:, :, :, 0].mean(-1), zc[:, :, :, 1].mean(-1)
        X = g.Y[index:index + 2, :].mean(0); act = g.active[index]; idx = g.idx[index]
    if not act.any():
        return layout(go.Figure(), title, height, legend=False)
    z0, z1 = min(a[act.any(1), 0].min(), b[act.any(1), 0].min()) - 8, g.spec.owc + 45
    zs = np.linspace(z0, z1, 330)
    sub = 7
    xs, img = [], []
    rgb = val if np.ndim(val) == 2 else None
    if rgb is not None:
        val = np.arange(len(rgb), dtype=float)
    v = np.log10(np.maximum(val, 1e-3)) if log else val
    for i in range(n):
        for s in (np.arange(sub) + .5) / sub:
            e = a[i] * (1 - s) + b[i] * s
            k = np.searchsorted(e, zs) - 1
            ok = (k >= 0) & (k < g.nz)
            c = np.where(ok, idx[i, np.clip(k, 0, g.nz - 1)], -1)
            img.append(np.where(c >= 0, v[np.maximum(c, 0)], np.nan)); xs.append(X[i] * (1 - s) + X[i + 1] * s)
    az, en, un, ramp = PROPS[prop]
    cb = dict(thickness=11, outlinewidth=0, tickfont=dict(size=10.5, color=C("muted")), title=dict(text=un if un != "–" else "", font=dict(size=11, color=C("muted"))))
    if log:
        tv = np.array([1, 3, 10, 30, 100, 300, 1000, 3000]); cb.update(tickvals=np.log10(tv), ticktext=[f"{t:g}" for t in tv])
    Z = np.array(img).T
    fig = go.Figure(go.Heatmap(x=xs, y=zs, z=Z, colorscale=scale or RAMPS[ramp], zmin=cmin, zmax=cmax, colorbar=cb, customdata=10 ** Z if log else Z,
                               hovertemplate="%{x:.0f} m, %{y:.0f} m<br>" + en + ": %{customdata:.3g}<extra></extra>"))
    if rgb is not None:
        m = np.isnan(Z)
        fig.data[0].update(z=np.where(m, np.nan, 0), opacity=0, showscale=False, customdata=None, hovertemplate="%{x:.0f} m, %{y:.0f} m<extra></extra>")
        xu = np.linspace(xs[0], xs[-1], len(xs)); q = np.clip(np.searchsorted(xs, xu), 0, len(xs) - 1)
        fig.add_layout_image(source=_png(rgb[np.where(m, 0, Z).astype(int)][:, q], m[:, q]), xref="x", yref="y", x=xs[0], y=zs[0], sizex=xs[-1] - xs[0], sizey=zs[-1] - zs[0],
                             xanchor="left", yanchor="top", sizing="stretch", layer="below")
    # layer boundaries, broken at faults
    for k in range(g.nz + 1):
        lx, lz = [], []
        for i in range(n):
            if act[i].any():
                lx += [X[i], X[i + 1]]; lz += [a[i, k], b[i, k]]
                if i + 1 < n and abs(b[i, k] - a[i + 1, k]) > 0.5:
                    lx.append(None); lz.append(None)
        fig.add_trace(go.Scatter(x=lx, y=lz, mode="lines", line=dict(color="rgba(5,8,18,0.45)", width=0.8), hoverinfo="skip", showlegend=False))
    for f, nd in g.fault_lines:
        if f.axis == axis:
            q = min(nd, n - 1)
            fig.add_trace(go.Scatter(x=[X[nd]] * 2, y=[min(a[q, 0], b[max(nd - 1, 0), 0]) - 5, z1], mode="lines", line=dict(color=C("fault"), width=2), showlegend=False,
                                     hovertemplate=f"{f.name}<extra></extra>"))
    for z, col, nm, _ in contacts(g.spec):
        fig.add_trace(go.Scatter(x=[min(xs), max(xs)], y=[z] * 2, mode="lines", line=dict(color=col, width=1.4, dash="dash"), hoverinfo="skip", showlegend=False))
        fig.add_annotation(x=0.995, xref="paper", y=z, text=nm, showarrow=False, yanchor="bottom", xanchor="right", font=dict(size=11, color=C("text")))
    for w in wells:
        d = w if isinstance(w, dict) else dict(name=w.name, i=w.ij[0], j=w.ij[1], kind=w.kind, cells=w.cells)
        o, along = (d["j"], d["i"]) if axis == "x" else (d["i"], d["j"])
        if abs(o - index) <= 1 and d["kind"] != 0:
            c = C("prod") if d["kind"] == 1 else C("inj")
            xw = 0.5 * (X[along] + X[along + 1])
            zb = max(g.depth[q[0], q[1], q[2]] for q in d["cells"])
            fig.add_trace(go.Scatter(x=[xw, xw], y=[z0, zb], mode="lines+text", text=[d["name"], ""], textposition="top center", textfont=dict(size=11, color=C("text")),
                                     line=dict(color=c, width=3.5), hoverinfo="skip", showlegend=False, cliponaxis=False))
    layout(fig, title, height, legend=False, hover="closest", margin=dict(l=62, r=8, t=62 if title else 26, b=42))
    fig.update_xaxes(title="X, m" if axis == "x" else "Y, m", showgrid=False)
    fig.update_yaxes(title="Depth, m", range=[z1, z0 - 2], showgrid=False)
    return fig


# ================================================================== time series
def field_panels(dates, series, obs=None, split=None, height=760, title=None):
    """series: list of (name, dict(qo,qw,wct,gor,pavg,wi), color, dash). obs: dict with the same keys."""
    P_ = [("qo", "Oil rate, m³/d"), ("wct", "Water cut, %"), ("qw", "Water rate, m³/d"),
          ("gor", "GOR, m³/m³"), ("wi", "Water injection, m³/d"), ("pavg", "Average pressure, bar")]
    fig = make_subplots(rows=3, cols=2, shared_xaxes=True, vertical_spacing=0.075, horizontal_spacing=0.075, subplot_titles=[p[1] for p in P_])
    for q, (k, _) in enumerate(P_):
        r, c = q // 2 + 1, q % 2 + 1
        if obs is not None and obs.get(k) is not None:
            fig.add_trace(dots(dates[0], obs[k], "Observed", size=5, legendgroup="o", showlegend=q == 0), r, c)
        for s, (nm, d, col, dash) in enumerate(series):
            if d.get(k) is not None:
                fig.add_trace(line(dates[min(s, len(dates) - 1)] if isinstance(dates, list) and len(dates) > 1 else dates[0], d[k], nm, col, 2.2, dash, legendgroup=nm, showlegend=q == 0,
                                   hovertemplate="%{y:.4g}"), r, c)
        if split is not None:
            vline(fig, split, None, row=r, col=c)
        fig.update_yaxes(rangemode="tozero" if k != "pavg" else "normal", row=r, col=c)
    return layout(fig, title, height)


def fan(dates, prior, post, obs, ylab, title, best=None, ref=None, split=None, height=330, legend=True):
    """Prior and posterior P10-P90 bands with observation points."""
    fig = go.Figure()
    f = lambda a, q: np.nanpercentile(np.where(np.isfinite(a), a, np.nan), q, 0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if prior is not None:
            fig.add_trace(band(dates, np.nan_to_num(f(prior, 10)), np.nan_to_num(f(prior, 90)), C("prior"), 0.20, "Prior P10–P90" if best is None else "Prior"))
        if post is not None:
            fig.add_trace(band(dates, np.nan_to_num(f(post, 10)), np.nan_to_num(f(post, 90)), C("band"), 0.42, "Matched P10–P90" if best is None else "Ensemble P10–P90"))
            if best is None:
                fig.add_trace(line(dates, f(post, 50), "P50", C("accent"), 2.2))
    if obs is not None:
        fig.add_trace(dots(dates, obs, "Observed", size=5 if np.isfinite(obs).sum() > 90 else 7))
    if best is not None:
        fig.add_trace(line(dates, best, "Model", C("cat")[1], 2))
    if ref is not None:
        fig.add_trace(line(dates, ref, "Reference", C("ref"), 1.8, "dash"))
    if split is not None:
        vline(fig, split, "blind test")
    layout(fig, title, height, legend=legend)
    if best is not None:
        fig.update_layout(legend=dict(entrywidth=0, itemwidth=30, font=dict(size=11.5)))
    fig.update_yaxes(title=ylab)
    return fig


def _trim(dates, b):
    """Dates and band from the first valid month on."""
    ok = np.isfinite(b[0]) & np.isfinite(b[1])
    q = int(np.argmax(ok))
    return list(dates)[q:], np.nan_to_num(b[0][q:]), np.nan_to_num(b[1][q:])


def small_multiples(dates, names, get, ylab, split=None, cols=4, height=None, ymax=None, title=None):
    """One panel per well. get(name) -> dict(prior=(lo,hi), post=(lo,hi), p50, best, obs)."""
    rows = int(np.ceil(len(names) / cols))
    fig = make_subplots(rows=rows, cols=cols, shared_xaxes=True, shared_yaxes=ymax is not None, subplot_titles=names, vertical_spacing=0.34 / max(rows, 2) / 1.6, horizontal_spacing=0.035)
    for q, n in enumerate(names):
        r, c = q // cols + 1, q % cols + 1
        d = get(n)
        if d.get("prior") is not None:
            fig.add_trace(band(*_trim(dates, d["prior"]), C("prior"), 0.18, "Prior P10–P90" if q == 0 else None, legendgroup="a"), r, c)
        if d.get("post") is not None:
            fig.add_trace(band(*_trim(dates, d["post"]), C("band"), 0.42, "Matched P10–P90" if q == 0 else None, legendgroup="b"), r, c)
        if d.get("best") is not None:
            fig.add_trace(line(dates, d["best"], "Selected model", C("cat")[1], 1.8, showlegend=q == 0, legendgroup="c"), r, c)
        if d.get("obs") is not None:
            fig.add_trace(dots(dates, d["obs"], "Observed", size=3.6, showlegend=q == 0, legendgroup="d"), r, c)
        if split is not None:
            vline(fig, split, None, row=r, col=c)
        if ymax:
            fig.update_yaxes(range=[0, ymax], row=r, col=c)
        elif d.get("tozero"):
            fig.update_yaxes(rangemode="tozero", row=r, col=c)
    layout(fig, title or ylab, height or 175 * rows + 110, hover="closest")
    fig.update_xaxes(tickformat="%Y", nticks=4)
    return fig


def lines(curves, xt, yt, title=None, height=400, hover="x unified", logx=False, logy=False, marks=None, legend=None):
    """curves: list of (name, x, y, color, dash) with optional 6th element width."""
    fig = go.Figure()
    for c in curves:
        fig.add_trace(line(c[1], c[2], c[0], c[3], c[5] if len(c) > 5 else 2.2, c[4], hovertemplate="%{y:.4g}"))
    for m in marks or []:
        fig.add_trace(dots(m[1], m[2], m[0], m[3] if len(m) > 3 else None, m[4] if len(m) > 4 else 7))
    layout(fig, title, height, hover=hover, legend=len(fig.data) > 1 if legend is None else legend)
    fig.update_xaxes(title=xt, type="log" if logx else None)
    fig.update_yaxes(title=yt, type="log" if logy else None)
    return fig


def hbar(names, vals, title=None, unit="", color=None, height=None, fmt=".2f", base=None, colors=None, err=None):
    """Horizontal ranking with values at the bar ends."""
    o = np.argsort(vals)
    nm, v = [names[i] for i in o], np.array([vals[i] for i in o], float)
    col = [colors[i] for i in o] if colors else color or C("accent")
    fig = go.Figure(go.Bar(x=v, y=nm, orientation="h", marker=dict(color=col, cornerradius=4), text=[f"{x:{fmt}}" for x in v], textposition="outside", cliponaxis=False,
                           textfont=dict(color=C("text"), size=12), hovertemplate="%{y}: %{x:.4g} " + unit + "<extra></extra>",
                           error_x=dict(type="data", symmetric=False, array=[err[1][i] for i in o], arrayminus=[err[0][i] for i in o], color=C("muted"), thickness=1.4, width=3) if err else None))
    layout(fig, title, height or 26 * len(nm) + 90, legend=False, hover="closest", margin=dict(l=10, r=56, t=48 if title else 16, b=42))
    fig.update_layout(bargap=0.28)
    fig.update_xaxes(title=unit, zeroline=True, zerolinecolor=C("axis"), zerolinewidth=1)
    fig.update_yaxes(automargin=True, showgrid=False, ticks="")
    if len(v) and np.nanmin(v) < 0:              # room for the value labels left of negative bars
        lo, hi = float(np.nanmin(v)), max(float(np.nanmax(v)), 0.0)
        fig.update_xaxes(range=[lo - 0.19 * (hi - lo), hi + 0.02 * (hi - lo)])
    if base is not None:
        fig.add_vline(x=base, line=dict(color=C("muted"), dash="dot", width=1.2))
    return fig


def heat(z, x, y, title=None, unit="", scale=None, height=360, fmt=".2f", zmin=None, zmax=None, zmid=None, text=True):
    z = np.asarray(z, float)
    fig = go.Figure(go.Heatmap(z=z, x=x, y=y, colorscale=scale or RAMPS["ss"], xgap=2, ygap=2, zmin=zmin, zmax=zmax, zmid=zmid, texttemplate="%{z:" + fmt + "}" if text else None,
                               textfont=dict(size=11), colorbar=dict(thickness=11, outlinewidth=0, title=dict(text=unit, font=dict(size=11))), hovertemplate="%{y} / %{x}: %{z:.3g}<extra></extra>"))
    layout(fig, title, height, legend=False, hover="closest")
    fig.update_xaxes(showgrid=False, ticks=""); fig.update_yaxes(showgrid=False, ticks="", autorange="reversed", automargin=True)
    return fig


def _label_positions(x, y, text, w=950, h=480):
    """Greedy label placement: every label goes where it hits no other label or point; crowded ones are left to the hover."""
    X, Y = np.asarray(x, float), np.asarray(y, float)
    px = (X - np.nanmin(X)) / max(np.ptp(X), 1e-12) * w * 0.9
    py = -(Y - np.nanmin(Y)) / max(np.ptp(Y), 1e-12) * h * 0.9
    boxes = [(a - 6, b - 6, a + 6, b + 6) for a, b in zip(px, py)]
    pos, keep = ["top center"] * len(X), [False] * len(X)
    for i in np.argsort(-Y):
        lw = 5.9 * len(text[i])
        for p, bx in (("top center", (px[i] - lw / 2, py[i] - 21, px[i] + lw / 2, py[i] - 7)), ("middle right", (px[i] + 8, py[i] - 7, px[i] + 8 + lw, py[i] + 7)),
                      ("middle left", (px[i] - 8 - lw, py[i] - 7, px[i] - 8, py[i] + 7)), ("bottom center", (px[i] - lw / 2, py[i] + 7, px[i] + lw / 2, py[i] + 21))):
            if bx[0] < -0.05 * w or bx[2] > 0.95 * w + 30:
                continue
            if all(bx[2] < q[0] or bx[0] > q[2] or bx[3] < q[1] or bx[1] > q[3] for j, q in enumerate(boxes) if j != i):
                pos[i], keep[i] = p, True
                boxes.append(bx)
                break
    return pos, keep


def scatter(x, y, xt, yt, title=None, text=None, color=None, groups=None, height=420, diag=False, size=10, labels=False):
    fig = go.Figure()
    if groups is None:
        groups = [None] * len(x)
    pos, keep = _label_positions(x, y, text) if labels else ([], [])
    for q, g_ in enumerate(dict.fromkeys(groups)):
        s = [i for i, a in enumerate(groups) if a == g_]
        fig.add_trace(go.Scatter(x=[x[i] for i in s], y=[y[i] for i in s], text=[text[i] if keep[i] else "" for i in s] if labels else None, mode="markers+text" if labels else "markers",
                                 hovertext=[text[i] for i in s] if text else None, textposition=[pos[i] for i in s] if labels else None, textfont=dict(size=10.5, color=C("muted")), name=str(g_ or ""),
                                 marker=dict(size=size, color=color or C("cat")[q % 3], line=dict(color=C("solid"), width=1.4), opacity=0.92),
                                 hovertemplate=("%{hovertext}<br>" if text else "") + "%{x:.4g} · %{y:.4g}<extra></extra>"))
    if diag:
        lo, hi = float(np.nanmin([np.nanmin(x), np.nanmin(y)])), float(np.nanmax([np.nanmax(x), np.nanmax(y)]))
        fig.add_trace(line([lo, hi], [lo, hi], "1:1", C("muted"), 1.2, "dot", hoverinfo="skip"))
    layout(fig, title, height, legend=len([1 for g_ in dict.fromkeys(groups) if g_]) > 1, hover="closest")
    fig.update_xaxes(title=xt); fig.update_yaxes(title=yt)
    return fig


def hist_compare(groups, xt, title=None, height=300, vline_=None, bins=26, legend=None):
    """groups: list of (name, values, color)."""
    fig = go.Figure()
    allv = np.concatenate([np.asarray(g_[1]) for g_ in groups])
    lo, hi = np.nanpercentile(allv, 0.5), np.nanpercentile(allv, 99.5)
    for n, v, c in groups:
        fig.add_trace(go.Histogram(x=v, name=n, marker=dict(color=rgba(c, 0.55), line=dict(color=c, width=1)), xbins=dict(start=lo, end=hi, size=(hi - lo) / bins), histnorm="probability"))
    fig.update_layout(barmode="overlay")
    if vline_ is not None:
        fig.add_vline(x=vline_, line=dict(color=C("ref"), width=2, dash="dash"))
    layout(fig, title, height, hover="closest", legend=len(groups) > 1 if legend is None else legend)
    fig.update_xaxes(title=xt); fig.update_yaxes(title="Frequency", tickformat=".0%")
    return fig

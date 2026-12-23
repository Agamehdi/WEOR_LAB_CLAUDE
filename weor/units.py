"""
units.py - display units. Everything is computed and stored in metric units; this module converts what is shown.

"metric": m3/d, bar, m, degC ...      "field": bbl/d, Mscf/d, scf/STB, psi, ft, degF ...
The active system is kept per thread, like the language, because every browser tab runs in its own thread.
Unit labels are recognised in axis titles, table headers and texts, so a figure is converted as a whole:
data, ranges, colour bars, hover texts and labels change together.
"""
from __future__ import annotations

import re
import threading
from collections import namedtuple

import numpy as np

from .i18n import T

_S = threading.local()
BBL, FT, PSI, SCF, PPB = 6.2898108, 3.2808399, 14.503774, 35.314667, 0.35050699      # per m3, m, bar, m3 (gas), kg/m3
Conv = namedtuple("Conv", "label a b")                                              # shown = a * metric + b


def set_system(x):
    _S.u = x


def system():
    return getattr(_S, "u", "metric")


def is_field():
    return system() == "field"


GAS = re.compile(r"\b(qaz|gas|co₂|n₂|ch₄|co2|azot|nitrogen|həlledici|solvent)", re.I)
RATIO = re.compile(r"\b(Bo)\b|(?:oil|water) volume factor", re.I)
_D = r"(?:gün|d)"
UNIT = (r"m³/d/bar|10⁻⁵ 1/bar|km²|mln m³|min m³/gün|min m³|10³ m³/d|10³ m³|10⁶ m³|m³/gün|m³/d|m³/m³|10³ bar·gün|10³ bar·d|bar|°C|kq/m³|kg/m³|q/l|g/l|min ton|10³ t|m|"
        r"\$/m³|\$/kq|\$/kg|\$/t|\$/GC|\$/GJ")
METRIC = set(re.sub(r"\\", "", UNIT).split("|"))
_NUM = r"[+\-−]?\d(?:[\d.,]|\s(?=\d{3}(?:\D|$)))*"


def conv(unit, context=""):
    """Field-unit counterpart of a metric unit label; `context` is the full label and tells gas from liquid."""
    gas = bool(GAS.search(context.lower().replace("qaz amili", "gor"))) and not re.search(r"\b(neft|oil|maye|liquid|su |water)\b", context.lower().split(",")[0])
    d = "d"
    if unit in ("m³/d", "m³/d"):
        return Conv(f"Mscf/{d}", SCF / 1e3, 0) if gas else Conv("bbl/d", BBL, 0)
    if unit in ("10³ m³/d", "10³ m³/d"):
        return Conv(f"MMscf/{d}", SCF / 1e3, 0) if gas else Conv("Mbbl/d", BBL, 0)
    if unit in ("mln m³", "10⁶ m³"):
        return Conv("MMscf", SCF, 0) if gas else Conv("MMbbl", BBL, 0)
    if unit in ("min m³", "10³ m³"):
        return Conv("MMscf", SCF / 1e3, 0) if gas else Conv("Mbbl", BBL, 0)
    if unit == "m³/m³":
        if RATIO.search(context):
            return Conv("rb/STB", 1.0, 0)
        if "Bg" in context:
            return Conv("rb/Mscf", 1e3 * BBL / SCF, 0)
        return Conv("scf/STB", SCF / BBL, 0)
    if unit in ("kq/m³", "kg/m³"):
        return Conv("lb/ft³", 0.062427961, 0) if re.search("sıxlı|densit", context, re.I) else Conv("lb/bbl", PPB, 0)
    if unit == "$/m³":
        return Conv("$/Mscf", 1e3 / SCF, 0) if gas else Conv("$/bbl", 1 / BBL, 0)
    return {"m³/d/bar": Conv("bbl/d/psi", BBL / PSI, 0), "10⁻⁵ 1/bar": Conv("10⁻⁶ 1/psi", 10 / PSI, 0), "km²": Conv("acres", 247.10538, 0),
            "bar": Conv("psi", PSI, 0), "m": Conv("ft", FT, 0), "°C": Conv("°F", 1.8, 32), "q/l": Conv("lb/bbl", PPB, 0),
            "g/l": Conv("lb/bbl", PPB, 0), "10³ bar·gün": Conv("10³ psi·gün", PSI, 0), "10³ bar·d": Conv("10³ psi·d", PSI, 0),
            "min ton": Conv("mln funt", 2.2046226, 0), "10³ t": Conv("10⁶ lb", 2.2046226, 0), "$/kq": Conv("$/funt", 0.45359237, 0),
            "$/kg": Conv("$/lb", 0.45359237, 0), "$/t": Conv("$/Mscf", 1.8718 / SCF, 0),       # $/t is used for CO2 only
            "$/GC": Conv("$/MMBtu", 1.0550559, 0), "$/GJ": Conv("$/MMBtu", 1.0550559, 0)}[unit]


_TAIL = re.compile(rf"(?:^|(?<=, )|(?<=\())({UNIT})(?=$|\)|\s\(|<|\s*$)")


def of_label(label, context=None):
    """Conversion of a label such as "Oil rate, m³/d"; None when it has no metric unit."""
    if not label or not is_field():
        return None
    s = re.sub(r"</?b>", "", str(label))
    m = _TAIL.search(s)
    return conv(m.group(1), f"{s} {context or ''}") if m else None


def lab(label, context=None):
    """Label with its unit replaced."""
    c = of_label(label, context)
    return _TAIL.sub(lambda m: c.label, str(label), count=1) if c else label


def val(label, v, context=None):
    c = of_label(label, context)
    return v if c is None or v is None else np.asarray(v, float) * c.a + c.b if np.ndim(v) else v * c.a + c.b


def nice(x):
    """Nearest 1, 2 or 5 times a power of ten: slider steps."""
    e = 10.0 ** np.floor(np.log10(x))
    return float(min((1, 2, 5, 10), key=lambda q: abs(q * e - x)) * e)


def snap(x, step):
    x = round(x / step) * step if step else x
    return float(f"{x:.6g}")


def back(label, v, context=None):
    c = of_label(label, context)
    return v if c is None else (v - c.b) / c.a


def fmt(v, unit, d=0, context="", sign=False):
    """Number and unit of a metric quantity, for running text: fmt(135, "bar") -> "1,958 psi"."""
    if is_field():
        c = conv(unit, context)
        v, unit = v * c.a + c.b, c.label
        if abs(c.a) > 8 or abs(c.a) < .01:
            d = max(0, d - 1) if abs(c.a) > 8 else d + 2
    return f"{v:{'+' if sign else ''},.{d}f}".replace(",", " ") + " " + unit


_TXT = re.compile(rf"({_NUM})(\s*(?:[–×-]|→)\s*{_NUM})?\s?({UNIT})(?![\w³⁶])")


def text(s, context=""):
    """Converts every "number unit" pair of a sentence."""
    if not is_field() or not s:
        return s

    def one(x, c):
        x = x.replace(" ", "").replace("−", "-")
        dec = "," if re.search(r",\d{1,2}$", x) else "."
        q = float(x.replace(",", ".") if dec == "," else x.replace(",", ""))
        r = q * c.a + c.b
        nd = len(re.sub(r"\D", "", x).lstrip("0"))
        dg = 0 if abs(r) >= 100 or nd == 0 else min(2, max(0, nd - len(str(int(abs(r))))))
        dg = 1 if dg == 0 and abs(r) < 10 and r != round(r) else dg
        return (f"{r:+,.{dg}f}" if x[0] == "+" else f"{r:,.{dg}f}").replace(",", " ")

    def sub(m):
        c = conv(m.group(3), context or s)
        rng = m.group(2)
        a = one(m.group(1), c)
        if rng:
            z = re.match(r"(\s*(?:[–×-]|→)\s*)(.*)", rng)
            a += z.group(1) + one(z.group(2), c)
        return f"{a} {c.label}"
    return _TXT.sub(sub, str(s))


# ------------------------------------------------------------------ tables
_SUF = {"_m3d": ("_bbld", BBL, 0), "_bar": ("_psi", PSI, 0), "gor": ("gor_scf_stb", SCF / BBL, 0), "gor_m3m3": ("gor_scf_stb", SCF / BBL, 0)}


def frame(df):
    """Converts the columns of a table whose headers carry a metric unit."""
    if not is_field():
        return df
    df = df.copy()
    ren = {}
    for n in df.columns:
        c = of_label(n)
        if c is None:
            hit = [(k, v) for k, v in _SUF.items() if (n.endswith(k) if k[0] == "_" else n == k)]
            if not hit:
                continue
            k, (suf, a, b) = hit[0]
            if k == "_m3d" and n.startswith("gas"):
                suf, a = "_mscfd", SCF / 1e3
            new, c = (n[:-len(k)] + suf if k[0] == "_" else suf), Conv("", a, b)
        else:
            new = lab(n)
        x = df[n]
        if x.dtype == object:
            if not all(v is None or isinstance(v, (int, float, np.number)) for v in x):
                df[n] = [text(f"{v} {_TAIL.search(n).group(1)}", n).rsplit(" ", len(c.label.split()))[0] if isinstance(v, str) and re.match(_NUM, v) else v for v in x]
                ren[n] = new
                continue
            x = x.astype(float)
        dec = max((len(f"{v:g}".partition(".")[2]) for v in x.dropna().head(200)), default=0)
        df[n] = (x.astype(float) * c.a + c.b).round(max(0, dec - (1 if c.a > 5 else 0)) if c.a > .1 else dec + 2)
        ren[n] = new
    return df.rename(columns=ren)


# ------------------------------------------------------------------ figures
def _mul(v, c, log=False):
    if v is None:
        return None
    if np.ndim(v) == 0:
        return v if isinstance(v, (str, bool)) else (float(np.log10(max(10 ** v * c.a, 1e-300))) if log else v * c.a + c.b)
    a = np.asarray(v)
    if a.dtype == object or a.dtype.kind in "OUS":
        try:
            a = np.array([np.nan if q is None else float(q) for q in a.ravel()], float).reshape(a.shape)
        except (TypeError, ValueError):
            return v
    if a.dtype.kind not in "fiu":
        return v
    return a.astype(float) * c.a + c.b


def _hov(t, var, c):
    """Unit that follows %{var...} in a hover template."""
    return None if t is None else re.sub(rf"(%\{{{var}[^}}]*\}})\s?({UNIT})(?![\w³])", lambda m: f"{m.group(1)} {c.label}", t)


def figure(fig):
    """Converts a Plotly figure from metric to the active system, in place."""
    if not is_field():
        return fig
    L = fig.layout
    ttl = L.title.text or ""
    subs = {}                                           # subplot titles by domain centre and top
    for q, a in enumerate(L.annotations):
        if a.xref == "paper" and a.yref == "paper" and a.text:
            subs[q] = a
    axes = {}
    for d in "xy":
        for ax in fig.select_xaxes() if d == "x" else fig.select_yaxes():
            name = ax.plotly_name.replace("axis", "")   # x, x2 ...
            t = ax.title.text or ""
            c = of_label(t, ttl)
            if c:
                ax.title.text = lab(t, ttl)
            elif not t:
                src = None
                if d == "y":
                    xa = L[("xaxis" + (ax.anchor or "x")[1:]) if (ax.anchor or "x") != "free" else "xaxis"]
                    if ax.domain and xa and xa.domain:
                        cx, top = sum(xa.domain) / 2, ax.domain[1]
                        src = next((a.text for a in subs.values() if abs(a.x - cx) < .02 and abs(a.y - top) < .02), None)
                    c = of_label(src) or of_label(ttl)
            if c:
                axes[name] = (c, ax)
    # traces
    ann_c = {}
    for tr in list(fig.data) + [t for f in (fig.frames or ()) for t in f.data]:
        ty = tr.type
        if tr.name:
            tr.name = text(tr.name)
        if ty in ("scatter3d", "mesh3d", "surface"):
            for v in "xyz":
                tr[v] = _mul(tr[v], Conv("ft", FT, 0))
            if getattr(tr, "hovertemplate", None):
                tr.hovertemplate = text(tr.hovertemplate)
        else:
            for v in "xy":
                nm = getattr(tr, v + "axis", None) or v
                if nm in axes and ty != "histogram" or (ty == "histogram" and v == "x" and nm in axes):
                    c, ax = axes[nm]
                    if getattr(tr, v, None) is not None:
                        tr[v] = _mul(tr[v], c)
                    if ty == "histogram" and tr.xbins.start is not None:
                        tr.xbins.update(start=_mul(tr.xbins.start, c), end=_mul(tr.xbins.end, c), size=tr.xbins.size * c.a)
                    if getattr(tr, "hovertemplate", None):
                        tr.hovertemplate = _hov(tr.hovertemplate, v, c)
                    if ty == "bar" and getattr(tr, "base", None) is not None and v == ("x" if tr.orientation == "h" else "y"):
                        tr.base = _mul(tr.base, c)
        cb = getattr(tr, "colorbar", None)
        if cb is not None and cb.title.text:
            u = cb.title.text.split("<br>")[-1].strip()
            ctx = f"{cb.title.text} {ttl}"
            if re.fullmatch(UNIT, u):
                c = conv(u, ctx)
                cb.title.text = cb.title.text[:len(cb.title.text) - len(u)] + c.label
                ann_c[ty] = c
                if ty == "mesh3d":
                    tr.intensity, tr.cmin, tr.cmax = _mul(tr.intensity, c), _mul(tr.cmin, c), _mul(tr.cmax, c)
                elif ty in ("heatmap", "contour"):
                    tr.z, tr.zmin, tr.zmax, tr.zmid = _mul(tr.z, c), _mul(tr.zmin, c), _mul(tr.zmax, c), _mul(tr.zmid, c)
                    if tr.customdata is not None:
                        tr.customdata = _mul(tr.customdata, c)
        elif ty == "heatmap" and "heatmap" in ann_c and any(tr is t for f in (fig.frames or ()) for t in f.data):
            tr.z = _mul(tr.z, ann_c["heatmap"])
    for nm, (c, ax) in axes.items():
        if ax.range is not None:
            ax.range = [_mul(q, c, ax.type == "log") for q in ax.range]
    for sc in fig.select_scenes():
        for v in ("xaxis", "yaxis", "zaxis"):
            a = sc[v]
            a.title.text = lab(a.title.text)
            if a.range is not None:
                a.range = [q * FT for q in a.range]
    for s in L.shapes:
        for v in "xy":
            r = (s[v + "ref"] or v)
            if r in axes:
                s[v + "0"], s[v + "1"] = _mul(s[v + "0"], axes[r][0]), _mul(s[v + "1"], axes[r][0])
    for im in L.images:
        for v in "xy":
            if im[v + "ref"] in axes:
                c = axes[im[v + "ref"]][0]
                im[v], im["size" + v] = _mul(im[v], c), im["size" + v] * c.a
    for a in L.annotations:
        for v in "xy":
            if a[v + "ref"] in axes:
                a[v] = _mul(a[v], axes[a[v + "ref"]][0])
        if a.text:
            a.text = lab(a.text)
    if ttl:
        L.title.text = lab(text(ttl))
        L.title.text = re.sub(rf", ({UNIT})(?=</b>)", lambda m: ", " + conv(m.group(1), ttl).label, L.title.text)
    return fig

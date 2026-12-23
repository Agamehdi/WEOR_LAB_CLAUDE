"""Display units, match-quality choice and data frequency."""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from weor import hm, plots as V, units as U
from weor.case import DATA


@pytest.fixture(autouse=True)
def _reset():
    U.set_system("field")
    yield
    U.set_system("metric")


@pytest.mark.parametrize("label, new, x, y", [
    ("Oil rate, m³/d", "Oil rate, bbl/d", 100, 628.98), ("Gas rate, 10³ m³/d", "Gas rate, MMscf/d", 100, 3.5315), ("Gas inj., 10⁶ m³", "Gas inj., MMscf", 1, 35.315),
    ("GOR, m³/m³", "GOR, scf/STB", 100, 561.46), ("Bo, m³/m³", "Bo, rb/STB", 1.2, 1.2), ("Bg, m³/m³", "Bg, rb/Mscf", .005, .8905), ("Pressure, bar", "Pressure, psi", 200, 2900.75),
    ("Depth, m", "Depth, ft", 1000, 3280.84), ("Temperature, °C", "Temperature, °F", 100, 212), ("Polymer, kg/m³", "Polymer, lb/bbl", 1, .3505), ("CO₂ density, kg/m³", "CO₂ density, lb/ft³", 600, 37.457),
    ("Water injection, $/m³", "Water injection, $/bbl", 6.2898, 1), ("Gas sales, $/m³", "Gas sales, $/Mscf", .1, 2.8317), ("Oil viscosity, cP", "Oil viscosity, cP", 3, 3), ("k, mD", "k, mD", 3, 3)])
def test_labels_and_values(label, new, x, y):
    assert U.lab(label) == new
    assert U.val(label, x) == pytest.approx(y, rel=1e-3)
    assert U.back(label, U.val(label, x)) == pytest.approx(x)


def test_text():
    assert U.text("Rs 100 m³/m³ · Pb 200 bar · 80 °C") == "Rs 561 scf/STB · Pb 2 901 psi · 176 °F"
    assert U.text("+120 10³ m³") == "+755 Mbbl"
    U.set_system("metric")
    assert U.text("Pb 200 bar") == "Pb 200 bar"


def test_figure_converts_data_ranges_and_marks():
    f = V.lines([("a", [1, 2], [100., 200.], "#ffffff", None)], "time, d", "Pressure, bar")
    f.update_yaxes(range=[0, 300]); f.add_hline(y=150)
    U.figure(f)
    assert f.layout.yaxis.title.text == "Pressure, psi" and f.layout.yaxis.range[1] == pytest.approx(300 * U.PSI)
    assert np.allclose(f.data[0].y, np.array([100, 200]) * U.PSI) and list(f.data[0].x) == [1, 2]
    assert f.layout.shapes[0].y0 == pytest.approx(150 * U.PSI)


def test_metric_leaves_everything_unchanged():
    U.set_system("metric")
    f = go.Figure(go.Scatter(x=[1], y=[2.])); f.update_yaxes(title="Pressure, bar"); U.figure(f)
    assert f.data[0].y[0] == 2 and f.layout.yaxis.title.text == "Pressure, bar"
    d = pd.DataFrame({"oil_m3d": [1.0]}); assert U.frame(d) is d


def test_frame():
    d = U.frame(pd.DataFrame({"oil_m3d": [100.0], "gasinj_m3d": [1000.0], "pressure_bar": [100.0], "Depth, m": [10.0], "well": ["P-1"]}))
    assert list(d.columns) == ["oil_bbld", "gasinj_mscfd", "pressure_psi", "Depth, ft", "well"]
    assert np.allclose(d.iloc[0, :4].astype(float), [628.98, 35.31, 1450.4, 32.8], rtol=7e-3)          # table values are rounded


def test_data_frequency():
    c = hm.get_case("anticline"); n = [len(hm.data_vector(c, 1.0, e)[0]) for e in (1, 2, 4)]
    assert n[0] > 1.8 * n[1] > 3.2 * n[2] > 0


@pytest.mark.parametrize("key", ["anticline", "heavy", "gascap"])
def test_match_levels_are_simulated_models(key):
    from views import data_pages as A
    if not os.path.exists(os.path.join(DATA, key, "stages.npz")):
        pytest.skip("no stages")
    d = A.U.H(key); Z = A._pool(key); b = hm.best_member(d); j = {"oil": 2, "wct": 5, "bhp": 7}
    row = lambda q: Z[(Z[:, 0] == q[0]) & (Z[:, 1] == q[1])][0]
    main = row((int(Z[:, 0].max()), b)); lv = [row(A.pick(key, A.AIM[a])) for a in ("good", "mid", "weak")]
    assert main[7] < lv[0][7] < lv[1][7] < lv[2][7]                       # pressure error grows with the level
    assert lv[2][5] > main[5] and lv[2][2] > main[2]
    st = A._stages(key)
    assert all(int(r[1]) < len(st[int(r[0])]["qo"]) for r in lv)


def test_new_units_and_volume_factor():
    U.set_system("field")
    try:
        assert U.conv("m³/m³", "Oil volume factor").label == "rb/STB"
        assert U.conv("m³/m³", "Gas–oil ratio (GOR)").label == "scf/STB"
        assert U.lab("Aquifer strength, m³/d/bar") == "Aquifer strength, bbl/d/psi"
        assert abs(U.val("Rock compressibility, 10⁻⁵ 1/bar", 1.0) - 0.6895) < 1e-3
        assert abs(U.val("Area, km²", 1.0) - 247.1) < .1
    finally:
        U.set_system("metric")

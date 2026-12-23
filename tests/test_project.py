"""User-defined projects: geometry, wells, dates, observation points, history and every forecast method."""
import copy

import numpy as np
import pytest

from weor import project as J
from weor.case import MONTH
from weor.geology import SHAPES, GeologyError
from weor.model import I, P


def small(**g):
    """A quick project: coarse grid, four layers, two years of history."""
    s = J.template("anticline")
    G = s["geology"]
    G.update(nx=26, ny=16, dx=200.0, dy=190.0, layers=[dict(l) for l in G["layers"][:4]], faults=G["faults"][:2], **g)
    s["time"].update(hist_end="2015-01-01", pred_end="2018-01-01")
    s["design"].update(n_prod=6, n_inj=3, every=1, inj_start=8, inj_every=2, q_liq=120.0, q_inj=200.0)
    s["wells"] = J.place(s)[0]
    return s


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    old = J.ROOT
    J.ROOT = str(tmp_path_factory.mktemp("projects"))
    s = small()
    s["wells"][0]["stop"] = "2013-06-01"
    s["wells"][1]["convert"] = "2014-01-01"
    s["wells"][2]["start"] = "2016-01-01"                       # drilled during the prediction
    J.save("t", s)
    c, m, r = J.run_history("t", s)
    yield s, c, r
    J.ROOT = old


@pytest.mark.parametrize("shape", list(SHAPES))
def test_shapes_build_and_hold_oil(shape):
    s = small()
    g = s["geology"]
    g["shape"] = shape
    g.update(SHAPES[shape][2])
    if shape == "surface":
        x, y = np.meshgrid(np.linspace(0, 5200, 14), np.linspace(0, 3040, 9))
        z = 2600 + 40 * ((x - 2600) / 1500) ** 2 + 60 * ((y - 1500) / 900) ** 2
        g["surface"] = np.c_[x.ravel(), y.ravel(), z.ravel()].tolist()
    m = J.base_model(s, wells=[])
    assert m.stoiip > 1e5 and np.isfinite(m.p0).all()
    if shape == "surface":
        assert abs(m.grid.ztop.min() - 2600) < 25


def test_geometry_controls():
    a = J.base_model(small(), wells=[]).stoiip
    assert J.base_model(small(owc=2735.0), wells=[]).stoiip > a           # deeper contact, more oil
    s = small(); s["geology"]["layers"].append(dict(s["geology"]["layers"][1], name="L9"))
    m = J.base_model(s, wells=[])
    assert m.grid.nz == 5 and m.stoiip > a
    s = small(pi=310.0)
    assert abs(np.interp(s["geology"]["owc"], *zip(*sorted(zip(J.base_model(s, wells=[]).depth, J.base_model(s, wells=[]).p0)))) - 310) < 2
    s = small(goc=2620.0)
    assert J.base_model(s, wells=[]).sg0.max() > 0.5
    s = small(); s["geology"]["faults"][1]["pos"] = s["geology"]["faults"][0]["pos"]
    with pytest.raises(GeologyError):
        J.grid_of(s["geology"])
    s = small(); s["geology"]["azimuth"] = 30.0
    assert J.base_model(s, wells=[]).stoiip > 1e5


@pytest.mark.parametrize("d", list(J.DESIGNS))
def test_designs_give_the_requested_wells(d):
    s = J.template("anticline")
    s["design"].update(pattern=d, n_prod=12, n_inj=7)
    s["wells"], _ = J.place(s)
    g = J.grid_of(s["geology"])
    W, msg = J.wells_of(s, g)
    assert not msg
    assert sum(w.kind == P for w in W) == 12 and sum(w.kind == I for w in W) == 7
    assert len({w.ij for w in W}) == 19


def test_dates_of_the_wells(run):
    s, c, r = run
    k = lambda n: r.kind[:, r.wells.index(n)]
    t = r.t
    a, b, d = (s["wells"][q]["name"] for q in range(3))
    assert (k(a)[t < 480] == 1).any() and (k(a)[t > 560] == 0).all()
    assert (k(b)[(t > 100) & (t < 700)] >= 0).all() and (k(b)[t > 780] <= 0).all() and (k(b)[t > 780] == -1).any()
    assert (k(d) == 0).all()
    assert len(t) == 36 and max(r.stats["mb"]) < 1e-6


def test_history_is_reproducible_and_flags_changes(run):
    s, c, r = run
    q = J.load("t", "run.json")
    assert J.stamp(q) == J.stamp(s)
    z = copy.deepcopy(s); z["obs"]["qo"]["dev"] = 20; assert J.stamp(z) == J.stamp(s)
    z["geology"]["owc"] += 1; assert J.stamp(z) != J.stamp(s)


@pytest.mark.parametrize("key", list(J.SCENARIOS))
def test_every_method_runs(run, key):
    s, c, r = run
    z = J.run_scenario("t", J.scenario(s, key))
    assert max(z.stats["mb"]) < 1e-5 and np.isfinite(z.pavg).all()
    assert z.cum["qo"][-1] > r.cum["qo"][-1] and z.t[0] > r.t[-1]
    inj = z.f("wi") + z.f("gi") + z.f("si")
    assert (inj.sum() == 0) == (key == "depletion")
    d = s["wells"][2]["name"]                                    # planned well starts in 2016
    w = z.rate["qo"][:, z.wells.index(d)]
    t0 = J.rel_day(s, "2016-01-01")
    assert w[z.t < t0].max() == 0 and w[z.t > t0 + 2 * MONTH].max() > 0
    if J.SCENARIOS[key][1] in ("Gas EOR", "Water–gas EOR"):
        assert (z.f("gi") + z.f("si")).max() > 0
    if key in ("polymer", "sp", "asp"):
        assert z.chem[-1, 0] > 0


def test_observation_settings_act_on_one_variable():
    y = 1000 * np.exp(-np.arange(120) / 90)
    c = dict(J.OBS0, dev=0.0, noise=0.0, every=1)
    assert np.allclose(J.observe(y, c, "qo"), y)
    assert np.isfinite(J.observe(y, dict(c, every=6), "qo")).sum() == 20
    e = [J.fit(y, J.observe(y, dict(c, dev=d), "qo"))["nrmse"] for d in (2, 8, 25)]
    assert e[0] < e[1] < e[2]
    o = J.observe(y, dict(c, dev=20.0, t0=0.5), "qo")
    assert np.nanmax(abs(o / y - 1)[:50]) < 0.02 < np.nanmax(abs(o / y - 1)[70:])
    w = J.observe(np.linspace(0, 100, 50), dict(c, dev=40.0, noise=20.0), "wct")
    assert np.nanmin(w) >= 0 and np.nanmax(w) <= 100


def test_import_of_points_and_projects():
    q = J.read_points("# note\ndate,qo,pavg\n2012-01-15,100,250\n2012-03-10,90,\n", "2012-01-01", 12)
    assert q["qo"][0] == 100 and q["qo"][2] == 90 and np.isfinite(q["pavg"]).sum() == 1
    with pytest.raises(ValueError):
        J.read_points("a,b\n1,2\n", "2012-01-01", 12)
    s = J.template("heavy"); z = J.upgrade({k: v for k, v in s.items() if k not in ("control", "obs")})
    assert J.stamp(z) == J.stamp(s)
    with pytest.raises(ValueError):
        J.upgrade({"name": "x"})


def test_checks_find_wrong_inputs():
    s = small()
    lv = lambda z: {a for a, _ in J.check(z, J.grid_of(z["geology"]))}
    assert "error" not in lv(s)
    z = copy.deepcopy(s); z["time"]["pred_end"] = "2013-01-01"; assert "error" in lv(z)
    z = copy.deepcopy(s); z["fluid"]["rsi"] = 300.0; assert "warning" in lv(z)
    z = copy.deepcopy(s); [w.update(i=1, j=1) for w in z["wells"]]; assert "error" in lv(z)

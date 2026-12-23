"""Core tests: analytical solutions, conservation, geometry, restart, every strategy of the library, statistics."""
from dataclasses import replace

import numpy as np
import pytest

from weor import diagnostics as G, hm, optimize as O, screening, validation as V
from weor.case import Case, MONTH, P, I
from weor.economics import Econ, cashflow
from weor.fluids import Fluid, build_pvt
from weor.geology import Grid, preset
from weor.strategies import Strategy, end_of_history, library, run_strategy


@pytest.fixture(scope="session")
def case():
    c = Case("anticline")
    m, r = c.run_truth()
    c.obs = c.make_observations(r)
    return c, m, r


@pytest.fixture(scope="session")
def rst(case):
    c = case[0]
    p = c.prior(3)
    return p, end_of_history(c, p)[0]


@pytest.mark.parametrize("check", V.CHECKS, ids=lambda f: f.__name__)
def test_analytical(check):
    r = check()
    assert r["ok"], (r["metric"], r["crit"])


@pytest.mark.parametrize("key", ["anticline", "heavy", "gascap"])
def test_grid(key):
    g = Grid(preset(key))
    assert (g.dz[g.active] > 0).all()
    assert (g.g1 > 0).all() and (g.g2 > 0).all()
    k = g.ijk[:, 2]
    nnc = (g.cdir < 2) & (k[g.c1] != k[g.c2])
    assert nnc.sum() > 50                      # faults juxtapose different layers
    assert (g.cflt[nnc] >= 0).all()            # and only faults do


@pytest.mark.parametrize("key", ["anticline", "heavy", "gascap"])
def test_equilibrium(key):
    """Without wells and aquifer flow the initial state barely moves."""
    c = Case(key)
    m = c.truth_model()
    x = m.start()
    p0 = x["st"].p.copy()
    m.step(x, 365.0)
    assert np.abs(x["st"].p - p0).max() < 3.0
    assert np.abs(x["st"].so - m.so0).mean() < 0.01


def test_history_balance(case):
    _, m, r = case
    assert max(r.stats["mb"]) < 1e-10
    assert r.stats["voldiff"] < 0.07
    assert 0.1 < r.rf[-1] < 0.4


def test_pvt_monotone():
    for f in (Fluid(), Fluid(api=20, rsi=17, temp=46), Fluid(api=33, rsi=150, temp=92)):
        t, _, i = build_pvt(f)
        assert (np.diff(t[2:, 0]) > 0).all() and (np.diff(t[2:, 3]) < 0).all()


def test_restart_equals_continuous(case, rst):
    """A forecast from the restart image equals the uninterrupted run."""
    c = case[0]
    p, blob = rst
    m = c.model(p)
    x = m.load(blob)
    m2, r2 = c.run_history(p)
    y = m2.last
    for mm, xx in ((m, x), (m2, y)):
        xx.pop("W", None)
        mm.step(xx, c.times[-1] + 90)
    assert np.allclose(x["st"].p, y["st"].p) and np.allclose(x["st"].N, y["st"].N)


@pytest.mark.parametrize("i", range(len(library())), ids=lambda i: library()[i].name_en)
def test_strategy(case, rst, i):
    c = case[0]
    p, blob = rst
    st = replace(library()[i], years=3)
    r = run_strategy(c, p, st, restart=blob, snaps=True)
    assert max(r.stats["mb"]) < 1e-9 and r.stats["fails"] == 0
    assert np.isfinite(r.pavg).all() and (r.f("qo") >= 0).all()
    assert r.stats["voldiff"] < 0.05
    assert all(np.isfinite(v).all() for v in r.snaps.values())
    for k in ("so", "sw", "sg", "ss"):
        assert r.snaps[k].min() > -1e-6 and r.snaps[k].max() < 1 + 1e-6
    assert np.isfinite(cashflow(r, Econ())["NPV"])
    if st.method in ("wag", "swag", "fawag", "solvent") and st.is_solvent:
        assert r.cum["si"][-1] > 0
    if st.method in ("polymer", "sp", "asp"):
        assert r.chem[-1, 0] > 0
    if st.method in ("polymer", "sp", "asp"):        # produced water cannot be richer than the injected water
        assert r.wchem[:, :, 0].max() <= st.c_poly * 1.01


def test_flow_diagnostics(case):
    _, m, r = case
    d = G.flow_diagnostics(m, r.flux)
    assert (d["alloc"].sum(0) <= d["ptot"] * 1.02 + 1).all()
    assert 0 < d["lorenz"] < 1
    assert len(G.streamlines(m, r.flux, 30)) > 10


def test_crm_recovers_known_gains():
    rng = np.random.default_rng(0)
    n = 160
    t = np.arange(1, n + 1) * 30.0
    inj = 300 + 120 * np.repeat(rng.standard_normal((n // 4, 3)), 4, 0)
    f = np.array([[.6, .2], [.1, .7], [.3, .3]])
    tau = np.array([40., 90.])
    q = np.zeros((n, 2)); q[0] = inj[0] @ f
    for k in range(1, n):
        e = np.exp(-30 / tau)
        q[k] = q[k - 1] * e + (1 - e) * (inj[k] @ f)
    z = G.crm(t, q, inj, np.full((n, 2), 200.0))
    assert np.abs(z["f"] - f).max() < 0.08


def test_proxy_and_sobol():
    rng = np.random.default_rng(1)
    X = O.lhs(60, 3, rng)
    y = 4 * X[:, 0] + X[:, 1] ** 2 + 0 * X[:, 2]
    p = O.Proxy(["a", "b", "c"], [0, 0, 0], [1, 1, 1]).fit(X, y)
    assert p.loo()[1] > 0.97
    s, t = p.sobol()
    assert t[0] > 0.8 and t[2] < 0.03


def test_gaspari_cohn():
    r = np.linspace(0, 3, 50)
    g = hm.gaspari_cohn(r)
    assert abs(g[0] - 1) < 1e-12 and (g[r >= 2] == 0).all() and (np.diff(g) <= 1e-12).all()


def test_screening_limits():
    s = {d["k"]: d for d in screening.screen(26, 2.5, 55, 200, 2650, 78)}
    assert s["co2"]["score"] == 100 and s["n2"]["score"] < 60 and s["steam"]["score"] < 60


def test_trace_oil_keeps_free_gas():
    """A cell with a numerical trace of oil must not lose the volume of its free gas."""
    from weor import engine as E
    c = hm.get_case("anticline")
    m = c.truth_model()
    v = [E.fluid_volume(m.tab, m.fp, 200.0, 0.0, no, 1000.0, 0.0, 0.0) for no in (0.0, 1e-14, 1e-10)]
    assert v[0] > 1 and np.allclose(v, v[0], rtol=1e-6)

"""The points of the model (1.3.0): all the data, a share evenly spread or placed where the samples bend (core/points.py), Automatic; the requests of earlier versions
(the spacings of ``grid``) read back as ``steps`` and give the same points and basis; POST /domain and /check say what the choice gives and how long a fit may take.
No Stan engine is needed."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from support import BASE, decode, load_project, make_app

from fluoviz_addon_mblfplus.core import points as PT
from fluoviz_addon_mblfplus.core.spec import Config, SpecError
from fluoviz_addon_mblfplus.server import cost as CO


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    S, app, _active = make_app(tmp_path_factory.mktemp("ws"))
    c = TestClient(app)
    load_project(S, n=16)
    return S, c


def _post(c, url, body):
    r = c.post(url, json=body)
    assert r.status_code == 200, r.text
    return decode(r.json())


# ---------------------------------------------------------------- the placement
def test_place_keeps_the_ends_and_distinct_increasing_points():
    u = np.arange(0.0, 101.0)
    for n in (2, 5, 17, 101):
        k = PT.place(u, np.ones_like(u), n)
        assert k[0] == 0 and k[-1] == 100 and np.all(np.diff(k) > 0) and k.size == n
    k = PT.place(u, np.ones_like(u), 11)
    assert np.allclose(np.diff(u[k]), 10.0)                                                   # an even density: evenly spread
    assert PT.spacing(u[k]) == 10.0


def test_the_density_follows_the_bend():
    u = np.arange(0.0, 201.0)
    G = np.exp(-0.5 * ((u - 60) / 4.0) ** 2)[None, :] * np.linspace(0.5, 1.5, 12)[:, None]   # a sharp peak at 60 nm, flat elsewhere
    var = np.full_like(G, 1e-6)
    a = PT.bend(G, u, 1, 2, var)
    rho = PT.density(a)
    assert rho[np.argmin(abs(u - 60))] > 2 * rho[np.argmin(abs(u - 160))]                     # a fifth root: a mild contrast by design
    assert rho.min() >= PT.EVEN_SHARE - 1e-9                                                  # a quarter is spread evenly: no region without points
    k = PT.place(u, rho, 25)
    near = np.sum(abs(u[k] - 60) < 15)
    even = 25 * 30 / 200
    assert near >= 1.5 * even and np.sum(u[k] > 120) < 25 * 80 / 200                          # closer at the peak, further apart where flat


def test_noise_alone_does_not_pull_the_points():
    rng = np.random.default_rng(3)
    u = np.arange(0.0, 201.0)
    G = 1.0 + 0.01 * rng.standard_normal((30, u.size))                                       # flat samples with their measurement error only
    a = PT.bend(G, u, 1, 4, np.full_like(G, 1e-4))
    rho = PT.density(a)
    assert rho.max() / rho.min() < 2.5


def test_resolve_automatic():
    assert PT.resolve("auto", None, 300, "eem") == ("all", 1.0)
    m, s = PT.resolve("auto", None, 2000, "eem")
    assert m == "adaptive" and abs(s - PT.AUTO_POINTS["eem"] / 2000) < 1e-12
    assert PT.resolve("even", 0.3, 2000, "eem") == ("even", 0.3)
    assert PT.resolve("all", 0.3, 2000, "abs")[0] == "all"


# ---------------------------------------------------------------- the request
def test_the_request_carries_the_points():
    c = Config.from_dict({"input": {"points": {"eem": "adaptive", "eem_share": 0.3, "abs": "all"}}})
    assert c.points["eem"] == "adaptive" and c.points["eem_share"] == 0.3 and c.points["abs"] == "all"
    d = c.to_dict()["input"]
    assert d["points"]["eem"] == "adaptive" and "grid" not in d
    assert Config.from_dict(c.to_dict()).input_key() == c.input_key()
    assert Config.from_dict({}).points["eem"] == "auto"                                       # the default
    assert c.input_key() != Config.from_dict({"input": {"points": {"eem": "even", "eem_share": 0.3}}}).input_key()
    for bad in ({"eem": "every"}, {"eem": "even", "eem_share": 0}, {"abs_share": 1.5}):
        with pytest.raises(SpecError):
            Config.from_dict({"input": {"points": bad}})


def test_a_request_of_an_earlier_version_keeps_its_spacings():
    old = Config.from_dict({"input": {"grid": {"em_step": 10, "ex_step": 20, "abs_step": 5}}})
    assert old.points["eem"] == "steps" and old.points["abs"] == "steps" and old.legacy_points()
    d = old.to_dict()["input"]
    assert d["grid"]["ex_step"] == 20 and d["points"]["eem"] == "steps"
    again = Config.from_dict(old.to_dict())
    assert again.input_key() == old.input_key() and again.grid == old.grid


def test_the_old_request_gives_the_points_and_basis_of_before(env):
    """A request of 1.2.0 (spacings of 10 nm, the defaults then) gives every point of the coarse test grid, and the same kernel as when it was fitted."""
    _S, c = env
    old = _post(c, f"{BASE}/check", {"input": {"absorbance": True, "grid": {"em_step": 10, "ex_step": 10, "abs_step": 10}}})
    new = _post(c, f"{BASE}/check", {"input": {"absorbance": True}})
    eo, en = old["modes"][0], new["modes"][0]
    assert eo["n_points"] == en["n_points"]                                                    # the test EEM is on a 10 nm grid: all of it, both ways
    ao, an = old["modes"][1], new["modes"][1]
    assert ao["n_points"] < an["n_points"]                                                     # the absorbance was taken every 10 nm, now all of it (it is small)
    assert eo["choice"]["kernel"] == en["choice"]["kernel"] and np.allclose(eo["lengthscales"], en["lengthscales"], rtol=1e-6)   # all the points both ways: the same data


# ---------------------------------------------------------------- the routes
def test_domain_says_what_the_choice_gives(env):
    _S, c = env
    d = _post(c, f"{BASE}/defaults", {}) if False else c.get(f"{BASE}/defaults").json()
    assert {o["value"] for o in d["points"]["methods"]} == {"auto", "all", "even", "adaptive"} and d["points"]["defaults"]["eem"] == "auto"
    a = _post(c, f"{BASE}/domain", {"input": {"absorbance": True}})
    p = a["points"]
    assert p["asked"] == "auto" and p["method"] == "all" and p["n_points"] == p["n_total"] == a["n_points"]
    e = _post(c, f"{BASE}/domain", {"input": {"absorbance": True, "points": {"eem": "even", "eem_share": 0.3, "abs": "even", "abs_share": 0.5}}})
    pe = e["points"]
    assert pe["method"] == "even" and 0.15 < pe["share"] < 0.45 and pe["n_points"] == e["n_points"] < a["n_points"]
    assert pe["counts"][0] * pe["counts"][1] >= pe["n_points"] and pe["spacing"][0] > 10                   # the code works out the mean spacing
    assert e["absorbance"]["points"]["n_points"] == e["absorbance"]["n_kept"] < a["absorbance"]["n_kept"]
    ad = _post(c, f"{BASE}/domain", {"input": {"absorbance": True, "points": {"eem": "adaptive", "eem_share": 0.3, "abs": "adaptive", "abs_share": 0.5}}})
    assert ad["points"]["method"] == "adaptive" and ad["curves"] and len(ad["curves"]["density_em"]) == len(ad["curves"]["em"])
    assert ad["absorbance"]["curves"] and len(ad["absorbance"]["curves"]["density"]) == len(ad["absorbance"]["curves"]["wl"])
    cost = a["cost"]
    assert cost["seconds"] > 0 and cost["calibration"]["source"] == "reference" and cost["low"] < cost["seconds"] < cost["high"]
    assert e["cost"]["seconds"] < a["cost"]["seconds"]                                         # fewer points, a quicker fit


def test_check_with_every_way_and_the_kernel_on_all_the_data(env):
    _S, c = env
    out = {}
    for m in ("all", "even", "adaptive"):
        r = _post(c, f"{BASE}/check", {"input": {"points": {"eem": m, "eem_share": 0.3}}})
        out[m] = r
        assert r["cost"]["seconds"] > 0 and r["modes"][0]["n_points"] > 0
    assert out["even"]["modes"][0]["n_points"] < out["all"]["modes"][0]["n_points"]
    k = {m: r["modes"][0]["choice"]["kernel"] for m, r in out.items()}
    ls = {m: np.asarray(r["modes"][0]["lengthscales"], float) for m, r in out.items()}
    assert k["all"] == k["even"] == k["adaptive"] and np.allclose(ls["all"], ls["even"]) and np.allclose(ls["all"], ls["adaptive"])                                              # the kernel describes the data, whichever points are kept


def test_the_estimate_of_the_time():
    class Fake:
        def __init__(self, results):
            self.results = results
    cfg = Config.from_dict({"model": {"K": 2}, "sampler": {"preset": "standard"}})
    ref = CO.estimate(Fake({}), cfg, 24, 300, 0)
    assert ref["calibration"]["source"] == "reference"
    p = cfg.basis["max_basis"]                                                     # 1.4.0: before the basis is chosen, at its largest; the work counts it (audit item 9)
    assert not ref["basis_known"] and abs(ref["seconds"] - (CO.REF_OVERHEAD + CO.REF_RATE * 24 * 300 * (p + 2) * (cfg.warmup + cfg.draws))) < 1e-6
    big = CO.estimate(Fake({}), cfg, 200, 2500, 0)
    assert big["level"] in ("long", "very_long")
    from fluoviz_addon_mblfplus.server.results import RESULT_KIND

    class R:
        kind = RESULT_KIND
        payload = {"seconds": 1012.0, "sampler": {"warmup": 500, "draws": 500}, "model": {"K": 2, "n_dark": 0}, "data": {"n_samples": 10}, "grid": [{"n_points": 100}]}
    own = CO.estimate(Fake({"a": R()}), cfg, 10, 100, 0)
    assert own["calibration"]["source"] == "project" and own["calibration"]["n"] == 1
    assert abs(own["calibration"]["rate"] - 1000.0 / (10 * 100 * 2 * 1000)) < 1e-12

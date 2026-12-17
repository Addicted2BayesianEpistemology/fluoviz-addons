"""1.4.0: the basis chosen on the scale the model uses (``core/latent.py``, ``gpchoice`` with ``scale="latent"``).  A class shape is ``exp(amp Bl a)`` divided by its area,
so the kernel describes the log-shapes, not the data: the estimator works on the logarithms of the samples, each up to its size, with the measurement error carried through
the logarithm.  Tests: the prior class shapes of the Draws view are non-negative with unit area; the kernel and length-scales of log-shapes simulated from the model's prior
are recovered; the number of functions resolves the samples; requests of earlier versions keep the basis of 1.3.0; the routes and the methods say what was done."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from fluoviz_addon_mblfplus.core import data as D
from fluoviz_addon_mblfplus.core import gpchoice as G
from fluoviz_addon_mblfplus.core import latent as LT
from fluoviz_addon_mblfplus.core.spec import Config

from support import BASE, EM, EX, decode, load_project, make_app, project_data

WL = np.arange(250.0, 451.0, 2.0)
EMG, EXG = np.arange(300.0, 501.0, 10.0), np.arange(250.0, 401.0, 10.0)


def _domain(two):
    if two:
        ie, ix = np.meshgrid(np.arange(EMG.size), np.arange(EXG.size), indexing="ij")
        index = np.column_stack([ie.ravel(), ix.ravel()])
        return [EMG, EXG], index, np.column_stack([EMG[index[:, 0]], EXG[index[:, 1]]])
    return [WL], np.arange(WL.size)[:, None], WL[:, None]


def _log_shapes(kind, lengths, amp, two=False, n=30, seed=1):
    """Samples as the model makes a one-class sample: a size times exp(amp g) / its area, g a centred draw of the kernel (the latent basis is centred), plus the model's
    measurement error (a floor of 2 % of the median value, 3 % proportional, a knee of sharpness 0.6)."""
    axes, index, coords = _domain(two)
    m = coords.shape[0]
    w = np.full(m, 1.0 / m)
    Kt, _nu = LT.centred_kernel(kind, lengths, coords, w)
    rng = np.random.default_rng(seed)
    g = amp * (np.linalg.cholesky(Kt + 1e-9 * np.eye(m)) @ rng.standard_normal((m, n))).T
    f = np.exp(g)
    y = np.exp(rng.normal(0.0, 0.5, n))[:, None] * f / (f @ w)[:, None]
    floor = 0.02 * float(np.median(y))
    y = y + np.sqrt(LT.noise_var(y, floor, 0.03, 0.6)) * rng.standard_normal(y.shape)
    return y, axes, index, (floor, 0.03, 0.6)


@pytest.mark.parametrize("kind,lengths,amp,two", [("se", [40.0], 1.5, False), ("matern52", [25.0], 2.0, False), ("matern32", [30.0], 1.0, False),
                                                  ("se", [60.0, 40.0], 1.5, True)])
def test_latent_recovers_lengths(kind, lengths, amp, two):
    y, axes, index, noise = _log_shapes(kind, lengths, amp, two)
    ch = G.choose(y, axes, index, default_lengths=[30.0] * len(lengths), scale="latent", noise=noise)
    assert ch["scale"] == "latent" and ch["kernel"] == kind, [(c["kernel"], c["delta"]) for c in ch["candidates"]]
    assert np.allclose(ch["lengths"], lengths, rtol=0.15), ch["lengths"]
    assert 0.6 * amp < ch["latent_amp"] < 1.3 * amp                                # the amplitude of the log-shapes, in the units of the model's amp


def test_the_size_of_a_sample_does_not_matter():
    y, axes, index, noise = _log_shapes("se", [40.0], 1.5)
    a = G.choose(y, axes, index, default_lengths=[30.0], scale="latent", noise=noise)
    k = np.exp(np.linspace(-2, 2, y.shape[0]))[:, None]
    b = G.choose(y * k, axes, index, default_lengths=[30.0], scale="latent", noise=(noise[0], noise[1], noise[2]))
    assert a["kernel"] == b["kernel"] and np.allclose(a["lengths"], b["lengths"], rtol=0.1)


@pytest.mark.parametrize("two", [False, True])
def test_shape_draws_are_densities(two):
    """The Draws view shows prior class shapes as the model builds them: exp(amp Bl z) over its weighted sum, never negative, with unit area."""
    axes, index, coords = _domain(two)
    w = np.full(coords.shape[0], 1.0 / coords.shape[0])
    B, tr = G.kl_points(axes, index, w, "matern52", [40.0, 30.0][: len(axes)], 0.999, 60)
    F = G.shape_draws(B, w, 2.0, 50, seed=3)
    assert F.shape == (50, coords.shape[0]) and np.all(F >= 0) and np.all(np.isfinite(F))
    assert np.allclose(F @ w, 1.0, atol=1e-12)
    assert np.std(np.log(F), axis=1).mean() > 0.3                                  # they are shapes, not flat lines


def test_the_number_of_functions_resolves_the_samples():
    """``resolve_count``: samples in the span of the first k functions, plus the noise the priors expect, are resolved by k functions (not much fewer); white noise alone
    by none; ``raise_count`` raises the rule's number to it and says so."""
    axes, index, coords = _domain(False)
    m = coords.shape[0]
    w = np.full(m, 1.0 / m)
    B, tr = G.kl_points(axes, index, w, "se", [20.0], 0.999, 60)
    R = tr["reference"]
    rng = np.random.default_rng(0)
    k = 12
    clean = np.abs(5.0 + (R[:, :k] @ rng.standard_normal((k, 20))).T)
    noise = (0.01, 0.01, 2.0)
    y = clean + np.sqrt(LT.noise_var(clean, *noise)) * rng.standard_normal(clean.shape)
    res = G.resolve_count(y, R, noise, 1, 60)
    assert res["n"] is not None and k - 2 <= res["n"] <= k + 1, res["n"]
    i = res["counts"].index(res["n"])
    assert res["ratio"][i] <= G.MARGIN * res["limit"][i]
    tr0 = dict(tr, n=4, rule=4, source="rule", needed=4)
    B2, tr2 = G.raise_count(R, tr["spectrum"], tr0, res, 60)
    assert B2.shape[1] == res["n"] == tr2["n"] and tr2["source"] == "samples" and tr2["resolve"]["n"] == res["n"]
    B3, tr3 = G.raise_count(R, tr["spectrum"], tr0, res, 6)
    assert B3.shape[1] == 6 and tr3["source"] == "cap" and tr3["needed"] >= res["n"]
    none = G.raise_count(R, tr["spectrum"], dict(tr0, n=40), res, 60)[0]
    assert none is None                                                            # the rule already gives more: nothing changes


def test_the_noise_check_goes_through_the_exponential():
    """delta f = f delta g: the error of the truncation in the data's units is amp^2 * left * mean(y^2) per point."""
    ch = {"scale": "latent", "y2": 1.0, "sd2": 1e-4}
    nc = G.noise_check(ch, {"left": 1e-3}, 2.0)
    assert abs(nc["error_sd"] ** 2 - 4.0 * 1e-3 * 1.0) < 1e-12 and abs(nc["noise_sd"] - 1e-2) < 1e-12 and nc["above_noise"]
    assert 1e-5 <= nc["delta_noise"] <= 1e-4 / 4.0 + 1e-12                         # the share that brings 4 * delta * 1 down to 1e-4, rounded down
    assert not G.noise_check(ch, {"left": 1e-7}, 2.0)["above_noise"]


def test_earlier_requests_keep_the_basis_of_1_3_0():
    """A basis group without ``scale`` is a request (or a saved model) of an earlier version: it reads as the data scale and gives the basis of 1.3.0; the default is the
    latent scale, which adds amp_median to the key of the prepared data."""
    assert Config().basis["scale"] == "latent"
    old = Config.from_dict({"input": {"absorbance": True, "basis": {"kernel": "auto", "lengths": "auto", "energy": 0.999}}})
    assert old.basis["scale"] == "data" and Config.from_dict(old.to_dict()).basis["scale"] == "data"
    X, A, ids, meta = project_data()
    from support import ABS_WL
    new = Config.from_dict({"input": {"absorbance": True, "basis": {"scale": "data"}}})
    a = D.abs_mode(A, ABS_WL, old.grid, old.basis, [250.0, 400.0])
    b = D.abs_mode(A, ABS_WL, new.grid, new.basis, [250.0, 400.0])
    assert a[1].choice["scale"] == "data" and a[1].choice["kernel"] == b[1].choice["kernel"] and np.allclose(a[0].basis, b[0].basis)
    lat = Config.from_dict({"input": {"absorbance": True}})
    assert "amp_median" in lat.input_key() and "amp_median" not in old.input_key()


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    ws = tmp_path_factory.mktemp("ws")
    S, app, _active = make_app(ws)
    c = TestClient(app)
    load_project(S, n=16)
    return S, c


def test_the_routes_choose_on_the_latent_scale(env):
    S, c = env
    d = c.get(f"{BASE}/defaults").json()
    assert d["basis_choices"]["scale"]["default"] == "latent"
    body = {"input": {"absorbance": True}}
    ck = decode(c.post(f"{BASE}/check", json=body).json())
    for m in ck["modes"]:
        ch = m["choice"]
        assert ch["scale"] == "latent" and ch["latent_amp"] > 0 and len(ch["candidates"]) == 4
        assert m["n_basis"] >= ch["truncation"]["rule"] and ch["truncation"]["source"] in ("rule", "samples", "cap")
    assert all("log-shapes" in x["text"] for x in ck["chosen"])
    pv = decode(c.post(f"{BASE}/basis-preview?n=3", json=body).json())
    for m in pv["modes"]:
        v = m["views"]
        assert v["scale"] == "latent" and v["amp"] == 2.0
        dr = np.asarray(v["draws"], float)
        assert np.nanmin(dr) >= 0
        assert len(v["semivariogram"]) == (2 if m["two_d"] else 1) and len(v["semivariogram"][0]["curves"]) == 4


def test_the_methods_describe_the_latent_choice():
    from fluoviz_addon_mblfplus.server.methods import REF_LENK, REF_LEONARD, REF_REML, _choice_words, _rule_words, references
    ch = {"scale": "latent", "kernel": "se", "kernel_source": "chosen", "lengths_source": "fitted", "truncation": {"source": "samples", "rule": 4, "delta": 0.001}}
    w = _choice_words(ch, "60")
    assert "logarithms of the samples" in w and "Lenk 1991" in w and "Patterson and Thompson 1971" in w
    assert "resid" in _rule_words(ch) and "4" in _rule_words(ch)
    refs = references({"model": {}, "grid": [{"choice": ch}]})
    assert REF_LEONARD in refs and REF_LENK in refs and REF_REML in refs
    assert REF_LENK not in references({"model": {}, "grid": [{"choice": dict(ch, scale="data")}]})

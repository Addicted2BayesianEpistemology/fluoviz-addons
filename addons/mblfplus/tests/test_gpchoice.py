"""1.2.0: the Gaussian-process basis chosen from the data (``core/gpchoice.py``): the kernel among FluoViz's candidates, the length-scales by the marginal likelihood with
every sample on the points it has, the number of functions by the truncation rule of the MvtBLF paper (theorem D.1 checked numerically), every choice given instead, the
defaults with few samples, requests of 1.1.0, and the routes /defaults, /check, /basis-preview and the methods text.  No Stan engine is needed."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from fluoviz.analysis.fpca.kernels import KERNELS, kernel_points
from fluoviz_addon_mblfplus.core import data as D
from fluoviz_addon_mblfplus.core import gpchoice as G
from fluoviz_addon_mblfplus.core.spec import BASIS, KERNEL_CHOICES, Config, SpecError

from support import BASE, EM, EX, decode, load_project, make_app, project_data

EMG, EXG = np.arange(300.0, 451.0, 10.0), np.arange(250.0, 361.0, 10.0)            # 16 x 12 points


def _grid(drop_corner=True):
    ie, ix = np.meshgrid(np.arange(EMG.size), np.arange(EXG.size), indexing="ij")
    index = np.column_stack([ie.ravel(), ix.ravel()])
    if drop_corner:                                                               # no points below the "Rayleigh line" (emission < excitation + 30)
        index = index[EMG[index[:, 0]] >= EXG[index[:, 1]] + 30]
    return index


def _draws(kind, lengths, n=30, noise=0.02, seed=0, index=None):
    index = _grid() if index is None else index
    pts = np.column_stack([EMG[index[:, 0]], EXG[index[:, 1]]])
    K = kernel_points(kind, "separable", lengths, pts)
    L = np.linalg.cholesky(K + 1e-8 * np.eye(len(pts)))
    rng = np.random.default_rng(seed)
    Y = (L @ rng.standard_normal((len(pts), n))).T + noise * rng.standard_normal((n, len(pts))) + 3.0
    return Y, index


def test_the_candidates_are_fluoviz_kernels_and_the_request_offers_them():
    assert G.CANDIDATES == tuple(KERNELS) and set(KERNEL_CHOICES) == {"auto", *KERNELS}
    c = Config()
    assert c.basis["kernel"] == "auto" and c.basis["lengths"] == "auto" and c.basis["n_basis"] is None
    assert Config.from_dict(c.to_dict()).input_key() == c.input_key()
    with pytest.raises(SpecError, match="kernel of the EEM"):
        Config.from_dict({"input": {"basis": {"kernel": "gaussian"}}})
    with pytest.raises(SpecError, match="number of basis functions"):
        Config.from_dict({"input": {"basis": {"n_basis": 1}}})
    old = Config.from_dict({"input": {"basis": {"em_lengthscale": 25, "ex_lengthscale": 15}}})        # a request of 1.1.0: as before
    assert (old.basis["kernel"], old.basis["lengths"], old.basis["abs_lengths"]) == ("se", "given", "given")
    new = Config.from_dict({"input": {"basis": {"em_lengthscale": 25, "kernel": "auto"}}})
    assert new.basis["lengths"] == "auto"


@pytest.mark.parametrize("kind,lengths", [("se", [40.0, 30.0]), ("matern32", [60.0, 40.0])])
def test_the_kernel_and_its_length_scales_are_recovered(kind, lengths):
    Y, index = _draws(kind, lengths)
    ch = G.choose(Y, [EMG, EXG], index, default_lengths=[30.0, 20.0])
    assert ch["kernel"] == kind and ch["kernel_source"] == "chosen" and ch["lengths_source"] == "fitted", ch["candidates"]
    assert all(0.6 < f / t < 1.6 for f, t in zip(ch["lengths"], lengths)), ch["lengths"]
    assert len(ch["candidates"]) == 4 and max(c["delta"] for c in ch["candidates"]) == 0.0
    assert sorted(c["delta"] for c in ch["candidates"])[-2] < -2                      # the others clearly worse
    assert G.choice_text("fluorescence", dict(ch, truncation={"source": "rule", "n": 10, "left": 0.0009, "delta": 0.001})).startswith("The EEM:")


def test_samples_with_gaps_count_on_the_points_they_have():
    Y, index = _draws("matern52", [50.0, 30.0], n=24, seed=3)
    full = G.choose(Y, [EMG, EXG], index, kernel="matern52", default_lengths=[30.0, 20.0])
    cut = Y.copy()
    rng = np.random.default_rng(1)
    for i in range(0, 24, 2):                                                      # a region cut out of every other sample, a different one each time
        k = rng.integers(0, Y.shape[1] - 30)
        cut[i, k:k + 30] = np.nan
    gap = G.choose(cut, [EMG, EXG], index, kernel="matern52", default_lengths=[30.0, 20.0])
    assert gap["n_samples"] + gap["left_out"] == 24 and gap["n_samples"] >= 13         # the samples with gaps are not dropped (at most 10 groups)
    assert all(0.75 < a / b < 1.33 for a, b in zip(gap["lengths"], full["lengths"])), (gap["lengths"], full["lengths"])
    # a pixel missing in some samples does not disappear for all: the plain likelihood of the complete points only would see far fewer values
    lik = G.GapLikelihood(cut - np.nanmean(cut, axis=0), np.zeros((cut.shape[1], 2)))
    assert lik.n_values > np.isfinite(cut).all(axis=0).sum() * 24


def test_every_choice_can_be_given_and_few_samples_take_the_defaults():
    Y, index = _draws("se", [40.0, 30.0], n=12)
    given = G.choose(Y, [EMG, EXG], index, kernel="exp", lengths=[22.0, 11.0], default_lengths=[30.0, 20.0])
    assert (given["kernel"], given["lengths"], given["kernel_source"], given["lengths_source"]) == ("exp", [22.0, 11.0], "given", "given")
    assert [(x["kernel"], x["lengths"]) for x in given["candidates"]] == [("exp", [22.0, 11.0])] and given["amplitude"] > 0     # its amplitude and noise still fitted
    k_only = G.choose(Y, [EMG, EXG], index, lengths=[40.0, 30.0], default_lengths=[30.0, 20.0])      # the kernel chosen at given length-scales
    assert k_only["kernel_source"] == "chosen" and k_only["lengths"] == [40.0, 30.0] and k_only["kernel"] == "se"
    few = G.choose(Y[:3], [EMG, EXG], index, default_lengths=[30.0, 20.0])
    assert (few["kernel"], few["lengths"], few["kernel_source"], few["lengths_source"]) == ("se", [30.0, 20.0], "default", "default")
    assert "too few" in few["notes"][0]


def test_the_truncation_rule_is_the_relative_prior_truncation_error():
    """Theorem D.1 (supplementary material of the MvtBLF paper): with h = B_r z, z ~ N(0, I), the share of the eigenvalue sum left out by p functions equals
    E||h - P_p h||^2_W / E||h||^2_W (the weighted norm of the quadrature weights), and p is the fewest that leave out at most delta."""
    index = _grid()
    w = np.random.default_rng(0).uniform(0.5, 1.5, len(index))
    w /= w.sum()
    Bfull, tfull = G.kl_points([EMG, EXG], index, w, "matern52", [40.0, 30.0], 1.0 - 1e-12, 10_000)
    B, tr = G.kl_points([EMG, EXG], index, w, "matern52", [40.0, 30.0], 0.999, 10_000)
    lam = (Bfull ** 2 * w[:, None]).sum(axis=0)                                    # the eigenvalues (B = W^-1/2 V Xi^1/2: column norms in W are the eigenvalues)
    assert tr["rule"] == int(np.searchsorted(np.cumsum(lam) / lam.sum(), 0.999 - 1e-12) + 1) and tr["source"] == "rule"
    assert abs(tr["left"] - lam[tr["n"]:].sum() / lam.sum()) < 1e-6 and tr["left"] <= 0.001 < lam[tr["n"] - 1:].sum() / lam.sum()
    h = Bfull @ np.random.default_rng(1).standard_normal((Bfull.shape[1], 4000))
    coef = np.linalg.lstsq(np.sqrt(w)[:, None] * B, np.sqrt(w)[:, None] * h, rcond=None)[0]   # the W-orthogonal projection on the span of B
    err = (w[:, None] * (h - B @ coef) ** 2).sum(axis=0).mean() / (w[:, None] * h ** 2).sum(axis=0).mean()
    assert abs(err - tr["left"]) < 0.15 * tr["left"], (err, tr["left"])
    K = kernel_points("matern52", "separable", [40.0, 30.0], np.column_stack([EMG[index[:, 0]], EXG[index[:, 1]]]))
    assert np.abs(Bfull @ Bfull.T - K).max() < 1e-6                                 # nothing left out: B B' is the kernel
    capped = G.truncation(lam, lam.sum(), 0.999, 5)
    assert (capped["n"], capped["source"], capped["needed"]) == (5, "cap", tr["rule"])
    exact = G.truncation(lam, lam.sum(), 0.999, 5, n_basis=7)
    assert (exact["n"], exact["source"]) == (7, "given")


def test_the_legacy_basis_is_the_basis_of_1_1_0():
    """A request of 1.1.0 (squared exponential, given length-scales) gets the basis the vendored GPBasis built: the same kernel on the points, the same size."""
    import mblfplus as mp
    X, A, ids, meta = project_data()
    ie, ix = np.nonzero(np.isfinite(X).any(axis=0))
    cfg = Config.from_dict({"input": {"basis": {"em_lengthscale": 30, "ex_lengthscale": 20, "max_basis": 150}}})
    m, info, _ = D.eem_mode(X[:, ie, ix], EM, EX, (ie, ix), "RU", cfg.grid, cfg.basis)
    old = mp.GPBasis("squared_exponential", n_basis=150, energy=0.999, weights=m.weights, lengthscale=1.0).fit(m.coords / np.array([30.0, 20.0]))
    Bo = old.evaluate(m.coords / np.array([30.0, 20.0]))
    assert info.n_basis == Bo.shape[1] and info.choice["kernel"] == "se"
    assert np.abs(m.basis @ m.basis.T - Bo @ Bo.T).max() < 1e-8 * np.abs(Bo @ Bo.T).max() + 1e-10


def test_the_tensor_basis_takes_any_kernel():
    em, ex = np.arange(300.0, 401.0, 10.0), np.arange(250.0, 321.0, 10.0)
    b = D.TensorBasis(em, ex, [30.0, 20.0], 0.999999, 400, kernel="matern32")
    ie, ix = np.meshgrid(np.arange(em.size), np.arange(ex.size), indexing="ij")
    index = np.column_stack([ie.ravel(), ix.ravel()])
    pts = np.column_stack([em[index[:, 0]], ex[index[:, 1]]])
    K = kernel_points("matern32", "separable", [30.0, 20.0], pts)
    B = b.pool(index)
    assert np.abs(B @ B.T - K).max() < 1e-3 * K.max()


def test_the_modes_carry_the_choice():
    X, A, ids, meta = project_data()
    ie, ix = np.nonzero(np.isfinite(X).any(axis=0))
    cfg = Config.from_dict({"input": {"absorbance": True, "basis": {"abs_kernel": "matern52", "n_basis": 12}}})
    m, info, has = D.eem_mode(X[:, ie, ix], EM, EX, (ie, ix), "RU", cfg.grid, cfg.basis)
    assert info.n_basis == 12 and m.basis.shape[1] == 12 and info.choice["truncation"]["source"] == "given" and info.choice["kernel_source"] == "chosen"
    assert info.public()["choice"]["kernel"] in KERNELS
    from support import ABS_WL
    m2, i2, _ = D.abs_mode(A, ABS_WL, cfg.grid, cfg.basis, [250.0, 400.0])
    assert i2.choice["kernel"] == "matern52" and i2.choice["kernel_source"] == "given" and i2.choice["lengths_source"] == "fitted"
    assert i2.choice["truncation"]["source"] in ("rule", "cap") and i2.n_basis == m2.basis.shape[1]


# ----------------------------------------------------------------------------- the routes
@pytest.fixture(scope="module")
def env(tmp_path_factory):
    ws = tmp_path_factory.mktemp("ws")
    S, app, _active = make_app(ws)
    c = TestClient(app)
    load_project(S, n=16)
    return S, c


def test_the_routes_say_what_was_chosen(env):
    S, c = env
    d = c.get(f"{BASE}/defaults").json()
    assert d["basis_choices"]["kernel"]["default"] == "auto" and {o["value"] for o in d["basis_choices"]["kernel"]["options"]} == set(KERNEL_CHOICES)
    assert d["basis_counts"]["n_basis"]["default"] is None and set(d["basis"]) == set(BASIS)
    body = {"input": {"absorbance": True}}
    r = c.post(f"{BASE}/check", json=body)
    assert r.status_code == 200, r.text
    ck = decode(r.json())
    assert {x["name"] for x in ck["chosen"]} == {"fluorescence", "absorbance"} and all(x["text"] for x in ck["chosen"])
    fl = next(m for m in ck["modes"] if m["name"] == "fluorescence")
    assert fl["choice"]["kernel_source"] == "chosen" and len(fl["choice"]["candidates"]) == 4 and fl["choice"]["n_samples"] == 16
    pv = decode(c.post(f"{BASE}/basis-preview?n=3", json=body).json())
    assert next(m for m in pv["modes"] if m["name"] == "fluorescence")["kernel"] == fl["choice"]["kernel"]
    given = {"input": {"absorbance": True, "basis": {"kernel": "exp", "lengths": "given", "em_lengthscale": 40, "ex_lengthscale": 30, "n_basis": 9}}}
    g = decode(c.post(f"{BASE}/check", json=given).json())
    gf = next(m for m in g["modes"] if m["name"] == "fluorescence")
    assert (gf["choice"]["kernel"], [float(x) for x in gf["lengthscales"]], gf["n_basis"]) == ("exp", [40.0, 30.0], 9)
    assert "as given" in next(x["text"] for x in g["chosen"] if x["name"] == "fluorescence")


def test_the_methods_describe_the_choice():
    from fluoviz_addon_mblfplus.server.methods import REF_GP, _choice_words, _rule_words, references
    ch = {"kernel": "matern32", "kernel_source": "chosen", "lengths_source": "fitted", "truncation": {"source": "rule", "delta": 0.001}}
    assert "maximum marginal likelihood" in _choice_words(ch, "30, 20") and "0.1 %" in _rule_words(ch)
    assert _choice_words({}, "") == ""                                             # a model of 1.1.0 is described as before
    assert REF_GP in references({"model": {}, "grid": [{"choice": ch}]}) and REF_GP not in references({"model": {}, "grid": [{}]})


def test_the_truncation_error_is_compared_with_the_noise():
    """Theorem D.1 in absolute terms: the prior expected squared error per point is a * (share left out); with the fitted amplitude and noise the check offers the share that
    brings it down to the noise (the clean absorbance of the test data needs it, the EEM does not), and with it the basis check passes."""
    X, A, ids, meta = project_data()
    from support import ABS_WL
    cfg = Config.from_dict({"input": {"absorbance": True, "basis": {"scale": "data"}}})        # the data scale of 1.3.0 (the latent scale: test_latent.py)
    m2, i2, h2 = D.abs_mode(A, ABS_WL, cfg.grid, cfg.basis, [250.0, 400.0])
    nc = i2.choice["noise"]
    assert nc["above_noise"] and nc["error_sd"] > nc["noise_sd"] and 1e-5 <= nc["delta_noise"] < 0.001
    assert abs(nc["error_sd"] - np.sqrt(i2.choice["amplitude"] * i2.choice["truncation"]["left"])) < 1e-12
    assert "more than the noise" in G.choice_text("absorbance", i2.choice)
    better = dict(cfg.basis, energy_abs=1 - nc["delta_noise"])
    m3, i3, h3 = D.abs_mode(A, ABS_WL, cfg.grid, better, [250.0, 400.0])
    assert i3.n_basis > i2.n_basis and not i3.choice["noise"]["above_noise"]
    prep = D.finish([s for s in ids], [m3], [i3], h3, None, [], [], [cfg.noise_priors_list(2)[1]])
    assert prep.adequacy[0]["adequate"], prep.adequacy
    assert G.noise_check({}, {"left": 0.1}) == {}                                  # nothing fitted: no check
    old = Config.from_dict({"input": {"basis": {"energy": 0.99}}})                    # one share for both, as before 1.2.0
    assert old.basis["energy_abs"] == 0.99 and Config().basis["energy_abs"] == 0.999


def test_check_offers_the_smaller_share(env):
    S, c = env
    ck = decode(c.post(f"{BASE}/check", json={"input": {"absorbance": True, "basis": {"scale": "data"}}}).json())     # the data scale of 1.3.0
    sg = [x for x in ck["suggest"] if x["key"] == "energy_abs"]
    assert sg and 0.999 < sg[0]["value"] <= 0.99999 and "noise" in sg[0]["text"]
    assert not [x for x in ck["suggest"] if x["key"] == "energy"]
    ck2 = decode(c.post(f"{BASE}/check", json={"input": {"absorbance": True, "basis": {"energy_abs": sg[0]["value"], "scale": "data"}}}).json())
    assert not [x for x in ck2["suggest"] if x["key"] == "energy_abs"]


def test_the_views_of_the_choice():
    """What the page draws to judge the choice (``gpchoice.views``): the semivariogram is that of the samples as they are, with the curve of every fitted candidate starting at
    its noise; the draws are the fitted process in the basis used; the share left out falls to delta at the number the rule gives; a sample in the span of the basis has
    no residual, and white noise around such a sample has a residual close to the noise."""
    Y, index = _draws("matern52", [50.0, 40.0], n=12, noise=0.02, seed=3)
    ch = G.choose(Y, [EMG, EXG], index, default_lengths=[30.0, 20.0])
    w = np.full(index.shape[0], 1.0 / index.shape[0])
    B, tr = G.kl_points([EMG, EXG], index, w, ch["kernel"], ch["lengths"], 0.999, 200)
    spec = tr.pop("spectrum")
    ch = dict(ch, truncation=tr, noise=G.noise_check(ch, tr))
    ids = [f"S{i}" for i in range(Y.shape[0])]
    v = G.views(Y, B, [EMG, EXG], index, ch, spec, ids)
    # the semivariogram: lag 1 along the emission by hand, uncentred
    s0 = v["semivariogram"][0]
    assert s0["axis"] == "emission" and [s["axis"] for s in v["semivariogram"]] == ["emission", "excitation"]
    pos = {(int(i), int(j)): k for k, (i, j) in enumerate(index)}
    d2 = [(Y[:, pos[(i + 1, j)]] - Y[:, pos[(i, j)]]) ** 2 for (i, j) in pos if (i + 1, j) in pos]
    assert abs(s0["gamma"][0] - 0.5 * float(np.mean(d2))) < 1e-9 * s0["gamma"][0] and abs(s0["lags"][0] - 10.0) < 1e-9
    assert {c["kernel"] for c in s0["curves"]} == set(G.CANDIDATES)
    best = next(c for c in s0["curves"] if c["kernel"] == ch["kernel"])
    assert best["gamma"][0] == 0.0 and abs(best["gamma"][1] - ch["noise_variance"]) < 0.2 * ch["amplitude"]
    # the draws and the samples shown
    assert np.shape(v["draws"]) == (G.N_DRAWS, index.shape[0]) and np.shape(v["samples"]) == (G.N_SHOWN, index.shape[0]) and len(v["sample_ids"]) == G.N_SHOWN
    assert 0.3 < np.std(v["draws"]) / np.sqrt(ch["amplitude"]) < 3.0
    # the truncation: the share left out at the number used is at most delta, one fewer leaves out more
    left = 1.0 - np.asarray(v["cumulative"])
    assert v["n"] == tr["n"] == tr["rule"] and left[v["n"] - 1] <= 0.001 + 1e-12 < left[v["n"] - 2]
    # the residuals: zero for a sample in the span of the basis, about the noise for that sample plus noise
    rng = np.random.default_rng(1)
    inside = B @ rng.standard_normal(B.shape[1])
    noisy = inside + 0.05 * rng.standard_normal(inside.size)
    rms, cnt = G.residuals(np.vstack([inside, noisy]), B)
    assert rms[0] < 1e-9 and 0.8 < rms[1] / (0.05 * np.sqrt((cnt[1] - B.shape[1]) / cnt[1])) < 1.2
    assert np.all(np.isfinite(v["rms"])) and np.shape(v["expected"]) == (Y.shape[0],)


def test_the_views_follow_every_override(env):
    S, c = env
    base = {"input": {"absorbance": True}}
    a = decode(c.post(f"{BASE}/basis-preview?n=3", json=base).json())
    v = {m["name"]: m["views"] for m in a["modes"]}
    assert set(v) == {"fluorescence", "absorbance"}
    for m in a["modes"]:
        w = m["views"]
        assert w["n"] == m["n_basis"] and len(w["draws"]) == 3 and len(w["samples"]) == 3 and len(w["rms"]) == len(w["ids"])
        assert len(w["semivariogram"]) == (2 if m["two_d"] else 1) and len(w["semivariogram"][0]["curves"]) == 4
        assert np.shape(w["draws"][0]) == np.shape(m["functions"][0])                     # an image on the kept grid (EEM) or a curve (absorbance)
    given = {"input": {"absorbance": True, "basis": {"abs_kernel": "matern32", "abs_lengths": "given", "abs_lengthscale": 25, "n_basis_abs": 9, "energy": 0.99}}}
    b = decode(c.post(f"{BASE}/basis-preview?n=3", json=given).json())
    w = {m["name"]: m["views"] for m in b["modes"]}
    assert w["absorbance"]["n"] == 9 and [x["kernel"] for x in w["absorbance"]["semivariogram"][0]["curves"]] == ["matern32"]
    assert w["absorbance"]["source"] == "given" and w["absorbance"]["noise_sd"] > 0                 # a given kernel and length-scale still have their amplitude and noise fitted
    assert w["fluorescence"]["delta"] == pytest.approx(0.01) and w["fluorescence"]["n"] < v["fluorescence"]["n"]
    ck = decode(c.post(f"{BASE}/check", json=given).json())
    ab = next(m for m in ck["modes"] if m["name"] == "absorbance")["choice"]
    assert ab["kernel_source"] == "given" and ab["lengths_source"] == "given" and len(ab["candidates"]) == 1 and ab["amplitude"] > 0


def test_the_choice_runs_on_few_blas_threads():
    """1.4.0: the choice factorises hundreds of small matrices; on every core of a busy computer that took 80 s instead of 2 (the browser flow timed out)."""
    from threadpoolctl import threadpool_info
    seen = []

    @G.few_threads
    def probe():
        seen.extend(p["num_threads"] for p in threadpool_info() if p.get("user_api") == "blas")
    probe()
    assert seen and max(seen) <= G.BLAS_THREADS
    assert getattr(G.choose, "__wrapped__", None) and getattr(G.resolve_count, "__wrapped__", None) and getattr(G.views, "__wrapped__", None)

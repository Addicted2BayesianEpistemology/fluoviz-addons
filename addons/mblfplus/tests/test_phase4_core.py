"""Review items 19, 23 and 25 without FluoViz's server: the tensor-product basis, category covariates (coding, effects, contrasts, new samples), and the comparison of classes
with PARAFAC components."""
import numpy as np
import pytest

from fluoviz_addon_mblfplus.core import compare as CP
from fluoviz_addon_mblfplus.core import data as D
from fluoviz_addon_mblfplus.core import summaries as SM
from fluoviz_addon_mblfplus.core.spec import MAX_PIXELS, MAX_PIXELS_TENSOR, Config, SpecError

from support import EM, EX, project_data
from test_core import _prepared


# ----------------------------------------------------------------------------- item 25: the tensor-product basis
def test_the_tensor_basis_is_the_eigenbasis_of_the_separable_kernel_on_the_rectangle():
    em, ex = np.arange(300.0, 401.0, 10.0), np.arange(250.0, 321.0, 10.0)
    ls = [30.0, 20.0]
    b = D.TensorBasis(em, ex, ls, 0.999999, 400)
    ie, ix = np.meshgrid(np.arange(em.size), np.arange(ex.size), indexing="ij")
    index = np.column_stack([ie.ravel(), ix.ravel()])
    B = b.evaluate(index)
    pts = np.column_stack([em[index[:, 0]], ex[index[:, 1]]])
    K = np.exp(-0.5 * ((pts[:, None, 0] - pts[None, :, 0]) / ls[0]) ** 2) * np.exp(-0.5 * ((pts[:, None, 1] - pts[None, :, 1]) / ls[1]) ** 2)
    assert np.abs(B @ B.T - K).max() < 1e-3 * K.max()                # B B' is the kernel: the basis is the Karhunen-Loeve basis of the separable kernel
    small = D.TensorBasis(em, ex, ls, 0.999, 10)
    assert small.n_basis == 10 and small.truncation["needed"] > 10 and small.truncation["source"] == "cap" and np.all(np.diff(small.eigenvalues) <= 1e-15)


def test_on_the_domain_the_tensor_basis_is_the_gp_eigenbasis():
    """Below the scatter there are no points: the products are rotated into the eigenbasis of the kernel on the points (orthogonal with the quadrature weights), which is the
    basis the GP on the grid computes from the M x M matrix."""
    X, A, ids, meta = project_data()
    full = np.isfinite(X).any(axis=0)
    ie, ix = np.nonzero(full)
    cfg = Config.from_dict({"input": {"basis": {"max_basis": 40}}})
    mt, it, _ = D.eem_mode(X[:, ie, ix], EM, EX, (ie, ix), "RU", cfg.grid, cfg.basis, "tensor")
    mg, ig, _ = D.eem_mode(X[:, ie, ix], EM, EX, (ie, ix), "RU", cfg.grid, cfg.basis, "gp")
    Bt, Bg, w = mt.basis, mg.basis, mt.weights
    G = Bt.T @ (w[:, None] * Bt)
    assert np.allclose(G, np.diag(np.diag(G)), atol=1e-8 * G.max())                 # orthogonal on the domain
    assert np.all(np.diff(np.diag(G)) <= 1e-12)                                       # ordered by their eigenvalues
    assert np.abs(Bt @ Bt.T - Bg @ Bg.T).max() < 0.02 * np.abs(Bg @ Bg.T).max()       # the same kernel as the GP basis on the points
    assert it.n_basis == ig.n_basis and abs(it.captured - ig.captured) < 2e-3


def test_eem_mode_with_the_tensor_basis():
    X, A, ids, meta = project_data()
    full = np.isfinite(X).any(axis=0)
    ie, ix = np.nonzero(full)
    cfg = Config.from_dict({"input": {"eem_basis": "tensor"}})
    m, info, has = D.eem_mode(X[:, ie, ix], EM, EX, (ie, ix), "RU", cfg.grid, cfg.basis, cfg.eem_basis)
    assert info.basis_kind == "tensor" and info.public()["basis"] == "tensor" and m.basis.shape == (m.M, info.n_basis)
    prep = D.finish(ids, [m], [info], has, None, [], [], cfg.noise_priors_list(1))
    assert prep.adequacy[0]["adequate"], prep.adequacy                          # it resolves the synthetic data like the GP basis
    gp = D.eem_mode(X[:, ie, ix], EM, EX, (ie, ix), "RU", cfg.grid, cfg.basis, "gp")[1]
    assert gp.basis_kind == "gp" and gp.public()["basis"] == "gp"


def test_the_tensor_basis_takes_a_denser_grid():
    em, ex = np.arange(300.0, 300.0 + 2 * 80, 2.0), np.arange(250.0, 250.0 + 5 * 40, 5.0)        # 80 x 40 = 3200 points
    ie, ix = np.meshgrid(np.arange(em.size), np.arange(ex.size), indexing="ij")
    gi = (ie.ravel(), ix.ravel())
    Y = np.abs(np.random.default_rng(0).normal(1, 0.1, (4, gi[0].size)))
    grid = {"em_step": 1.0, "ex_step": 1.0}
    assert MAX_PIXELS < gi[0].size <= MAX_PIXELS_TENSOR
    with pytest.raises(SpecError, match="tensor-product basis"):
        D.eem_mode(Y, em, ex, gi, "", grid, Config().basis, "gp")
    m, info, _ = D.eem_mode(Y, em, ex, gi, "", grid, Config().basis, "tensor")
    assert m.M == 3200 and 0 < info.n_basis <= 60
    with pytest.raises(SpecError, match="basis of the EEM"):
        Config.from_dict({"input": {"eem_basis": "fpca"}})


def test_a_fit_on_the_tensor_basis_freezes_and_scores():
    from fakefit import fake_fit
    from fluoviz_addon_mblfplus.core import frozen as FZ
    from fluoviz_addon_mblfplus.server import payload as PL
    prep, cfg = _prepared(eem_basis="tensor", cov=False)
    fit, meta, packed = fake_fit(prep, cfg, consistent=True)
    pl, *_ = PL.assemble(prep, cfg, fit, meta, packed, 1.0)
    assert pl["grid"][0]["basis"] == "tensor" and PL.infos_from(pl)[0].basis_kind == "tensor"
    tree = FZ.model_tree(fit, PL.infos_from(pl), None, pl, list(prep.ids))
    assert np.allclose(tree["modes"][0]["basis"], fit.modes[0].basis)
    sc = FZ.Scorer(tree)
    Ys, X = FZ.training_data(fit)
    r = sc.scores(sc.terms(Ys), np.ones((prep.N, 2), bool), X)
    assert np.isfinite(r["mean"]).all()
    from fluoviz_addon_mblfplus.server.methods import methods_text

    class R:
        payload, params = pl, cfg.to_dict()
    assert "tensor-product basis" in methods_text(R)


# ----------------------------------------------------------------------------- item 23: category covariates
def test_a_category_is_coded_against_a_reference_or_to_sum_zero():
    labs = ["a", "b", "c", "a", "b", "c", "a", None]
    cov, ok = D.covariates_from({"meta:s": labs}, {"meta:s": "site"}, ["meta:s"], {"meta:s": {"coding": "reference", "reference": "b"}})
    assert ok.tolist() == [True] * 7 + [False]
    assert [c["level"] for c in cov.columns] == ["a", "c"] and cov.cats["meta:s"]["reference"] == "b"
    assert cov.raw[:7].tolist() == [[1, 0], [0, 0], [0, 1], [1, 0], [0, 0], [0, 1], [1, 0]] and np.allclose(cov.sd, 1) and np.allclose(cov.X[ok].mean(axis=0), 0)
    s, _ = D.covariates_from({"meta:s": labs}, {}, ["meta:s"], {"meta:s": {"coding": "sum"}})
    assert [c["level"] for c in s.columns] == ["a", "b"] and s.cats["meta:s"]["omitted"] == "c" and s.raw[2].tolist() == [-1, -1]
    pub = cov.public()
    xa, xb = D.level_design(pub, "meta:s", "a"), D.level_design(pub, "meta:s", "b")
    assert np.allclose(xa - xb, [1, 0])                                        # the difference of the designs is the indicator: beta is the log of the ratio
    with pytest.raises(SpecError, match="no level"):
        D.level_design(pub, "meta:s", "zz")
    with pytest.raises(SpecError, match="not one of its levels"):
        D.covariates_from({"meta:s": labs}, {}, ["meta:s"], {"meta:s": {"coding": "reference", "reference": "q"}})
    with pytest.raises(SpecError, match="at most 8"):
        D.covariates_from({"meta:s": [str(i) for i in range(12)]}, {}, ["meta:s"])
    with pytest.raises(SpecError, match="not among the covariates"):
        Config.from_dict({"input": {"covariates": [], "categories": {"meta:s": {"coding": "sum"}}}})
    c = Config.from_dict({"input": {"covariates": ["meta:s"], "categories": {"meta:s": {"coding": "sum", "reference": "a"}}}})
    assert c.categories == {"meta:s": {"coding": "sum", "reference": None}} and Config.from_dict(c.to_dict()).to_dict() == c.to_dict()


def test_new_samples_are_coded_like_the_training_samples():
    cov, _ = D.covariates_from({"meta:d": np.array([0.0, 1.0, 2.0, 3.0]), "meta:s": ["a", "b", "a", "b"]}, {"meta:s": "site", "meta:d": "dose"}, ["meta:d", "meta:s"])
    cols = cov.public()["columns"]
    raw, why = D.design_raw(cols, {"meta:d": [1.0, 2.0, None], "meta:s": ["b", "c", "a"]}, 3)
    assert raw[0].tolist() == [1.0, 1.0] and np.isnan(raw[1, 1]) and np.isnan(raw[2, 0])
    assert "'c', a level the model was not fitted with (it knows a, b)" in why[1][0] and "dose is missing" in why[2][0]
    assert D.design_raw(cols, {"meta:d": [1.0]}, 1)[1][0] == ["it has no site"]


def test_category_effects_and_contrasts_on_a_fit_without_stan():
    from fakefit import fake_fit
    from fluoviz_addon_mblfplus.server import payload as PL
    prep, cfg = _prepared(K=2, site={"coding": "reference", "reference": "b"})
    assert prep.cov.cats["meta:site"]["counts"] == [8, 16]
    fit, meta, packed = fake_fit(prep, cfg)
    pl, *_ = PL.assemble(prep, cfg, fit, meta, packed, 1.0)
    num, cat = pl["covariates"]
    assert num["kind"] == "numeric" and cat["kind"] == "category" and cat["against"] == "b" and [x["level"] for x in cat["contrasts"]] == ["a"]
    row = cat["contrasts"][0]["classes"][0]
    beta = SM.flat(fit.draws["beta"])[:, 0, 1]                                 # the column of 'a' against 'b'
    assert row["ratio"]["median"] == pytest.approx(float(np.median(np.exp(beta))), rel=1e-9)
    assert row["sets"] in ("prior", "data", "both") and row["feasible_low_band"]["q05"] <= row["feasible_high_band"]["q95"]
    pub = pl["data"]["covariates"]
    ab, ba = SM.contrast(fit, pub, "meta:site", "a", "b"), SM.contrast(fit, pub, "meta:site", "b", "a")
    assert ab["classes"][0]["ratio"]["median"] == pytest.approx(row["ratio"]["median"])
    assert ab["classes"][1]["ratio"]["median"] * ba["classes"][1]["ratio"]["median"] == pytest.approx(1.0, rel=0.05)
    avg = SM.contrast(fit, pub, "meta:site", "a", None)                        # against the average of the levels
    assert avg["b"] is None and np.isfinite(avg["classes"][0]["ratio"]["median"])
    from fluoviz_addon_mblfplus.server.methods import methods_text

    class R:
        payload, params = pl, cfg.to_dict()
    assert "0 / 1 indicators" in methods_text(R) and "reference level b" in methods_text(R)


def test_a_saved_model_codes_the_categories_of_new_samples():
    from fakefit import fake_fit
    from fluoviz_addon_mblfplus.core import frozen as FZ
    from fluoviz_addon_mblfplus.server import payload as PL
    prep, cfg = _prepared(K=2, site={"coding": "sum"})
    fit, meta, packed = fake_fit(prep, cfg, consistent=True)
    pl, *_ = PL.assemble(prep, cfg, fit, meta, packed, 1.0)
    tree = FZ.model_tree(fit, PL.infos_from(pl), pl["data"]["covariates"], pl, list(prep.ids))
    sc = FZ.Scorer(tree)
    X, why = sc.design({"meta:dose": prep.cov.raw[:3, 0].tolist(), "meta:site": ["a", "b", "zz"]}, 3)
    assert np.allclose(X[0], (np.array([prep.cov.raw[0, 0], 1.0]) - prep.cov.mean) / prep.cov.sd)
    assert np.allclose(X[1], (np.array([prep.cov.raw[1, 0], -1.0]) - prep.cov.mean) / prep.cov.sd)     # 'b' is the omitted (last) level: -1
    assert np.isnan(X[2, 1]) and "zz" in why[2][0]                             # an unknown level: the covariates of the sample are integrated out
    Ys, Xt = FZ.training_data(fit)
    r = sc.scores(sc.terms([Y[:, :3] for Y in Ys]), np.ones((3, 2), bool), X)
    assert r["known"].tolist() == [True, True, False] and np.isfinite(r["mean"]).all()


# ----------------------------------------------------------------------------- item 19: classes against PARAFAC components
def _spectra():
    em, ex = np.arange(300.0, 501.0, 10.0), np.arange(250.0, 351.0, 10.0)
    g = lambda x, c, w: np.exp(-0.5 * ((x - c) / w) ** 2)
    B = np.column_stack([g(em, 450, 40), g(em, 340, 25)])
    C = np.column_stack([g(ex, 270, 25), g(ex, 300, 20)])
    return em, ex, B, C


def test_bfp_spectra_are_matched_to_the_components_with_intervals():
    em, ex, B, C = _spectra()
    rng = np.random.default_rng(1)
    S = 50
    u = np.stack([B[:, ::-1] * np.exp(rng.normal(0, 0.02, B.shape)) for _ in range(S)])          # the classes in the other order, with a little posterior noise
    v = np.stack([C[:, ::-1] * np.exp(rng.normal(0, 0.02, C.shape)) for _ in range(S)])
    em_ref = np.arange(296.0, 520.0, 2.0)                                                        # a denser reference grid: interpolated
    ex_ref = np.arange(240.0, 361.0, 2.0)
    Bref = np.column_stack([np.interp(em_ref, em, B[:, k]) for k in range(2)])
    Cref = np.column_stack([np.interp(ex_ref, ex, C[:, k]) for k in range(2)])
    out = CP.compare_spectra(u, v, em, ex, Bref, Cref, em_ref, ex_ref, ["Class 1", "Class 2"], ["C1", "C2"])
    assert [(p["class"], p["component"]) for p in out["pairs"]] == [("Class 1", "C2"), ("Class 2", "C1")]
    assert all(p["verdict"] == "same" and p["emission"]["q05"] > 0.99 and p["value"]["q05"] <= p["value"]["median"] <= p["value"]["q95"] for p in out["pairs"])
    assert out["grid"]["interpolated"] is False and "nothing was interpolated" in out["grid"]["text"]        # the model's wavelengths are on the 2 nm grid
    assert "2 of the 2 classes are the same" in out["text"]
    far = CP.compare_spectra(u, v, em, ex, Bref[:, :1] * 0 + np.linspace(0, 1, em_ref.size)[:, None], Cref[:, :1], em_ref, ex_ref, ["Class 1", "Class 2"], ["X"])
    assert far["pairs"][0]["verdict"] in ("similar", "different") and far["unmatched_classes"]
    with pytest.raises(CP.CompareError, match="barely overlap"):
        CP.compare_spectra(u, v, em, ex, Bref, Cref, em_ref + 1000, ex_ref, ["a", "b"], ["C1", "C2"])
    assert CP.verdict(0.95) == "same" and CP.verdict(0.9) == "similar" and CP.verdict(0.5) == "different"


def test_surfaces_are_compared_with_outer_products():
    em, ex, B, C = _spectra()
    ie, ix = np.meshgrid(np.arange(em.size), np.arange(ex.size), indexing="ij")
    keep = (em[ie] > ex[ix] + 20).ravel()                                         # a domain without the scatter
    coords = np.column_stack([em[ie].ravel(), ex[ix].ravel()])[keep]
    surf = np.stack([np.outer(B[:, k], C[:, k]).ravel()[keep] for k in range(2)], axis=1)
    f = np.stack([surf * 1.0 for _ in range(10)])
    out = CP.compare_surfaces(f, coords, B, C, em, ex, ["Class 1", "Class 2"], ["C1", "C2"], [False, True])
    assert [p["component"] for p in out["pairs"]] == ["C1", "C2"] and all(p["surface"]["median"] > 0.999 for p in out["pairs"])
    assert out["pairs"][1]["empty"] and "may be empty" in out["text"] and out["grid"]["interpolated"] is False

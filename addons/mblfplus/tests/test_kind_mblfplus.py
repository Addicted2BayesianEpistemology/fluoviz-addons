"""The saved-model side without Stan (review item 14): the frozen model of a fit, the scoring against the package's ``score_posterior`` and ``predict``, the covariates that are
not known, the rules of how typical a sample is and of the reproduction, the applier on ``ApplyData`` built by hand (statuses, outputs, inspect), and the refusal of a damaged file.
The fits have made-up draws whose scores are drawn from their distribution given the data (``fakefit.fake_fit(consistent=True)``)."""
import numpy as np
import pandas as pd
import pytest

from fluoviz.analysis.frozen import ApplyData, FrozenError, SavedModel

from support import ABS_WL, EM, EX, load_project, make_app


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    from fakefit import fake_fit
    from fluoviz_addon_mblfplus.core.spec import Config
    from fluoviz_addon_mblfplus.server import payload as PL
    from fluoviz_addon_mblfplus.server import prep
    ws = tmp_path_factory.mktemp("ws")
    S, app, _ = make_app(ws)
    X, A, ids, meta = load_project(S, n=16)
    cfg = Config.from_dict({"model": {"K": 2}, "input": {"absorbance": True, "covariates": ["meta:dose"]}, "sampler": {"preset": "quick"}, "loo": False})
    prepared = prep.build(S.project, cfg)
    fit, m, packed = fake_fit(prepared, cfg, consistent=True, loo_shift=None)
    payload, variables, var_info, summary = PL.assemble(prepared, cfg, fit, m, packed, 1.0)
    return {"S": S, "X": X, "A": A, "ids": ids, "meta": meta, "cfg": cfg, "prepared": prepared, "fit": fit, "payload": payload, "variables": variables}


def _tree(w, reference=True):
    from fluoviz_addon_mblfplus.core import frozen as FZ
    from fluoviz_addon_mblfplus.kinds.freeze import tree_of
    ife = {**w["S"].project.state["corrections"]["ife"], "outside": "edge"}
    if reference:
        return tree_of(w["fit"], w["payload"], list(w["prepared"].ids), ife)
    return FZ.model_tree(w["fit"], w["prepared"].info, w["prepared"].cov, w["payload"], list(w["prepared"].ids), ife)


def test_the_frozen_model_is_small_and_float32(world):
    from fluoviz_addon_mblfplus.core import frozen as FZ
    t = _tree(world, reference=False)
    assert set(t["draws"]) >= {"Lambda", "tau", "size", "beta", "s", "Corr", "sigma0", "cv", "sharp", "lp__"} and "log_eta" not in t["draws"] and "alpha" not in t["draws"]
    assert all(v.dtype == np.float32 for v in t["draws"].values())
    assert t["draws"]["lp__"].size <= FZ.FROZEN_DRAWS
    assert FZ.frozen_size(t) < 2 * 2 ** 20                                         # a couple of MB at most on these data
    assert t["cov"]["keys"] == ["meta:dose"] and np.asarray(t["cov"]["Sx"]).shape == (1, 1)


def test_scores_and_prediction_equal_the_package(world):
    """One sample at a time, the scorer is the package's score_posterior and predict (the same draws, the same seed)."""
    from fluoviz_addon_mblfplus.core import frozen as FZ
    fit = world["fit"]
    sc = FZ.Scorer(_tree(world, reference=False))
    Ys, X = FZ.training_data(fit)
    for i in (0, 5):
        one = [Y[:, [i]] for Y in Ys]
        r = sc.scores(sc.terms(one), np.ones((1, 2), bool), X[[i]])
        ref = fit.score_posterior({d + 1: m.data[:, [i]] for d, m in enumerate(fit.modes)}, X=fit.X[[i]], level=0.9, seed=sc.seed, max_draws=FZ.FROZEN_DRAWS,
                                  n_importance=sc.n_importance)
        assert np.allclose(r["mean"][0], ref["mean"][0] * sc.ref_scale, rtol=1e-9)
        assert np.allclose(r["lower"][0], ref["lower"][0] * sc.ref_scale, rtol=1e-9) and np.allclose(r["upper"][0], ref["upper"][0] * sc.ref_scale, rtol=1e-9)
        assert np.isclose(r["log_density"][0], ref["log_density"][0], rtol=1e-9)
        use = np.array([[True, False]])
        pr = sc.predict(1, sc.terms([one[0], None]), use, X[[i]])
        pk = fit.predict(2, {1: fit.modes[0].data[:, [i]]}, X=fit.X[[i]], level=0.9, latent=False, seed=sc.seed, max_draws=FZ.FROZEN_DRAWS, n_importance=sc.n_importance)
        s2 = float(fit.modes[1].scale)
        assert np.allclose(pr["mean"][:, 0], pk["mean"][:, 0] * s2, rtol=1e-9) and np.allclose(pr["upper"][:, 0], pk["upper"][:, 0] * s2, rtol=1e-9)
    # a sample's numbers do not depend on the other samples scored with it
    both = sc.scores(sc.terms([Y[:, [0, 5]] for Y in Ys]), np.ones((2, 2), bool), X[[0, 5]])
    alone = sc.scores(sc.terms([Y[:, [5]] for Y in Ys]), np.ones((1, 2), bool), X[[5]])
    assert np.allclose(both["mean"][1], alone["mean"][0], rtol=1e-12)


def test_the_training_scores_reproduce_the_fit_within_the_tolerance(world):
    from fluoviz_addon_mblfplus.core import frozen as FZ
    t = _tree(world)
    ref = t["reference"]
    cmp = FZ.compare_with_fit(ref["scores"], ref["fit_scores"])
    assert cmp["ok"], cmp
    assert np.allclose(ref["fit_scores"], world["payload"]["scores"]["mean"])
    # the rule: a factor of two on every score is refused
    assert not FZ.compare_with_fit(ref["scores"] * 2.0, ref["fit_scores"])["ok"]
    assert FZ.compare_with_fit(ref["scores"] * 1.05, ref["fit_scores"])["ok"]
    typ = ref["typical"]
    assert set(typ) == {"fluorescence+absorbance", "fluorescence", "absorbance"}
    full = typ["fluorescence+absorbance"]
    assert not full["held_out"] and full["q01"] <= full["q05"] <= full["median"] and len(full["values"]) == 15
    assert np.isfinite(ref["abs_surprise"]).all() and np.isfinite(ref["misfit"]).all()


def test_covariates_that_are_not_known_widen_the_scores(world):
    from fluoviz_addon_mblfplus.core import frozen as FZ
    sc = FZ.Scorer(_tree(world, reference=False))
    Ys, X = FZ.training_data(world["fit"])
    terms = sc.terms(Ys)
    use = np.ones((Ys[0].shape[1], 2), bool)
    known = sc.scores(terms, use, X)
    unknown = sc.scores(terms, use, np.full_like(X, np.nan))
    assert known["known"].all() and not unknown["known"].any() and np.isfinite(unknown["mean"]).all()
    assert np.median((unknown["upper"] - unknown["lower"]) / (known["upper"] - known["lower"])) >= 0.95


def test_typical_and_the_rule_words():
    from fluoviz_addon_mblfplus.core import frozen as FZ
    lim = FZ.typical_limits(np.arange(100.0))
    assert lim["q01"] < lim["q05"] < lim["median"]
    got = FZ.judge_typical([50.0, 3.0, 0.5, np.nan, 50.0], [lim, lim, lim, lim, None])
    assert list(got) == ["inside", "unusual", "outside", "unknown", "unknown"]
    assert FZ.typical_limits([1.0, 2.0])["q05"] is None
    y = np.zeros((5, 2))
    pred = {"mean": np.zeros((5, 2)), "sd": np.ones((5, 2)), "lower": -np.ones((5, 2)) * 1.645, "upper": np.ones((5, 2)) * 1.645}
    y[:, 1] = 5.0
    z, share = FZ.surprise(y, pred)
    assert np.allclose(z, [0.0, 5.0]) and np.allclose(share, [0.0, 1.0])


def _apply_data(w, ids=None, X=None, A=None, meta=True):
    """The samples as the data recipe would hand them over (the project's own grid, the absorbance as measured)."""
    p = w["S"].project
    v = p.view(only=list(ids or w["ids"]))
    Xv = v.X if X is None else X
    wl, Aall, aids = p.abs_view(include_excluded=True)
    pos = {s: k for k, s in enumerate(aids)}
    Av = np.vstack([Aall[pos[s]] if s in pos else np.full(wl.size, np.nan) for s in v.ids]) if A is None else A
    md = w["meta"].loc[list(v.ids)] if meta else None
    return ApplyData(ids=list(v.ids), X=Xv, ex=v.ex, em=v.em, A=Av, abs_wl=wl, meta=md, units=v.units)


def _saved(w):
    from fluoviz_addon_mblfplus.kinds.freeze import pack, saved_from_frozen, tree_of
    t = tree_of(w["fit"], w["payload"], list(w["prepared"].ids), {**w["S"].project.state["corrections"]["ife"], "outside": "edge"})
    fr = pack(t, len(t["ids"]))
    fr.pop("compare")
    return saved_from_frozen(fr, "Plus model", source={"result": "mblfplus-1"})


def test_the_applier_scores_reads_and_judges(world):
    from fluoviz_addon_mblfplus.kinds import MblfplusApplier
    saved = _saved(world)
    back = SavedModel.from_zip_bytes(saved.to_zip_bytes())                          # the file travels
    ap = MblfplusApplier(back)
    d = ap.describe()
    assert d["training"]["Samples"] == 15 and "Convergence of the fit" in d["training"] and any("feasible set" in c for c in d["caveats"])
    assert any("in-sample" in c for c in d["caveats"])                              # no leave-one-out in this fit: the limits are in-sample
    names = [o["name"] for o in d["outputs"]]
    assert {"mblfplus_c1", "mblfplus_c1_sd", "mblfplus_c2_lo", "mblfplus_loo", "mblfplus_typical", "mblfplus_abs_surprise", "mblfplus_misfit", "status"} <= set(names)
    ids = [s for s in world["ids"] if s != "S03"]
    data = _apply_data(world, ids)
    out = ap.apply(data, {}, lambda f, t="": None)
    fit_ids = list(world["prepared"].ids)
    pos = [fit_ids.index(s) for s in ids]
    mine = np.asarray(out.variables["mblfplus_c1"], float)
    theirs = np.asarray(world["variables"]["mblfplus_c1"], float)[pos]
    assert np.median(np.abs(np.log(mine / theirs))) < 0.15
    assert set(out.status) <= {"ok", "outside"} and set(out.variables["mblfplus_typical"]) <= {"inside", "unusual", "outside"}
    assert np.isfinite(np.asarray(out.variables["mblfplus_abs_surprise"], float)).all()
    assert out.payload["plot"]["axes"][0]["name"] == "mblfplus_c1" and "applied to 15 new samples" in out.text
    # a sample whose EEM carries a band the classes do not have is outside
    X = data.X.copy()
    band = 40.0 * np.outer(np.exp(-0.5 * ((data.em - 380) / 12) ** 2), np.exp(-0.5 * ((data.ex - 330) / 10) ** 2))
    X[:3] = X[:3] + band[None]
    bad = ap.apply(_apply_data(world, ids, X=X), {}, lambda f, t="": None)
    assert (np.asarray(bad.variables["mblfplus_typical"])[:3] == "outside").all() and (np.asarray(bad.status)[:3] == "outside").all()
    assert any("outside what the model knows" in r for r in bad.reasons[0])
    # covariates missing from the metadata: scored all the same, and said so
    nm = ap.apply(_apply_data(world, ids, meta=False), {}, lambda f, t="": None)
    assert np.isfinite(np.asarray(nm.variables["mblfplus_c1"], float)).all() and any("covariates are not known" in r for r in nm.reasons[0])
    # a sample without its EEM: only the absorbance, said so; nothing at all: unusable
    X2 = data.X.copy()
    X2[0] = np.nan
    A2 = data.A.copy()
    A2[1] = np.nan
    X2[1] = np.nan
    part = ap.apply(_apply_data(world, ids, X=X2, A=A2), {}, lambda f, t="": None)
    assert part.status[1] == "unusable" and part.variables["mblfplus_measured"][0] == "absorbance" and any("only its absorbance" in r for r in part.reasons[0])
    with pytest.raises(FrozenError):
        ap.apply(data, {"limit": "90"}, lambda f, t="": None)


def test_inspect_shows_the_data_the_fit_and_the_class_parts(world):
    from fluoviz_addon_mblfplus.kinds import MblfplusApplier
    ap = MblfplusApplier(_saved(world))
    data = _apply_data(world, [s for s in world["ids"] if s != "S03"])
    ins = ap.inspect(data, {}, 2)
    assert {"measured", "fitted", "residual", "class1", "class2"} <= set(ins["images"]) and ins["signed"] == ["residual"]
    assert ins["images"]["measured"].shape == (EM.size, EX.size)
    meas = ins["images"]["measured"]
    ok = np.isfinite(meas)
    assert ok.mean() > 0.3 and np.allclose(meas[ok], data.X[2][ok], rtol=1e-12)          # a 10 nm grid: every pixel is a point of the model
    c = ins["curves"]
    assert c["label"] == "Absorbance" and [s["name"] for s in c["series"]][:3] == ["Measured", "The classes", "Predicted from the EEM"]
    assert "Scores:" in ins["text"]


def test_a_damaged_or_foreign_model_is_refused_plainly(world):
    from fluoviz_addon_mblfplus.kinds import MblfplusApplier
    saved = _saved(world)
    bad = SavedModel(kind="mblfplus", title="x", meta={**saved.meta, "model": {"version": 99}})
    with pytest.raises(FrozenError, match="damaged"):
        MblfplusApplier(bad)
    data = _apply_data(world, ["S00", "S01"])
    other = ApplyData(ids=data.ids, X=data.X[:, ::2], ex=data.ex, em=data.em[::2], A=data.A, abs_wl=data.abs_wl)
    with pytest.raises(FrozenError, match="wavelength grid"):
        MblfplusApplier(saved).apply(other, {}, lambda f, t="": None)

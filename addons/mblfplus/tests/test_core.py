"""The numerics of the add-on without FluoViz's server: the grid, the modes, the checks of the settings, the summaries on a hand-made fit."""
import numpy as np
import pytest

from fluoviz_addon_mblfplus.core import data as D
from fluoviz_addon_mblfplus.core.spec import Config, SpecError

from support import EM, EX, project_data


def test_pick_axis_keeps_the_spacing():
    ax = np.arange(250.0, 401.0, 2.0)
    k = D.pick_axis(ax, 10.0)
    assert ax[k][0] == 250.0 and np.allclose(np.diff(ax[k]), 10.0)
    assert D.pick_axis(ax, 1.0).size == ax.size


def test_config_refuses_plainly():
    with pytest.raises(SpecError, match="Dark classes"):
        Config.from_dict({"model": {"n_dark": 1}})
    with pytest.raises(SpecError, match="slack"):
        Config.from_dict({"model": {"slack": True}})
    with pytest.raises(SpecError, match="Unknown setting"):
        Config.from_dict({"model": {"Kk": 2}})
    c = Config.from_dict({"model": {"kind": "bfp"}})
    assert c.link == "free"                                    # no absorbance: nothing to link to
    assert Config.from_dict(c.to_dict()).to_dict() == c.to_dict()


def _modes(absorbance=False):
    X, A, ids, meta = project_data()
    full = np.isfinite(X).any(axis=0)
    ie, ix = np.nonzero(full)
    Y = X[:, ie, ix]
    cfg = Config.from_dict({"input": {"absorbance": absorbance}})
    m, info, has = D.eem_mode(Y, EM, EX, (ie, ix), "RU", cfg.grid, cfg.basis)
    return X, A, ids, meta, cfg, m, info, has


def test_eem_mode_and_basis_resolve_the_data():
    X, A, ids, meta, cfg, m, info, has = _modes()
    assert m.M == int(np.isfinite(X).any(axis=0).sum()) and has.all()
    img = info.embed(np.arange(m.M, dtype=float))
    assert img.shape == (EM.size, EX.size) and np.isnan(img[0, -1])           # below the Rayleigh line: no point
    prep = D.finish(ids, [m], [info], has, None, [], [])
    assert prep.modes[0].scale > 0 and abs(np.sqrt(np.nanmean(prep.modes[0].data ** 2)) - 1) < 1e-9
    a = prep.adequacy[0]
    assert a["adequate"], a


def test_a_basis_too_smooth_is_reported():
    X, A, ids, meta = project_data()
    full = np.isfinite(X).any(axis=0)
    ie, ix = np.nonzero(full)
    cfg = Config.from_dict({"input": {"basis": {"em_lengthscale": 200, "ex_lengthscale": 200}}})
    m, info, has = D.eem_mode(X[:, ie, ix], EM, EX, (ie, ix), "RU", cfg.grid, cfg.basis)
    prep = D.finish(ids, [m], [info], has, None, [], [])
    assert not prep.adequacy[0]["adequate"]


def test_too_many_points_are_refused():
    em = np.arange(3000.0)
    with pytest.raises(SpecError, match="spacing"):
        D.eem_mode(np.zeros((3, 3000)), em, np.array([1.0]), (np.arange(3000), np.zeros(3000, int)), "", {"em_step": 1, "ex_step": 1}, Config().basis)


def test_covariates_are_standardised_and_checked():
    vals = {"meta:a": np.array([1.0, 2.0, 3.0, np.nan]), "meta:b": np.array([1.0, 1.0, 1.0, 1.0])}
    cov, ok = D.covariates_from(vals, {}, ["meta:a"])
    assert ok.tolist() == [True, True, True, False] and abs(cov.X[:3].mean()) < 1e-12
    with pytest.raises(SpecError, match="same value"):
        D.covariates_from(vals, {}, ["meta:b"])
    cov, ok = D.covariates_from({"meta:c": ["x", "y", "z", None]}, {}, ["meta:c"])           # text is a category (1.1.0): two indicator columns against 'x'
    assert ok.tolist() == [True, True, True, False] and [c["level"] for c in cov.columns] == ["y", "z"]
    with pytest.raises(SpecError, match="at least 2"):                                       # one sample per level
        D.check_levels(cov)


def test_absorbance_mode_takes_the_range():
    X, A, ids, meta = project_data()
    from support import ABS_WL
    cfg = Config.from_dict({"input": {"absorbance": True}})
    m, info, has = D.abs_mode(A, ABS_WL, cfg.grid, cfg.basis, [250.0, 400.0])
    assert info.axes[0][0] == 250.0 and info.axes[0][-1] <= 400.0 and has.all()


# ----------------------------------------------------------------------------- 1.1.0: the settings
def test_noise_prior_defaults_are_the_package_presets():
    import mblfplus as mp
    from fluoviz_addon_mblfplus.core.spec import NOISE_PRIORS
    for mode, keys in NOISE_PRIORS.items():
        assert {k: v[0] for k, v in keys.items()} == pytest.approx(mp.NOISE_PRESETS[mode]), mode


def test_new_settings_are_checked_plainly():
    c = Config.from_dict({"model": {"kind": "bfp", "slack": True, "deviation": True, "bfp": {"slack_scale": 0.1, "h_n_basis": 6, "emission_lengthscale": 25},
                                    "priors": {"lkj_eta": 4, "b_size": 0.5, "nu": 5}, "noise_priors": {"fluorescence": {"cv": 0.05}}},
                          "input": {"absorbance": True}})
    assert c.deviation and c.bfp["slack_scale"] == 0.1 and c.bfp["h_n_basis"] == 6 and c.bfp["excitation_lengthscale"] is None
    assert c.priors["lkj_eta"] == 4 and c.noise_priors["fluorescence"]["cv"] == 0.05 and c.noise_priors["fluorescence"]["sharp"] == 0.6
    assert Config.from_dict(c.to_dict()).to_dict() == c.to_dict()
    with pytest.raises(SpecError, match="Kasha"):
        Config.from_dict({"model": {"kind": "bfp", "deviation": True}})                       # no absorbance
    with pytest.raises(SpecError, match="Kasha"):
        Config.from_dict({"model": {"kind": "bfp", "deviation": True, "link": "free"}, "input": {"absorbance": True}})
    with pytest.raises(SpecError, match="Kasha"):
        Config.from_dict({"model": {"kind": "mvtblf_plus", "deviation": True}, "input": {"absorbance": True}})
    with pytest.raises(SpecError, match="whole number"):
        Config.from_dict({"model": {"kind": "bfp", "bfp": {"slack_n_basis": 2.5}}})
    with pytest.raises(SpecError, match="between"):
        Config.from_dict({"model": {"noise_priors": {"absorbance": {"cv": 5}}}})
    with pytest.raises(SpecError, match="Unknown setting"):
        Config.from_dict({"model": {"noise_priors": {"fluorescence": {"floor_raw": 0.1}}}})        # the fluorescence floor is relative
    with pytest.raises(SpecError, match="between"):
        Config.from_dict({"model": {"priors": {"lkj_eta": 0}}})
    old = Config.from_dict({"model": {"kind": "bfp", "K": 2, "n_dark": 0, "noise": "smooth_max", "link": "free", "slack": False, "priors": {"b_tau": 0.02}}})
    assert old.bfp["slack_scale"] == 0.25 and not old.deviation                                  # a request of 1.0.0 still reads


def test_engine_job_passes_the_settings_to_the_package():
    from fluoviz_addon_mblfplus import engine_job as J
    from fluoviz_addon_mblfplus.core.fitting import job_input
    c = Config.from_dict({"model": {"kind": "bfp", "K": 2, "slack": True, "deviation": True, "bfp": {"slack_scale": 0.1, "h_scale": 0.3, "slack_n_basis": 4},
                                    "priors": {"lkj_eta": 3, "b_size": 0.5, "nu": 4}, "noise_priors": {"absorbance": {"cv": 0.01}}}, "input": {"absorbance": True}})
    X, A, ids, meta, cfg, m, info, has = _modes(True)
    from support import ABS_WL
    m2, i2, has2 = D.abs_mode(A, ABS_WL, cfg.grid, cfg.basis, [250.0, 400.0])
    prep = D.finish(ids, [m, m2], [info, i2], has & has2, None, [], [])
    inp, _ = job_input(prep, c)
    model = J.make_model(inp)
    assert type(model).__name__ == "BFP" and model.slack and model.deviation and model.slack_scale == 0.1 and model.h_scale == 0.3 and model.slack_n_basis == 4
    assert model.priors["lkj_eta"] == 3 and model.priors["b_size"] == 0.5 and model.priors["nu"] == 4
    assert model.noise_priors[1]["cv"] == 0.01 and model.noise_priors[0]["floor_rel"] == 0.02
    mv = J.make_model({**inp, "kind": "mvtblf_plus", "bfp": None})
    assert type(mv).__name__ == "MvtBLFPlus" and mv.priors["lkj_eta"] == 3
    old = {k: v for k, v in inp.items() if k not in ("deviation", "bfp", "noise_priors")}
    old["priors"] = {k: inp["priors"][k] for k in ("a_tau", "b_tau", "sigma_beta", "amp_median")}
    assert J.make_model(old).noise_priors is None                                              # an input.json of 1.0.0
    assert set(J.versions()) >= {"mblfplus", "bfp", "numpy", "python"}


def test_the_basis_says_how_many_functions_it_needs():
    X, A, ids, meta = project_data()
    full = np.isfinite(X).any(axis=0)
    ie, ix = np.nonzero(full)
    cfg = Config.from_dict({"input": {"basis": {"em_lengthscale": 30, "ex_lengthscale": 20}}})          # given length-scales (a request of 1.1.0): the cap of 60 binds
    m, info, has = D.eem_mode(X[:, ie, ix], EM, EX, (ie, ix), "RU", cfg.grid, cfg.basis)
    assert info.choice["kernel"] == "se" and info.choice["lengths_source"] == "given"
    assert info.at_cap and info.needed > info.n_basis == cfg.basis["max_basis"]
    bigger = dict(cfg.basis, max_basis=info.needed)
    full = np.isfinite(X).any(axis=0)
    ie, ix = np.nonzero(full)
    m2, info2, _ = D.eem_mode(X[:, ie, ix], EM, EX, (ie, ix), "RU", cfg.grid, bigger)
    assert not info2.at_cap and info2.n_basis == info.needed
    prep = D.finish(ids, [m], [info], has, None, [], [])
    a = prep.adequacy[0]
    assert a["n_basis"] == info.n_basis and a["n_points"] == m.M and a["name"] == "fluorescence"
    assert any(f"{info.needed} functions" in n for n in prep.notes)


# ----------------------------------------------------------------------------- 1.1.0: the readings of a fit
def test_what_sets_the_interval_compares_intervals():
    from fluoviz_addon_mblfplus.core.summaries import what_sets
    b = lambda lo, md, hi: {"q05": lo, "median": md, "q95": hi}                                      # noqa: E731
    assert what_sets(b(0.5, 1.0, 2.0), b(0.8, 0.9, 1.0), b(1.2, 1.4, 1.6)) == "data"              # the interval covers the whole range
    assert what_sets(b(1.1, 1.2, 1.3), b(0.8, 0.9, 1.0), b(1.5, 1.6, 1.8)) == "prior"             # the range reaches beyond on both sides
    assert what_sets(b(0.96, 1.2, 1.41), b(1.1, 1.17, 1.25), b(1.9, 2.01, 2.2)) == "both"         # the case of the review: out below, inside above
    assert what_sets(b(0.9, 1.0, 1.1), b(0.85, 0.95, 0.99), b(1.05, 1.15, 1.2)) == "both"         # not clearly apart
    assert what_sets(b(float("nan"), 1, 2), b(1, 1, 1), b(1, 1, 1)) == "unknown"


def test_slack_verdict_rule():
    from fluoviz_addon_mblfplus.core.summaries import slack_verdict
    b = lambda lo, md, hi: {"q05": lo, "median": md, "q95": hi}                                      # noqa: E731
    assert slack_verdict(b(0.0, 0.005, 0.02), b(0.01, 0.03, 0.08), 0.25)["level"] == "one"
    assert slack_verdict(b(0.05, 0.15, 0.3), b(0.1, 0.3, 0.5), 0.25)["level"] == "group"
    assert slack_verdict(b(0.0, 0.03, 0.12), b(0.02, 0.1, 0.3), 0.25)["level"] == "undecided"
    assert "MvtBLF+" in slack_verdict(b(0.05, 0.15, 0.3), b(0.1, 0.3, 0.5), 0.25)["text"]


def _prepared(absorbance=True, cov=True, kind="mvtblf_plus", K=2, eem_basis="gp", site=None, **model):
    from support import ABS_WL
    X, A, ids, meta = project_data()
    cfg = Config.from_dict({"model": {"kind": kind, "K": K, **model}, "input": {"absorbance": absorbance, "eem_basis": eem_basis}})
    full = np.isfinite(X).any(axis=0)
    ie, ix = np.nonzero(full)
    m, info, has = D.eem_mode(X[:, ie, ix], EM, EX, (ie, ix), "RU", cfg.grid, cfg.basis, cfg.eem_basis)
    modes, infos = [m], [info]
    if absorbance:
        m2, i2, has2 = D.abs_mode(A, ABS_WL, cfg.grid, cfg.basis, [250.0, 400.0])
        modes.append(m2)
        infos.append(i2)
        has = has & has2
    c = None
    if cov:
        vals, keys = {"meta:dose": meta["dose"].to_numpy(float)}, ["meta:dose"]
        if site is not None:                                         # site: the coding of the category meta:site ({"coding", "reference"})
            vals["meta:site"], keys = meta["site"].tolist(), keys + ["meta:site"]
        c, ok = D.covariates_from(vals, {"meta:site": "site"}, keys, {"meta:site": site} if site else None)
        has = has & ok
    return D.finish(ids, modes, infos, has, c, [], [], cfg.noise_priors_list(len(modes))), cfg


def test_summaries_of_a_fit_without_stan():
    from fakefit import fake_fit
    from fluoviz_addon_mblfplus.server import payload as PL
    prep, cfg = _prepared(K=3, n_dark=1)
    fit, meta, packed = fake_fit(prep, cfg, empty=True)
    pl, var, vi, summ = PL.assemble(prep, cfg, fit, meta, packed, 1.0)
    cls = pl["classes"]
    assert [c["empty"] for c in cls] == [False, False, True, False]                            # the tiny class, and the only dark class is never flagged
    assert pl["use"]["used"] == 2 and pl["use"]["K"] == 3 and "2 of the 3" in pl["use"]["text"] and "Class 3" in pl["use"]["text"]
    assert any(c["id"] == "empty-class" for c in pl["caveats"]) and any(c["id"] == "empty-class" for c in vi["mblfplus_c3"]["caveats"])
    assert cls[3]["mean_score"]["units"] == "absorbance" and cls[0]["mean_score"]["units"] == "RU"
    assert vi["mblfplus_c1"]["units"] == "RU" and vi["mblfplus_d1"]["units"] == "absorbance" and vi["mblfplus_misfit"]["units"]
    C = pl["correlation"]
    assert np.asarray(C["mean"]).shape == (4, 4) and np.allclose(np.diag(np.asarray(C["mean"])), 1) and np.all((np.asarray(C["prob_positive"]) >= 0) & (np.asarray(C["prob_positive"]) <= 1))
    row = pl["covariates"][0]["classes"][0]
    assert row["sets"] in ("prior", "data", "both") and row["feasible_low_band"]["q05"] <= row["feasible_low_band"]["q95"]
    assert row["feasible_low"] == pytest.approx(row["feasible_low_band"]["median"])
    assert pl["sampler"]["keep"] == cfg.keep and pl["versions"]["addon"] == "1.4.0" and pl["versions"]["cmdstan"] == "2.36.0" and pl["versions"]["seed"] == cfg.seed
    assert summ["versions"] == pl["versions"] and summ["classes_used"] == 2
    ci = pl.get("component_images")
    if ci is not None:                                                                          # (FluoViz on the path)
        assert np.asarray(ci["images"]).shape == (3, len(prep.info[0].axes[0]), len(prep.info[0].axes[1])) and ci["score_vars"] == ["mblfplus_c1", "mblfplus_c2", "mblfplus_c3"]
        assert ci["kind"] == "nonnegative"


def test_bfp_slack_and_deviation_without_stan():
    from fakefit import fake_fit
    from fluoviz_addon_mblfplus.server import payload as PL
    prep, cfg = _prepared(kind="bfp", slack=True, deviation=True)
    fit, meta, packed = fake_fit(prep, cfg)
    pl, *_ = PL.assemble(prep, cfg, fit, meta, packed, 1.0)
    c = pl["classes"][0]
    assert c["sigma_r"]["prior_scale"] == 0.25 and c["slack_verdict"]["level"] in ("one", "group", "undecided")
    assert np.asarray(c["deviation"]["median"]).shape == (len(prep.info[1].axes[0]),) and c["deviation"]["rms"]["median"] >= 0
    assert pl["deviation"]["sigma_h"]["median"] > 0 and pl["deviation"]["scale"] == 0.25
    assert pl["model"]["deviation"] and pl["model"]["bfp"]["slack_scale"] == 0.25


def test_a_failed_fit_keeps_its_report(tmp_path):
    import json
    from fluoviz_addon_mblfplus.core import engine as E
    from fluoviz_addon_mblfplus.core import fitting as F
    job = tmp_path / "fit-1"
    job.mkdir()
    (job / "error.json").write_text(json.dumps({"message": "The fit failed: boom", "detail": "Traceback\n  File x\nValueError: boom in the sampler"}))
    (job / "input.json").write_text(json.dumps({"kind": "bfp"}))
    err = F.failed(E.EngineError("The fit failed: boom", "Traceback\n  File x\nValueError: boom in the sampler"), job, tmp_path)
    assert "Technical detail: ValueError: boom in the sampler" in str(err) and "failed-fit-1.json" in str(err)
    rep = json.loads((tmp_path / "failed-fit-1.json").read_text())
    assert rep["input.json"]["kind"] == "bfp" and "boom" in rep["detail"]
    for i in range(F.KEEP_FAILED + 3):
        j = tmp_path / f"fit-x{i}"
        j.mkdir()
        F.failed(E.EngineError("x"), j, tmp_path)
    assert len(list(tmp_path.glob("failed-*.json"))) == F.KEEP_FAILED


def test_stop_all_stops_the_engine_processes():
    import subprocess
    import sys
    from fluoviz_addon_mblfplus.core import engine as E
    proc = subprocess.Popen([sys.executable, "-c", "import time; print('x', flush=True); time.sleep(60)"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    import threading
    t = threading.Thread(target=lambda: E._pump(proc, lambda ln: None, None), daemon=True)
    t.start()
    import time
    for _ in range(50):
        if E._RUNNING:
            break
        time.sleep(0.05)
    assert E.stop_all() == 1
    proc.wait(timeout=10)
    t.join(timeout=10)
    assert proc.returncode != 0 and not E._RUNNING


def test_methods_cite_published_work_only():
    from types import SimpleNamespace
    from fluoviz_addon_mblfplus.server.methods import methods_text, references
    from fakefit import fake_fit
    from fluoviz_addon_mblfplus.server import payload as PL
    prep, cfg = _prepared(kind="bfp", slack=True)
    fit, meta, packed = fake_fit(prep, cfg)
    pl, *_ = PL.assemble(prep, cfg, fit, meta, packed, 1.0)
    r = SimpleNamespace(payload=pl, params=cfg.to_dict(), id="mblfplus-1")
    txt, refs = methods_text(r), references(pl)
    assert "BFP" in txt and "Kasha-Vavilov" in txt and "CmdStan 2.36.0" in txt and "dose" in txt and "slack" in txt
    assert any("Carpenter" in x for x in refs) and any("Murphy" in x for x in refs) and any("Lakowicz" in x for x in refs) and any("Bhattacharya" in x for x in refs)
    assert not any("Ursino" in x or "manuscript" in x or "report" in x.lower() for x in refs)
    assert "—" not in txt and not any("—" in x for x in refs)


# ----------------------------------------------------------------------------- 1.1.0 (review items 11 to 13): the leave-one-out, the scan, the stability
def test_the_leave_one_out_option_is_checked_and_reaches_the_engine():
    from fluoviz_addon_mblfplus.core.fitting import job_input
    from fluoviz_addon_mblfplus.core.spec import LOO_DEFAULT, LOO_DRAWS, LOO_IMPORTANCE
    assert Config.from_dict({}).loo is LOO_DEFAULT["standard"] and Config.from_dict({"sampler": {"preset": "quick"}}).loo is LOO_DEFAULT["quick"]
    assert Config.from_dict({"loo": False}).loo is False and Config.from_dict({"loo": None, "sampler": {"preset": "thorough"}}).loo is True
    with pytest.raises(SpecError, match="leave-one-out"):
        Config.from_dict({"loo": "yes"})
    c = Config.from_dict({"loo": False})
    assert Config.from_dict(c.to_dict()).loo is False
    prep, cfg = _prepared(cov=False)
    inp, _ = job_input(prep, cfg)
    assert inp["loo"] == {"max_draws": LOO_DRAWS, "n_importance": LOO_IMPORTANCE}
    cfg.loo = False
    assert job_input(prep, cfg)[0]["loo"] is None


def test_the_engine_computes_the_leave_one_out_with_the_package():
    """``engine_job.leave_one_out`` on a fit with made-up draws: the package's PSIS-LOO (numpy only, no Stan), every sample held out."""
    from fakefit import fake_fit
    from fluoviz_addon_mblfplus import engine_job as J
    prep, cfg = _prepared(cov=False)
    fit, _meta, _packed = fake_fit(prep, cfg)
    out = J.leave_one_out(fit, {"max_draws": 20, "n_importance": 8}, 1)
    assert "error" not in out, out
    assert len(out["pointwise"]) == len(out["pareto_k"]) == prep.N and np.isfinite(out["elpd"]) and out["se"] > 0
    assert out["n_draws"] == 20 and out["n_importance"] == 8 and np.isclose(sum(out["pointwise"]), out["elpd"])
    broken = J.leave_one_out(fit, {"max_draws": 20, "n_importance": -1}, 1)
    assert "error" in broken and broken["error"].startswith("The leave-one-out could not be computed")


def test_the_leave_one_out_becomes_variables_and_words():
    from fakefit import fake_fit
    from fluoviz_addon_mblfplus.core import choice as CH
    from fluoviz_addon_mblfplus.server import payload as PL
    prep, cfg = _prepared(cov=False)
    fit, meta, packed = fake_fit(prep, cfg)
    pl, var, vi, summ = PL.assemble(prep, cfg, fit, meta, packed, 1.0)
    lo = pl["loo"]
    assert lo["n_bad"] == 1 and "1 of the 24 samples has a Pareto k above 0.7" in lo["text"]
    nv = CH.n_values(fit)
    assert np.allclose(lo["per_value"], np.asarray(meta["loo"]["pointwise"]) / nv) and np.all(nv > 0)
    assert np.allclose(var["mblfplus_loo"], lo["per_value"]) and np.allclose(var["mblfplus_pareto_k"], meta["loo"]["pareto_k"])
    assert vi["mblfplus_loo"]["units"].startswith("log density per measured value") and vi["mblfplus_pareto_k"]["units"]
    assert {c["id"] for c in vi["mblfplus_loo"]["caveats"]} == {"relative-outlier", "loo-plug-in"}
    assert summ["elpd_loo"] == pytest.approx(meta["loo"]["elpd"])
    assert pl["chains"]["agree"] and len(pl["chains"]["min"]) == cfg.K
    f2, m2, p2 = fake_fit(prep, cfg, loo_shift=None)
    pl2, var2, _vi2, _s2 = PL.assemble(prep, cfg, f2, m2, p2, 1.0)
    assert pl2["loo"] is None and "mblfplus_loo" not in var2
    failed = CH.loo_summary({"error": "The leave-one-out could not be computed: boom"})
    assert failed["error"] and "misfit" in failed["text"]


def test_chains_on_different_solutions_are_found():
    from fakefit import fake_fit
    from fluoviz_addon_mblfplus.core import choice as CH
    prep, cfg = _prepared(cov=False, K=2)
    fit, _m, _p = fake_fit(prep, cfg)
    assert CH.chain_agreement(fit)["agree"]
    rng = np.random.default_rng(5)
    lam = fit.draws["Lambda"]
    lam[1] = rng.normal(0, 1, lam.shape[2:])[None] + 0.01 * rng.normal(0, 1, lam[1].shape)        # the second chain elsewhere
    ag = CH.chain_agreement(fit)
    assert not ag["agree"] and min(ag["min"]) < CH.SAME and "different shapes" in ag["text"]


def test_classes_are_matched_across_seeds():
    from fakefit import fake_fit
    from fluoviz_addon_mblfplus.core import choice as CH
    prep, cfg = _prepared(cov=False, K=3)
    fit, _m, _p = fake_fit(prep, cfg)
    sig = CH.class_signature(fit)
    perm = np.array([2, 0, 1])
    p, cong = CH.match_fits(sig, sig[..., perm], fit.groups)
    assert np.array_equal(perm[p], np.arange(3)) and np.allclose(cong, 1.0)
    st = CH.seed_stability([sig, sig[..., perm]], fit.groups, ["Class 1", "Class 2", "Class 3"])
    assert st["level"] == "good" and st["min"] == pytest.approx(1.0) and all(c["level"] == "good" for c in st["classes"])
    other, _m2, _p2 = fake_fit(prep, cfg, seed=9)                                            # other made-up shapes: not reproduced
    st2 = CH.seed_stability([sig, CH.class_signature(other)], fit.groups, ["Class 1", "Class 2", "Class 3"])
    assert st2["level"] in ("warning", "critical") and st2["min"] < CH.SAME


def test_the_feasible_width_is_zero_for_one_class():
    from fakefit import fake_fit
    from fluoviz_addon_mblfplus.core import choice as CH
    prep, cfg = _prepared(cov=False, K=1)
    fit, _m, _p = fake_fit(prep, cfg)
    assert CH.feasible_width(fit)["median"] == 0.0
    cfg.K = 2
    fit2, _m, _p = fake_fit(prep, cfg)
    w = CH.feasible_width(fit2)
    assert w["median"] >= 0 and w["q05"] <= w["median"] <= w["q95"] and w["pair"] is not None and "measurement error" in w["text"]
    assert 0 <= w["strict_median"] <= w["median"]                                     # 1.4.0: the strict bound of exact non-negativity is the narrower one


def test_the_scan_request_is_checked_and_planned():
    from fluoviz_addon_mblfplus.core.spec import MAX_SCAN_FITS, ScanSpec
    sp = ScanSpec.from_dict({"request": {"model": {"kind": "bfp", "slack": True}, "sampler": {"preset": "quick"}, "seed": 5, "title": "x", "replace": "mblfplus-1"},
                             "kinds": ["bfp", "mvtblf_plus"], "K_min": 1, "K_max": 2, "seeds": 2})
    plan = sp.plan()
    assert [(k, K, j) for k, K, j, _c in plan] == [("bfp", 1, 0), ("bfp", 1, 1), ("mvtblf_plus", 1, 0), ("mvtblf_plus", 1, 1), ("bfp", 2, 0), ("bfp", 2, 1),
                                                   ("mvtblf_plus", 2, 0), ("mvtblf_plus", 2, 1)]
    cfgs = {(k, K, j): c for k, K, j, c in plan}
    assert cfgs[("bfp", 2, 1)].slack and cfgs[("bfp", 2, 1)].seed == 6 and not cfgs[("mvtblf_plus", 2, 0)].slack
    assert all(c.loo and c.title == "" and c.chains == 2 and c.warmup == 300 for c in cfgs.values())
    assert ScanSpec.from_dict({}).kinds == ["mvtblf_plus"] and (ScanSpec.from_dict({}).K_min, ScanSpec.from_dict({}).K_max) == (1, 3)
    assert ScanSpec.from_dict(sp.to_dict()).to_dict() == sp.to_dict()
    for bad, words in [({"kinds": ["pca"]}, "kinds"), ({"K_min": 3, "K_max": 2}, "at least the smallest"), ({"K_max": 9}, "between 1 and 5"),
                       ({"seeds": 0}, "seeds"), ({"kinds": ["bfp", "mvtblf_plus"], "K_min": 1, "K_max": 5, "seeds": 3}, f"at most {MAX_SCAN_FITS}"), ({"K": 2}, "Unknown setting")]:
        with pytest.raises(SpecError, match=words):
            ScanSpec.from_dict(bad)


def test_the_choice_and_its_checklist_on_made_up_fits():
    from fakefit import fake_fit
    from fluoviz_addon_mblfplus.core import choice as CH
    from fluoviz_addon_mblfplus.server.scanjob import row_of
    prep, cfg = _prepared(cov=False, K=1)
    rows = []
    for K, shift in [(1, -60.0), (2, 0.0), (3, 0.5)]:
        cfg.K = K
        fit, meta, _p = fake_fit(prep, cfg, seed=K, loo_shift=shift, empty=K == 3)
        rows.append(row_of(fit, meta, "mvtblf_plus", K, 0, 1, 2.0))
    ch = CH.choose(rows)
    assert ch["best"] == "mvtblf_plus-3" and ch["chosen"] == "mvtblf_plus-2" and "one-standard-error rule" in ch["text"]
    d = {x["key"]: x for x in ch["table"]}
    assert d["mvtblf_plus-3"]["elpd_diff"] == 0 and d["mvtblf_plus-1"]["elpd_diff"] < -500 and not d["mvtblf_plus-1"]["within_one_se"]
    ck = CH.checklist(rows, ch, prep.N)
    st = {i["id"]: i["status"] for i in ck["items"]}
    assert st["simpler"] == "good" and st["pareto"] == "warning" and st["seeds"] == "unknown" and st["chains"] == "good" and st["feasible"] == "unknown"
    assert {i["status"] for i in ck["items"]} <= {"good", "warning", "critical", "unknown"}
    assert ck["verdict"]["level"] in ("warning", "critical") and "MvtBLF+ with 2 classes" in ck["verdict"]["text"]
    used = next(i for i in ck["items"] if i["id"] == "used")
    assert "the data use 2 of 3" in used["text"]
    assert CH.choose([])["chosen"] is None
    # BFP is the simpler model at the same number of classes
    assert CH.simplicity({"K": 2, "kind": "bfp"}) < CH.simplicity({"K": 2, "kind": "mvtblf_plus"}) < CH.simplicity({"K": 3, "kind": "bfp"})

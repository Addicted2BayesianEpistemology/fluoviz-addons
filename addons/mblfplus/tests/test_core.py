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
    with pytest.raises(SpecError, match="not a number"):
        D.covariates_from({"meta:c": ["x", "y", "z"]}, {}, ["meta:c"])


def test_absorbance_mode_takes_the_range():
    X, A, ids, meta = project_data()
    from support import ABS_WL
    cfg = Config.from_dict({"input": {"absorbance": True}})
    m, info, has = D.abs_mode(A, ABS_WL, cfg.grid, cfg.basis, [250.0, 400.0])
    assert info.axes[0][0] == 250.0 and info.axes[0][-1] <= 400.0 and has.all()

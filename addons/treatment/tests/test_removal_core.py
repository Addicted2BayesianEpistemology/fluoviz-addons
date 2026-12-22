"""Removals, shares and contrasts from simulated EEMs with a known removal of every component."""
import numpy as np
import pytest

import synth as S
from fluoviz_addon_treatment.core import removal as R
from fluoviz_addon_treatment.core.readouts import BUILTIN, custom


@pytest.fixture(scope="module")
def data():
    am, _ = S.treatment()
    return am, S.eems(am, 0.0)


@pytest.mark.parametrize("key", ["peak:B", "peak:T", "peak:N", "peak:D", "region:II", "region:IV", "region:V"])
def test_a_linear_read_out_removes_the_weighted_mean_of_its_components(data, key):
    am, X = data
    n = S.N_PAIRS
    ro = BUILTIN[key]
    y = ro.signal(X, S.EX, S.EM)
    img = S.images()
    img[:, S.EM[:, None] < S.EX[None, :] + 15.0] = np.nan
    w = R.shares(ro.components(img, S.EX, S.EM, am[:n]))
    eta = 1 - am[n:] / am[:n]
    assert np.allclose(R.removal(y[:n], y[n:]), R.expected_removal(w, eta), atol=1e-9) and np.allclose(w.sum(axis=1), 1)


def test_a_window_is_read_where_the_sample_has_its_maximum(data):
    am, X = data
    ro = BUILTIN["peak:C"]
    y = ro.signal(X, S.EX, S.EM)
    c = ro.components(S.images(), S.EX, S.EM, am, ro.positions(X, S.EX, S.EM))
    assert not ro.linear and np.allclose(c.sum(axis=1), y, rtol=1e-3)


def test_two_components_damp_the_contrast_exactly_by_alpha_and_can_turn_it_round():
    eta = np.array([0.7, 0.2])
    w1, w2 = np.array([0.8, 0.2]), np.array([0.35, 0.65])
    c = R.contrast_weights(w1, w2)
    assert (w1 - w2) @ eta == pytest.approx(c["alpha"] * (eta[0] - eta[1])) and c["pairs_factor"] == pytest.approx(1 / c["alpha"] ** 2)
    assert R.contrast_weights(np.array([0.6, 0.4]), np.array([0.7, 0.3]))["alpha"] is None                       # the same main component: nothing to say
    r = R.contrast_weights(np.array([0.3, 0.7]), np.array([0.45, 0.55]), 0, 1)                         # named after a, but it holds less of a than the other peak: reversed
    assert r["alpha"] == pytest.approx(-0.15) and (np.array([0.3, 0.7]) - np.array([0.45, 0.55])) @ eta == pytest.approx(-0.15 * 0.5)
    # three components: the feature named after a holds less of a than the other one does
    d = R.contrast_weights(np.array([0.40, 0.25, 0.35]), np.array([0.42, 0.43, 0.15]))
    assert d["alpha"] == pytest.approx(0.5 * (-0.02 + 0.18))


def test_the_interval_holds_the_mean_and_the_two_methods_agree():
    rng = np.random.default_rng(0)
    hit = sum(a["lo"] <= 0.5 <= a["hi"] for a in (R.mean_interval(rng.normal(0.5, 0.1, 10)) for _ in range(400)))
    assert 0.92 * 400 <= hit <= 0.98 * 400
    x = rng.normal(0.5, 0.1, 40)
    a, b = R.mean_interval(x), R.mean_interval(x, method="bootstrap")
    assert a["mean"] == b["mean"] and abs(a["lo"] - b["lo"]) < 0.01 and abs(a["hi"] - b["hi"]) < 0.01


def test_one_pair_has_no_interval_and_a_missing_signal_no_removal():
    assert np.isnan(R.mean_interval([0.4])["lo"]) and np.isnan(R.removal([0.0, np.nan, 2.0], [1.0, 1.0, np.nan])).all()
    assert R.removal([2.0], [3.0])[0] == -0.5
    r = R.ratio_interval([1, 1, 1, 1], [0.5, 0.25, 0.0, 1.0])
    assert r["n"] == 3 and r["value"] == pytest.approx(1 - (0.125) ** (1 / 3))


def test_holm_is_holm():
    assert np.allclose(R.holm([0.01, 0.04, np.nan, 0.03]), [0.03, 0.06, np.nan, 0.06], equal_nan=True)


def test_points_and_boxes_of_the_user():
    assert custom("point:275:340").ex == (275, 275) and custom("box:250-280:380-480").kind == "region" and custom("meta:DOC") is None
    for k in ("point:275", "box:280:380-480", "point:a:b", "box:280-280:300-400", "point:20:340"):
        with pytest.raises(ValueError):
            custom(k)

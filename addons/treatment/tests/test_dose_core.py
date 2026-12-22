"""The curve of a dose series and the apparent isotherm, on simulated bottles with a known answer."""
import numpy as np
import pytest

from fluoviz_addon_treatment.core import dose as D
from fluoviz_addon_treatment.core import isotherm as I

DOSES = np.array([0, 0, 0, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 50], float)


def bottles(d50=8.0, h=1.2, f=0.15, s0=2.5, sd=0.02, seed=0, doses=DOSES):
    rng = np.random.default_rng(seed)
    return s0 * D.curve(doses, d50, h, f) * np.exp(sd * rng.standard_normal(doses.size))


def true_dose(x, d50=8.0, h=1.2, f=0.15):
    return d50 * (x / (1 - x - f)) ** (1 / h)


@pytest.mark.parametrize("error", ["relative", "constant"])
@pytest.mark.parametrize("floor, f", [("free", 0.15), ("free", 0.0), ("zero", 0.0)])
def test_a_curve_without_noise_is_recovered(error, floor, f):
    y = 2.5 * D.curve(DOSES, 8.0, 1.2, f)
    r = D.fit_dose(DOSES, y, error, floor)
    assert np.allclose([r.s0, r.d50, r.h, r.f], [2.5, 8.0, 1.2, f], rtol=2e-3, atol=2e-3)
    q = r.dose_for(0.5)
    assert q["value"] == pytest.approx(true_dose(0.5, f=f), rel=2e-3) and q["lo"] <= q["value"] * 1.001 and q["hi"] >= q["value"] * 0.999 and not q["beyond"]


def test_the_intervals_hold_the_known_dose_and_fraction_as_often_as_they_say():
    hit_d = hit_v = 0
    N = 60
    for s in range(N):
        r = D.fit_dose(DOSES, bottles(seed=s, sd=0.05))
        q = r.dose_for(0.5)
        hit_d += q["lo"] <= true_dose(0.5) <= (q["hi"] or np.inf)
        b = r.remaining_at([10.0])
        hit_v += b["lo"][0] <= D.curve(10.0, 8.0, 1.2, 0.15) <= b["hi"][0]
    assert hit_d >= 0.87 * N and hit_v >= 0.87 * N


def test_the_profile_is_never_below_the_best_fit_and_touches_it_on_the_curve():
    r = D.fit_dose(DOSES, bottles(seed=3))
    s, _, _ = D.profile(r.dose, r.y, np.array([2.0, 8.0, 25.0]), r.phi([2.0, 8.0, 25.0]))
    assert np.allclose(s, r.sse, rtol=1e-2) and (s >= r.sse * (1 - 1e-6)).all()


def test_a_removal_that_no_dose_reaches_has_no_dose():
    r = D.fit_dose(DOSES, bottles(f=0.4, sd=0.01))
    q = r.dose_for(0.9)
    assert q["value"] is None and q["hi"] is None and q["beyond"] and q["excluded"]
    far = D.fit_dose(DOSES, bottles(d50=60.0, h=1.0, f=0.0, sd=0.01), floor="zero").dose_for(0.8)
    assert far["beyond"] and far["value"] == pytest.approx(240, rel=0.15)


def test_nothing_happens_when_the_carbon_does_nothing():
    rng = np.random.default_rng(4)
    r = D.fit_dose(DOSES, 2.0 * np.exp(0.03 * rng.standard_normal(DOSES.size)))
    assert r.p_flat > 0.01 and D.fit_dose(DOSES, bottles()).p_flat < 1e-6


def test_the_band_holds_the_curve_and_is_widest_where_there_is_no_bottle():
    r = D.fit_dose(DOSES, bottles(sd=0.05))
    b = r.remaining_at(np.array([0.0, 1.0, 10.0, 50.0]))
    assert (b["lo"] <= b["value"]).all() and (b["value"] <= b["hi"]).all() and b["lo"][0] == b["hi"][0] == 1.0


def test_too_few_bottles_are_refused_in_words():
    with pytest.raises(D.DoseError, match="4 or more different doses"):
        D.fit_dose([0, 1, 2, 3], [1, .8, .7, .6])
    with pytest.raises(D.DoseError, match="there are 2"):
        D.fit_dose([0, 1, 2, 3], [1, .8, .7, -1], floor="zero")


# ----------------------------------------------------------------------------- the isotherm
def test_the_fraction_left_solves_the_mass_balance():
    u = np.array([0, 1e-6, 0.1, 1, 30, 1e4])[:, None]
    m = np.array([0.05, 0.4, 1.0, 2.5, 8.0])[None, :]
    t = I.remaining(u, m)
    assert np.allclose(t + u * t ** m, 1, atol=1e-9) and np.allclose(t[:, 2], 1 / (1 + u[:, 0]))


def test_a_single_substance_gives_its_freundlich_parameters_back():
    K, m, c0 = 0.10, 0.40, 3.0
    s = c0 * I.shape(DOSES, K * c0 ** (m - 1), m)
    r = I.fit_isotherm(DOSES, s)
    assert r.m == pytest.approx(m, rel=1e-3) and r.K == pytest.approx(K, rel=1e-3) and r.s0 == pytest.approx(c0, rel=1e-4)
    ll = I.loglog(DOSES, s, c0)
    assert ll["slope"] == pytest.approx(m, abs=1e-6) and 10 ** ll["intercept"] == pytest.approx(K, rel=1e-6) and ll["n"] == 10


def test_the_interval_holds_the_known_exponent():
    hit, N = 0, 60
    for s in range(N):
        rng = np.random.default_rng(s)
        y = 3.0 * I.shape(DOSES, 0.10 * 3.0 ** (0.4 - 1), 0.4) * np.exp(0.05 * rng.standard_normal(DOSES.size))
        r = I.fit_isotherm(DOSES, y)
        hit += (r.m_lo or 0) <= 0.4 <= (r.m_hi or 99)
    assert hit >= 0.87 * N


def test_a_mixture_of_linear_components_has_an_exponent_above_one():
    d = np.geomspace(1, 100, 12) / 1000
    K = np.array([10, 45, 200, 900, 4000.0])
    y = (0.2 / (1 + np.r_[0, 0, d][:, None] * K)).sum(axis=1)
    assert I.fit_isotherm(np.r_[0, 0, d], y).m > 1.5 and I.loglog(np.r_[0, 0, d], y, 1.0)["slope"] > 1.5


def test_a_part_that_does_not_adsorb_is_found_and_changes_the_exponent():
    y = 2.0 * I.shape(DOSES, 0.4, 0.6, 0.25) * np.exp(0.01 * np.random.default_rng(1).standard_normal(DOSES.size))
    a, b = I.fit_isotherm(DOSES, y), I.fit_isotherm(DOSES, y, floor=True)
    assert a.m > 1.5 and b.m == pytest.approx(0.6, abs=0.2) and b.f == pytest.approx(0.25, abs=0.03) and I.floor_test(a, b) < 1e-3


def test_the_usual_line_is_biased_where_the_removal_is_small():
    d = np.array([0, 0, 0, 1, 2, 3, 5, 7.5, 10], float)
    y = 3.0 * I.shape(d, 0.012, 0.5) * np.exp(0.03 * np.random.default_rng(2).standard_normal(d.size))
    r = I.fit_isotherm(d, y)
    r.m, r.kappa, r.sse = 0.5, 0.012, 0.03 ** 2 * r.nu
    b = I.usual_slope_bias(r, d)
    assert b["median"] < -1 and b["lo"] < b["median"] < b["hi"]


def test_dilutions_of_one_substance_share_an_isotherm_but_not_the_fraction_that_remains():
    rng = np.random.default_rng(5)
    K, m = 0.10, 0.4
    one = [(DOSES, c0 * I.shape(DOSES, K * c0 ** (m - 1), m) * np.exp(0.02 * rng.standard_normal(DOSES.size))) for c0 in (0.75, 1.5, 3.0)]
    r = I.compare_dilutions(one)
    assert r["one_isotherm"]["p"] > 0.01 and r["same_fraction"]["p"] < 1e-6 and r["one_isotherm"]["m"] == pytest.approx(0.4, abs=0.08)
    two = [(DOSES, c0 * I.shape(DOSES, 0.2, 2.0) * np.exp(0.02 * rng.standard_normal(DOSES.size))) for c0 in (0.75, 1.5, 3.0)]
    r = I.compare_dilutions(two)
    assert r["one_isotherm"]["p"] < 1e-6 and r["same_fraction"]["p"] > 0.01

"""1.4.0: the fixes of the theory audit of mblfplus (what had been carried over from the linear add-ons), one test (or more) per item, with the audit's toy cases of items 1,
4 and 6.  No Stan engine is needed: the fits are small stand-ins with the attributes the code reads."""
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fluoviz_addon_mblfplus import vendor  # noqa: F401
from fluoviz_addon_mblfplus.core import choice as CH
from fluoviz_addon_mblfplus.core import compare as CP
from fluoviz_addon_mblfplus.core import feasible as FE
from fluoviz_addon_mblfplus.core import points as PT
from fluoviz_addon_mblfplus.core import summaries as SM
from fluoviz_addon_mblfplus.core.spec import Config
from mblfplus.identification import shear_intervals
from mblfplus.noise import noise_sd

WEB = Path(__file__).resolve().parents[1] / "web"
SPEC = Path(__file__).resolve().parents[1] / "SPEC.md"


# ----------------------------------------------------------------------------- 1. the feasible set within the noise
class _ShearFit:
    """One mode, two classes with fixed shapes and scores (one draw), the smooth-max noise."""

    def __init__(self, x, Sk, Sl, eta, floor, cv=0.01, sharp=2.0):
        self.x, self.D, self.K, self.n_dark, self.noise = x, 1, 2, 0, "smooth_max"
        self.f = np.stack([Sk, Sl], -1)[None, None]                                    # (chain, draw, M, K)
        self.eta = eta[None, None]
        self.X = np.zeros((eta.shape[0], 0))
        self.groups = np.array([0, 0])
        self.draws = {"sigma0": np.full((1, 1, 1), floor), "cv": np.full((1, 1, 1), cv), "sharp": np.full((1, 1, 1), sharp)}

    def _index(self, max_draws):
        return np.arange(1)

    def _flat(self, name, idx=None):
        a = self.draws[name][:, idx]
        return a.reshape((-1,) + a.shape[2:])

    def _surface_draws(self, d, idx):
        return self.f[:, idx]

    def scores(self):
        return self.eta


def _toy_shear():
    """The audit's toy case (scr/shear.py): two log-Gaussian emission bands 40 nm apart, SD 40 nm, on 250-600 nm, 30 log-normal scores, a floor of 2 % of the median."""
    x = np.linspace(250, 600, 351)
    w = np.full(x.size, 1 / x.size)

    def shape(c, s):
        g = np.exp(-0.5 * ((x - c) / s) ** 2)
        return g / (w @ g)
    Sk, Sl = shape(420, 40), shape(460, 40)
    eta = np.exp(np.random.default_rng(0).normal(0, 0.5, (30, 2)))
    floor = 0.02 * np.median(np.stack([Sk, Sl], -1) @ eta.T)
    return x, Sk, Sl, eta, floor


def test_the_feasible_set_is_within_the_noise():
    x, Sk, Sl, eta, floor = _toy_shear()
    fit = _ShearFit(x, Sk, Sl, eta, floor)
    lo, up = shear_intervals(np.stack([Sk, Sl], -1)[None], eta[None])
    strict = float(up[0, 0, 1])
    assert abs(strict - 0.018) < 0.002                                                 # the audit's exact bound, set by the far tails
    fs = FE.feasible_set(fit, max_draws=1)
    a = float(fs["upper"][0, 0, 1])
    assert np.isclose(fs["strict_upper"][0, 0, 1], strict) and a > 3 * strict, (a, strict)
    # at the noise-aware bound the sheared class, at a large score, dips no more than C SDs of the measurement error below zero, and only just
    q = np.quantile(eta[:, 0], FE.Q_SCORE)
    mu = (eta.mean(axis=0) @ np.stack([Sk, Sl], -1).T)
    sd = noise_sd(mu, floor, 0.01, 2.0)
    dip = np.min(q * (Sk - a * Sl) / sd)
    assert -FE.C - 1e-6 <= dip < -0.5 * FE.C, dip
    # the shears the likelihood cannot see (up to a = 0.05: less than 0.05 noise SD at the mean score) are inside the set now, outside the strict one
    assert a >= 0.05 > strict
    # the scores: a score may go negative by its tolerance, so the lower bound is lower than the strict one
    assert fs["lower"][0, 0, 1] < fs["strict_lower"][0, 0, 1] <= 0


def test_the_widest_shear_reports_both_bounds_and_both_directions():
    x, Sk, Sl, eta, floor = _toy_shear()
    fit = _ShearFit(x, Sk, Sl, eta, floor)
    fit.feasible_set = None                                                            # the vendored strict set is no longer what the width reads
    fw = CH.feasible_width(fit, max_draws=1)
    assert fw["median"] > fw["strict_median"] > 0
    assert "both directions" in fw["text"] and "measurement error" in fw["text"] and "exact non-negativity" in fw["text"]


# ----------------------------------------------------------------------------- 2. the yield in the units of the data
def test_the_yield_is_in_the_units_of_the_data():
    phi = np.full((1, 4, 2), np.log(0.5))
    fit = SimpleNamespace(draws={"log_phi": phi}, yields=lambda: np.exp(phi), modes=[SimpleNamespace(scale=200.0), SimpleNamespace(scale=0.05)])
    y = SM.raw_yields(fit)
    assert y.shape == (4, 2) and np.allclose(y, 0.5 * 200.0 / 0.05)                    # phi' s1 / s2
    assert SM.raw_yields(SimpleNamespace(draws={"log_phi": np.zeros((1, 1, 0))})) is None


# ----------------------------------------------------------------------------- 3. the BFP texts say what the code does
def test_the_bfp_texts_follow_the_model():
    help_ = (WEB / "help.js").read_text(encoding="utf-8")
    spec = SPEC.read_text(encoding="utf-8")
    assert "times exp(−h)" in help_ and "times exp(h)" not in help_
    assert "times the exponential of a smooth surface" in help_ and "plus a smooth surface" not in help_
    assert "the median of the share is at least 5 % <b>and</b> the 5 % end of σ<sub>r</sub> is at least a quarter" in help_
    assert "half-t prior with 3 degrees of freedom" in help_
    assert "exp(-h_k)" in spec and "times exp(h_k)" not in spec and "half-t" in spec
    # the code's rule is the help's rule
    sig = {"q05": 0.1, "median": 0.1}
    assert SM.slack_verdict({"q05": 0.06, "median": 0.06, "q95": 0.1}, sig, 0.25)["level"] == "group"
    assert SM.slack_verdict({"q05": 0.01, "median": 0.06, "q95": 0.1}, {"q05": 0.05, "median": 0.1}, 0.25)["level"] == "undecided"
    assert SM.slack_verdict({"q05": 0.0, "median": 0.01, "q95": 0.04}, {"q05": 0.0, "median": 0.1}, 0.25)["level"] == "one"


# ----------------------------------------------------------------------------- 4. the comparison: the excitation of the EEM, weighted congruence
def test_the_congruence_is_weighted_on_uneven_points():
    """The audit's toy case (scr/tcc.py): a band against a reference with an extra shoulder."""
    a = lambda x: np.exp(-0.5 * ((x - 420) / 35) ** 2)
    b = lambda x: np.exp(-0.5 * ((x - 420) / 35) ** 2) + 0.35 * np.exp(-0.5 * ((x - 520) / 30) ** 2)
    full = np.arange(250, 601, 1.0)
    dense = np.unique(np.r_[np.linspace(380, 460, 27), np.linspace(250, 600, 10)])

    def t(x, w=None):
        return float(CP.tucker(a(x)[:, None], b(x)[:, None], w)[0, 0])
    ref = t(full, CP.trapezoid_weights(full))
    assert abs(ref - 0.954) < 0.002
    assert t(dense) > 0.99 and t(dense) - ref > 0.035                                  # unweighted: inflated by the points crowded at the peak
    assert abs(t(dense, CP.trapezoid_weights(dense)) - ref) < 0.004                    # weighted: the congruence of the curves themselves
    w = CP.trapezoid_weights(np.array([3.0, 0.0, 1.0]))
    assert np.allclose(w, [1 / 3, 1 / 6, 1 / 2])                                       # sorted 0, 1, 3: 0.5, 1.5, 1 over 3 and abs(w.sum() - 1) < 1e-12


def test_bfp_is_compared_on_the_excitation_of_the_eem():
    from fluoviz_addon_mblfplus.server.comparison import eem_excitation
    fit = SimpleNamespace(data_layout={"ex_idx": [3, 3, 5, 7, 5]})                     # 1-based indices into mu, one per pixel
    assert eem_excitation(fit).tolist() == [2, 4, 6]
    src = (Path(__file__).resolve().parents[1] / "fluoviz_addon_mblfplus" / "server" / "exports.py").read_text(encoding="utf-8")
    assert "win = eem_excitation(fit)" in src


# ----------------------------------------------------------------------------- 5. the log-scores
def test_the_log_scores_are_published():
    from fluoviz_addon_mblfplus.server.payload import log_tag
    assert log_tag("mblfplus_c2") == "mblfplus_logc2" and log_tag("mblfplus_d1") == "mblfplus_logd1"
    rng = np.random.default_rng(0)
    eta = np.exp(rng.normal(0, 1.0, (2, 50, 6, 2)))
    fit = SimpleNamespace(K=2, n_dark=0, scores=lambda: eta, _index=lambda n: np.arange(50), data_layout={"is_ref": np.array([[1, 1]])},
                          modes=[SimpleNamespace(scale=10.0)])
    sc = SM.scores(fit)
    e = eta.reshape(-1, 6, 2) * 10.0
    assert np.allclose(sc["log_mean"], np.log(e).mean(axis=0)) and np.allclose(sc["log_sd"], np.log(e).std(axis=0))
    use = (WEB / "components" / "PlusUse.js").read_text(encoding="utf-8")
    assert "mblfplus_logc" in use and "mblfplus_logd" in use


# ----------------------------------------------------------------------------- 6. the points weigh the bends by the model's noise
def test_the_points_use_the_smooth_maximum():
    """The audit's toy case (scr/noise_k.py): floor 2 %, cv 3 % of the median signal, sharpness 0.6; at the knee the model's SD is about twice the k = 2 form."""
    med = 1.0
    floor, cv, k = 0.02 * med, 0.03, 0.6
    y = np.array([floor / cv, 1.0, 20.0]) * med
    v2 = PT.noise_var(y, floor, cv)
    vk = PT.noise_var(y, floor, cv, k)
    assert np.allclose(vk, noise_sd(y, floor, cv, k) ** 2)
    ratio = np.sqrt(vk / v2)
    assert 2.0 < ratio[0] < 2.3 and 1.95 < ratio[1] < 2.2 and 1.1 < ratio[2] < 1.3
    assert Config().point_noise()["eem"][2] == 0.6                                  # 1.4.0 requests: the sharpness of the prior
    old = Config.from_dict({"input": {"basis": {"kernel": "auto"}}})                 # an earlier request keeps the form it was placed with
    assert old.point_noise()["eem"][2] is None and old.point_noise()["abs"][2] is None


# ----------------------------------------------------------------------------- 7. the slack share of the light
def test_the_slack_share_is_light_weighted():
    """The audit's toy case (scr/slack.py): a humic-like band; a slack of RMS 0.3 (a departure of about 35 %) gave 0.019 of the log-variance, below the 5 % limit."""
    em, ex = np.arange(300, 601, 5.0), np.arange(240, 451, 5.0)
    E, X = np.meshgrid(em, ex, indexing="ij")
    ie, ix = np.meshgrid(np.arange(em.size), np.arange(ex.size), indexing="ij")
    em_idx, ex_idx = ie.ravel() + 1, ix.ravel() + 1
    M = em_idx.size
    rng = np.random.default_rng(2)
    log_u = (-0.5 * ((em - 440) / 45) ** 2)[None, None, :, None]
    log_v = (-0.5 * ((ex - 330) / 40) ** 2)[None, None, :, None]
    # a smooth slack, RMS 0.3 (light-weighted) over the region where the class has light
    r = 0.3 * np.sin((E.ravel() - 300) / 60.0) * np.cos((X.ravel() - 240) / 50.0)
    S = np.exp(log_u[0, 0, em_idx - 1, 0] + log_v[0, 0, ex_idx - 1, 0])
    r = r * 0.3 / np.sqrt(np.sum(S * r * r) / S.sum())
    w = np.full(M, 1.0 / M)
    fit = SimpleNamespace(_index=lambda n: np.arange(1), data_layout={"em_idx": em_idx, "ex_idx": ex_idx},
                          draws={"log_u": log_u, "log_v": log_v}, _slack_draws=lambda idx: r[None, None, :, None], modes=[SimpleNamespace(weights=w)])
    share = float(SM.slack_light_share(fit)[0, 0, 0])
    logS = log_u[0, 0, em_idx - 1, 0] + log_v[0, 0, ex_idx - 1, 0] + r
    c = logS - w @ logS
    old = float((w @ (r * r)) / (w @ (c * c)))
    assert old < SM.SLACK_SHARE <= share < 0.5, (old, share)                          # the old share says "one fluorophore", the light share sees the departure
    assert float(SM.slack_light_share(SimpleNamespace(**{**fit.__dict__, "_slack_draws": lambda idx: np.zeros((1, 1, M, 1))}))[0, 0, 0]) < 1e-12


# ----------------------------------------------------------------------------- 8. the leave-one-out reports and raises its importance draws
class _LooModel:
    def __init__(self, n=3, S=20, K=2, sharp=True):
        rng = np.random.default_rng(0)
        self.modes = [SimpleNamespace(N=n, data=None)]
        self.X = np.zeros((n, 0))
        self.S, self.K, self.n = S, K, n
        # a sample informative enough that the prior is a poor proposal: large H
        self.h = rng.normal(50, 5, (S, n, K)) if sharp else np.zeros((S, n, K))
        self.H = np.broadcast_to(np.eye(K) * (40.0 if sharp else 1e-6), (S, n, K, K)).copy()

    def _index(self, m):
        return np.arange(self.S)

    def _draw_parameters(self, idx):
        return None, None, None, np.broadcast_to(np.eye(self.K), (self.S, self.K, self.K)).copy()

    def _score_means(self, idx, X, n):
        return np.zeros((self.S, n, self.K))

    def _gaussian_terms(self, Ys, lam, sig2, noise, n):
        return np.zeros((self.S, n)), self.h, self.H


def test_the_leave_one_out_watches_its_importance_draws():
    from fluoviz_addon_mblfplus.engine_job import MAX_IMPORTANCE, MIN_IS_ESS, adaptive_log_likelihood
    ll, med, mn, used = adaptive_log_likelihood(_LooModel(), 1, 4, 0)
    assert ll.shape == (20, 3) and np.all(np.isfinite(ll))
    assert np.all((med >= MIN_IS_ESS) | (used == MAX_IMPORTANCE)) and np.all(used > 4)
    easy = adaptive_log_likelihood(_LooModel(sharp=False), 1, 32, 0)
    assert np.all(easy[3] == 32) and np.all(easy[1] >= MIN_IS_ESS)                   # nothing to raise
    raw = {"elpd": -1.0, "se": 0.1, "p_loo": 1.0, "pointwise": [-0.3, -0.3, -0.4], "pareto_k": [0.1, 0.2, 0.1], "n_importance": 32,
           "is_ess_median": [3.0, 50.0, 60.0], "is_ess_min": [1.0, 20.0, 30.0], "importance_used": [512, 64, 32], "min_is_ess": 10}
    s = CH.loo_summary(raw)
    assert s["n_low_ess"] == 1 and s["n_raised"] == 2 and "biased low" in s["text"]


# ----------------------------------------------------------------------------- 9. the time of a fit counts the basis
def test_the_time_counts_the_basis():
    from fluoviz_addon_mblfplus.server import cost as CO
    cal = {"rate": 1e-6, "overhead": 10.0}
    s1 = CO.seconds(cal, 20, [(300, 10)], 2, 1000)
    s2 = CO.seconds(cal, 20, [(300, 60)], 2, 1000)
    assert abs((s1 - 10) - 1e-6 * 20 * 300 * 12 * 1000) < 1e-9 and (s2 - 10) / (s1 - 10) == pytest.approx(62 / 12)
    cfg = Config.from_dict({"input": {"absorbance": True}})
    p = SimpleNamespace(results={})
    e = CO.estimate(p, cfg, 20, 300, 31, 40, 7)
    assert e["basis_known"] and [m["basis"] for m in e["modes"]] == [40, 7]
    e0 = CO.estimate(p, cfg, 20, 300, 31)
    assert not e0["basis_known"] and e0["modes"][0]["basis"] == cfg.basis["max_basis"] and e0["seconds"] > e["seconds"]
    js = (WEB / "components" / "PlusPoints.js").read_text(encoding="utf-8")
    assert re.search(r"m\.points\) \|\| 0\) \* \(\(Number\(m\.basis\) \|\| 0\) \+ classes\)", js)


# ----------------------------------------------------------------------------- 10. the two roles of the basis in the texts
def test_the_texts_name_both_roles_of_the_basis():
    steps = (WEB / "components" / "PlusSteps.js").read_text(encoding="utf-8")
    help_ = (WEB / "help.js").read_text(encoding="utf-8")
    assert "logarithms of the measured samples" in steps and "resolves the samples" in steps
    assert "centred (a constant would only change the size of a class" in help_
    from fluoviz_addon_mblfplus.server.methods import _choice_words
    assert "as they are" in _choice_words({"kernel_source": "chosen", "lengths_source": "fitted"}, "")           # an earlier model: as it was
    assert "logarithms" in _choice_words({"scale": "latent", "kernel_source": "chosen", "lengths_source": "fitted"}, "")

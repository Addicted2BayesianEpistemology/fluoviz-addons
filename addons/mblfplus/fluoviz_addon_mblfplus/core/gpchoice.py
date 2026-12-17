"""The Gaussian-process basis chosen from the data (1.2.0; SPEC section 2): which kernel, which length-scales, how many functions.

The kernels, the Karhunen-Loeve eigenproblem and the domain are FluoViz's own (``fluoviz.analysis.fpca``: ``kernels.KERNELS`` and ``kernel_points``, ``gp.kl_eigen`` and
``gp.axis_kl``, ``domain.Domain`` and its ``coarsen``, ``hyper.variogram_estimate``), the code the Functional PCA page and the add-ons mblf, autoencoders and som build their
bases with.  What is added here is what those do not do:

* **The length-scales and the other parameters of the kernel by maximum marginal likelihood on the data the model sees**, every sample on the points it has.  The samples
  as they are (not centred: the models have no mean function, the basis must carry the curves themselves, and the amplitude ``a`` is then the scale of the latent
  functions of theorem D.1 below; ``centre=True`` centres them like the Functional PCA, which on the test data moves the length-scales by a few per cent) are
  independent draws ``y_i ~ N(0, a K(lengths) + s2 I)`` on their observed
  points; samples with the same observed points share one eigen-decomposition (``K_rows = U d U'``, so that for fixed length-scales the amplitude ``a`` and the noise ``s2`` are
  found in a moment from ``sum_g [n_g sum log(a d + s2) + sum Z2_g / (a d + s2)]``).  Samples with a cut-out region (gaps, scatter left out in some samples only) therefore
  count with what they have, instead of being dropped or making the points they lack disappear for every sample, as FluoViz's own ``hyper.ml_estimate`` (complete points
  only) would.  The search runs on a coarse copy of the points (``Domain.coarsen``, at most ``TARGET`` points) from the variogram estimate (``hyper.variogram_estimate``),
  Nelder-Mead on the log length-scales, the length-scales kept between the spacing of the points and twice their extent.
* **The kernel** is the candidate of FluoViz's set (squared exponential, Matern 5/2, Matern 3/2, exponential; separable, one length-scale per axis) with the highest maximised
  marginal likelihood.  Every candidate has the same number of parameters (the length-scales, the amplitude and the noise), so the likelihoods compare directly (the same
  as their AIC or BIC).
* **The number of functions** by the rule of Ursino, Epifani and Trovo (section 3.5 and theorem D.1 of the supplementary material of "A Bayesian latent factor approach
  for multimodal functional data"): with the kernel, the grid and the weights fixed, the share of the eigenvalue sum left out, ``sum_{j>p} xi_j / sum_{j<=r} xi_j``, equals the
  ratio of the prior expected squared truncation error of the latent function to its prior expected squared norm, and the leading eigenfunctions minimise that error among
  all p-dimensional subspaces.  ``p`` is the smallest number whose eigenvalues keep at least ``1 - delta`` of their total (``delta`` the tolerance, ``1 - energy``).  The
  total is the trace of ``W^1/2 K W^1/2`` (``sum w_j k(0)``), not the sum of the eigenvalues computed.  The rule bounds the prior approximation error on the points, not the
  posterior error of a prediction (the paper says so).
* **The truncation error against the noise** (a check, never applied by itself): the same theorem gives the absolute prior expected squared error per point,
  ``a sum_{j>p} xi_j`` (the weights sum to one, so the squared norm is a mean over the points).  With the amplitude ``a`` and the noise variance ``s2`` fitted above,
  ``noise_check`` compares the two; when the truncation error is larger than the noise, ``delta = s2 / a`` would bring it down to the noise, and ``/check`` offers it
  (as a share left out, per measurement).  On data with a high signal-to-noise ratio (absorbance spectra) the default delta of 0.1 % can leave out more than the noise.

The basis is then fitted to the same data that the model is fitted to (an empirical-Bayes choice; the paper's simulations estimate the squared-exponential parameters by
the marginal likelihood of the training curves).  Every choice can be given instead (``kernel``, ``lengths``, ``n_basis`` of the request), and with few samples the defaults
are used (``MIN_SAMPLES``).  A given kernel with given length-scales still has its amplitude and noise fitted (one evaluation), so that the views and the noise check work.

``views`` gives the page what it needs to judge the choice by eye (``/basis-preview``): the empirical semivariogram of the samples along every axis with the curve of every
candidate, draws of the fitted process in the chosen (truncated) basis next to real samples, the share of the prior variance left out against the number of functions
with the rule and the noise threshold, and the residual of every sample in the basis against the noise.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy import linalg as sla
from scipy.optimize import minimize

from fluoviz.analysis.fpca.domain import Domain
from fluoviz.analysis.fpca.gp import axis_kl, kl_eigen
from fluoviz.analysis.fpca.hyper import empirical_variogram, variogram_estimate
from fluoviz.analysis.fpca.kernels import KERNELS, corr, kernel_points

CANDIDATES = tuple(KERNELS)          # se, matern52, matern32, exp (FluoViz's names)
KERNEL_WORDS = dict(KERNELS)
LEGACY_KERNEL = "se"                 # the basis of add-on versions before 1.2.0 (a request without the new keys reads as it did)
TARGET = 400                         # the most points of the coarse copy the likelihood is computed on
MAX_PATTERNS = 10                    # the most groups of samples with different observed points (one eigen-decomposition each per evaluation)
MIN_SAMPLES = 4                      # fewer samples with data: the given (default) kernel and length-scales are used
MAX_EVALS = 60                       # evaluations of the likelihood per kernel (Nelder-Mead on the log length-scales)
CENTRE = False                       # the samples as they are (see the module text)
K_SPECTRUM = 500                     # the most eigenvalues computed (the rule needs those it keeps, and the number it would need when the largest number stops it)


# ----------------------------------------------------------------------------- the points of a mode as a FluoViz domain
def points_domain(axes: list, index: np.ndarray, weights: np.ndarray | None = None) -> tuple[Domain, np.ndarray]:
    """A FluoViz ``Domain`` of the points of a mode (positions ``index`` ``(M, d)`` on the kept ``axes``), and ``order`` with ``domain point j = mode point order[j]``.
    ``weights``: the quadrature weights of the mode's points (the model's own, ``FunctionalData.weights``), which then replace the domain's trapezoid weights so that the
    eigenproblem is the model's."""
    axes = [np.asarray(a, float) for a in axes]
    index = np.asarray(index, int).reshape(len(index), -1)
    shape = tuple(a.size for a in axes)
    obs = np.zeros(shape, bool)
    obs[tuple(index.T)] = True
    names = ("emission", "excitation") if len(axes) == 2 else ("wavelength",)
    dom = Domain.build(tuple(axes), obs, names)
    flat = np.ravel_multi_index(tuple(index.T), shape)
    order = np.argsort(flat, kind="stable")                                       # the domain lists its points in C order
    if weights is not None:
        w = np.asarray(weights, float).reshape(-1)[order]
        dom = replace(dom, w=w / w.sum())
    return dom, order


# ----------------------------------------------------------------------------- the likelihood of the samples, every one on the points it has
class GapLikelihood:
    """``-log p(Y | kind, lengths, a, s2)`` of samples centred at every point, grouped by the points they have (see the module text)."""

    def __init__(self, Y: np.ndarray, coords: np.ndarray, max_patterns: int = MAX_PATTERNS):
        Y = np.asarray(Y, float)
        ok = np.isfinite(Y)
        groups: dict = {}
        for i in range(Y.shape[0]):
            if ok[i].sum() >= 3:
                groups.setdefault(ok[i].tobytes(), []).append(i)
        ranked = sorted(groups.values(), key=lambda g: (-len(g), -int(ok[g[0]].sum())))
        self.left_out = sum(len(g) for g in ranked[max_patterns:])
        self.groups = [(np.flatnonzero(ok[g[0]]), Y[np.ix_(g, np.flatnonzero(ok[g[0]]))]) for g in ranked[:max_patterns]]
        self.n_samples = sum(R.shape[0] for _, R in self.groups)
        self.n_values = sum(R.size for _, R in self.groups)
        self.coords = np.asarray(coords, float)
        self.v0 = float(np.mean(np.concatenate([R.ravel() for _, R in self.groups]) ** 2)) if self.groups else 1.0

    def _eigs(self, kind: str, lengths) -> list:
        K = kernel_points(kind, "separable", lengths, self.coords)
        out = []
        for rows, R in self.groups:
            d, U = sla.eigh(K[np.ix_(rows, rows)])
            out.append((np.maximum(d, 0.0), ((R @ U) ** 2).sum(axis=0), R.shape[0]))
        return out

    @staticmethod
    def _nll(p, eigs):
        a, s2 = np.exp(p)
        f, g = 0.0, np.zeros(2)
        for d, Z2, n in eigs:
            v = a * d + s2
            f += 0.5 * float(n * np.sum(np.log(v)) + np.sum(Z2 / v))
            q = n / v - Z2 / v ** 2
            g += 0.5 * np.array([float(np.sum(q * a * d)), float(np.sum(q * s2))])
        return f, g

    def profile(self, kind: str, lengths) -> tuple[float, float, float]:
        """The log-likelihood with the amplitude and the noise at their maximum for these length-scales: ``(loglik, amplitude, noise variance)``."""
        eigs = self._eigs(kind, lengths)
        dmax = max((float(d.max()) for d, _, _ in eigs), default=1.0)
        best = None
        for f in (1e-1, 1e-3):
            x0 = np.log([self.v0 / max(dmax, 1e-12) * 1.0, self.v0 * f])
            r = minimize(self._nll, x0, args=(eigs,), jac=True, method="L-BFGS-B",
                         bounds=[(np.log(1e-8 * self.v0), np.log(1e6 * self.v0)), (np.log(1e-10 * self.v0), np.log(10 * self.v0))])
            if best is None or r.fun < best.fun:
                best = r
        a, s2 = np.exp(best.x)
        return -float(best.fun) - 0.5 * self.n_values * np.log(2 * np.pi), float(a), float(s2)


def _bounds(dom: Domain) -> tuple[np.ndarray, np.ndarray]:
    """The length-scales searched: from the spacing of the points (shorter ones are not seen by the points of the model) to twice the extent of the axis."""
    return np.log(np.maximum(dom.step(), 1e-6)), np.log(2.0 * dom.extent())


def fit_lengths(lik: GapLikelihood, kind: str, dom: Domain, start) -> dict:
    """Maximum-likelihood length-scales of one kernel (Nelder-Mead on their logs, at most ``MAX_EVALS`` evaluations, inside ``_bounds``)."""
    lo, hi = _bounds(dom)
    cache: dict = {}

    def nll(x):
        x = np.clip(x, lo, hi)
        key = tuple(np.round(x, 4))
        if key not in cache:
            try:
                cache[key] = lik.profile(kind, np.exp(x))
            except (np.linalg.LinAlgError, ValueError):
                cache[key] = (-np.inf, np.nan, np.nan)
        return -cache[key][0]

    x0 = np.clip(np.log(np.asarray(start, float)), lo, hi)
    r = minimize(nll, x0, method="Nelder-Mead", options={"xatol": 1e-2, "fatol": 1e-3, "maxfev": MAX_EVALS})
    x = np.clip(r.x, lo, hi)
    ll, a, s2 = cache.get(tuple(np.round(x, 4))) or lik.profile(kind, np.exp(x))
    at_edge = [bool(abs(v - l) < 0.02 or abs(v - h) < 0.02) for v, l, h in zip(x, lo, hi)]
    return {"kernel": kind, "lengths": [float(v) for v in np.exp(x)], "loglik": float(ll), "amplitude": a, "noise_variance": s2, "evaluations": len(cache),
            "at_edge": at_edge}


def choose(Y: np.ndarray, axes: list, index: np.ndarray, *, kernel: str = "auto", lengths=None, default_lengths, default_kernel: str = LEGACY_KERNEL,
           centre: bool = CENTRE) -> dict:
    """The kernel and its length-scales for the data ``Y`` ``(N, M)`` (NaN = not measured) of a mode with points ``index`` on ``axes``.

    ``kernel``: ``auto`` (the candidate with the highest maximised likelihood) or one of ``CANDIDATES``; ``lengths``: None (fitted) or one number per axis (given).
    Returns ``{kernel, lengths, kernel_source: chosen | given | default, lengths_source: fitted | given | default, candidates: [{kernel, lengths, loglik, amplitude,
    noise_variance, delta}], n_samples, n_points, left_out, notes}``; with fewer than ``MIN_SAMPLES`` samples with data the given or default values are used, with a note."""
    if kernel != "auto" and kernel not in CANDIDATES:
        raise ValueError(f"unknown kernel '{kernel}': choose auto or one of {', '.join(CANDIDATES)}")
    out = {"kernel": default_kernel if kernel == "auto" else kernel, "lengths": [float(x) for x in (lengths if lengths is not None else default_lengths)],
           "kernel_source": "given" if kernel != "auto" else "default", "lengths_source": "given" if lengths is not None else "default", "candidates": [],
           "n_samples": 0, "n_points": 0, "left_out": 0, "notes": []}
    Y = np.asarray(Y, float)
    have = np.isfinite(Y).sum(axis=1) >= 3
    if have.sum() < MIN_SAMPLES:
        out["notes"].append(f"Only {int(have.sum())} samples have data: too few to fit the kernel, so the {'given' if lengths is not None else 'default'} length-scales "
                            f"{' x '.join(f'{x:.3g}' for x in out['lengths'])} nm and the {KERNEL_WORDS[out['kernel']].split(' (')[0].lower()} kernel are used.")
        return out
    dom, order = points_domain(axes, index)
    Yd = Y[have][:, order]
    if centre:
        with np.errstate(all="ignore"):
            Yd = Yd - np.nanmean(Yd, axis=0)
    coarse, strides = dom.coarsen(TARGET)
    gi, cgi = dom.grid_index(), coarse.grid_index()
    pos = {tuple(int(g[j]) for g in gi): j for j in range(dom.m)}
    pick = np.array([pos[tuple(int(c[j]) * s for c, s in zip(cgi, strides))] for j in range(coarse.m)], int)
    lik = GapLikelihood(Yd[:, pick], coarse.coords())
    out.update(n_samples=lik.n_samples, n_points=int(coarse.m), left_out=int(lik.left_out))
    if lik.left_out:
        out["notes"].append(f"{lik.left_out} samples whose points differ from those of every larger group were left out of the choice of the kernel (at most "
                            f"{MAX_PATTERNS} groups are used); they are in the fit.")
    kinds = CANDIDATES if kernel == "auto" else (kernel,)
    cands = []
    for kd in kinds:
        if lengths is not None:
            ll, a, s2 = lik.profile(kd, lengths)
            cands.append({"kernel": kd, "lengths": [float(x) for x in lengths], "loglik": ll, "amplitude": a, "noise_variance": s2, "at_edge": [False] * len(lengths)})
            continue
        try:
            vg = variogram_estimate(Yd, dom, kd)["lengths"]
        except Exception:                                                        # noqa: BLE001 - a variogram that cannot be fitted only loses the start
            vg = [np.nan] * dom.d
        start = [x if np.isfinite(x) and x > 0 else float(np.sqrt(s * e)) for x, s, e in zip(vg, dom.step(), dom.extent())]
        cands.append(fit_lengths(lik, kd, dom, start))
    best = max(cands, key=lambda c: c["loglik"])
    for c in cands:
        c["delta"] = float(c["loglik"] - best["loglik"])
    out.update(kernel=best["kernel"], lengths=list(best["lengths"]), candidates=cands, amplitude=float(best["amplitude"]), noise_variance=float(best["noise_variance"]))
    out["kernel_source"] = "chosen" if kernel == "auto" else "given"
    out["lengths_source"] = "given" if lengths is not None else "fitted"
    if lengths is None and any(best.get("at_edge") or []):
        names = dom.names
        edge = [names[a] for a, e in enumerate(best["at_edge"]) if e]
        out["notes"].append(f"The fitted length-scale along the {' and the '.join(edge)} is at the end of the range searched (the spacing of the points to twice the "
                            "extent): the data say little about it; give it under Override if you know better.")
    return out


# ----------------------------------------------------------------------------- the truncation rule and the bases
def truncation(lam: np.ndarray, total: float, energy: float, cap: int, n_basis: int | None = None) -> dict:
    """The number of functions: ``rule`` = the smallest p keeping ``energy`` (= 1 - delta) of ``total`` (None when the eigenvalues computed do not reach it), ``n`` = what
    is used (``n_basis`` when given, else the rule stopped by ``cap``), ``left`` = the share of the prior variance it leaves out (the relative prior expected squared
    truncation error of the paper), ``source``: rule | cap | given."""
    lam = np.asarray(lam, float)
    cum = np.cumsum(lam) / float(total)
    hit = np.flatnonzero(cum >= float(energy) - 1e-12)
    rule = int(hit[0]) + 1 if hit.size else None
    usable = int(lam.size)
    if n_basis:
        n, source = int(min(int(n_basis), usable)), "given"
    else:
        want = rule if rule is not None else usable
        n, source = int(min(want, cap)), ("cap" if want > cap else "rule")
    n = max(n, 1)
    return {"rule": rule, "n": n, "source": source, "captured": float(cum[n - 1]), "left": float(max(1.0 - cum[n - 1], 0.0)), "needed": int(rule or usable),
            "delta": float(1.0 - energy)}


def _signs(B: np.ndarray) -> np.ndarray:
    """Every column with its entry of largest absolute value positive (as ``mblfplus.GPBasis``)."""
    if not B.size:
        return B
    mag = np.abs(B)
    first = np.argmax(mag >= (1 - 1e-6) * mag.max(axis=0), axis=0)
    s = np.sign(B[first, np.arange(B.shape[1])])
    return B * np.where(s == 0, 1.0, s)


def kl_points(axes: list, index: np.ndarray, weights: np.ndarray, kind: str, lengths, energy: float, cap: int, n_basis: int | None = None) -> tuple[np.ndarray, dict]:
    """The Karhunen-Loeve basis of the kernel on the points of a mode with the model's weights (FluoViz's ``kl_eigen``, dense): ``B`` ``(M, n)`` in the mode's order, the
    functions times the square roots of their eigenvalues (``B B'`` is the kernel on the points when nothing is left out), and the truncation (``truncation``)."""
    dom, order = points_domain(axes, index, weights)
    k_max = int(min(max(dom.m - 1, 1), max(K_SPECTRUM, cap, int(n_basis or 0))))
    lam, Phi, _, _ = kl_eigen(dom, kind, "separable", lengths, k_max, vectors=True, method="dense")
    tr = truncation(lam, float(dom.w.sum()), energy, cap, n_basis)
    B = np.empty((dom.m, tr["n"]))
    B[order] = Phi[:, : tr["n"]] * np.sqrt(lam[: tr["n"]])[None, :]
    return _signs(B), dict(tr, spectrum=np.cumsum(lam) / float(dom.w.sum()))


def axis_functions(x: np.ndarray, kind: str, length: float) -> tuple[np.ndarray, np.ndarray]:
    """Every eigenpair of the unit kernel on a whole axis (trapezoid weights; FluoViz's ``axis_kl``): eigenvalues summing to one and the functions times the square roots
    of their eigenvalues ``(n, n)`` (zero columns past the numerical rank)."""
    x = np.asarray(x, float)
    if x.size == 1:
        return np.ones(1), np.ones((1, 1))
    lam, Phi, _ = axis_kl(x, kind, float(length))
    ev = np.zeros(x.size)
    ev[: lam.size] = lam
    phi = np.zeros((x.size, x.size))
    phi[:, : lam.size] = Phi * np.sqrt(lam)[None, :]
    return ev, phi


def noise_check(ch: dict, tr: dict) -> dict:
    """The prior expected truncation error per point, ``sqrt(a * left)`` (theorem D.1, the amplitude ``a`` fitted), against the noise SD fitted with it, and the share left
    out ``delta = s2 / a`` that would make them equal (rounded down to one significant figure, at least 1e-5).  {} when the kernel was not fitted."""
    a, s2 = ch.get("amplitude"), ch.get("noise_variance")
    if not a or a <= 0 or s2 is None:
        return {}
    err, noise = float(np.sqrt(a * float(tr["left"]))), float(np.sqrt(max(s2, 0.0)))
    d = max(s2 / a, 1e-5)
    unit = 10.0 ** np.floor(np.log10(d))
    d = float(np.floor(d / unit) * unit)                                                  # rounded down to one significant figure
    return {"error_sd": err, "noise_sd": noise, "above_noise": bool(err > noise), "delta_noise": float(max(min(d, 0.1), 1e-5))}


NAMES = {"fluorescence": "EEM", "absorbance": "absorbance"}
SHORT = {"se": "squared exponential", "matern52": "Matern 5/2", "matern32": "Matern 3/2", "exp": "exponential"}


def choice_text(name: str, ch: dict) -> str:
    """The choice of a mode's basis in one or two sentences for the page (``/check``)."""
    if not ch:
        return ""
    tr = ch.get("truncation") or {}
    ls = " x ".join(f"{x:.3g}" for x in ch.get("lengths") or [])
    what = NAMES.get(name, name)
    k = SHORT.get(ch.get("kernel"), ch.get("kernel"))
    if ch.get("kernel_source") == "chosen":
        others = sorted((c for c in ch.get("candidates") or [] if c["kernel"] != ch["kernel"]), key=lambda c: -c["delta"])
        gap = f" ({others[0]['delta']:.1f} in log-likelihood better than the next, {SHORT.get(others[0]['kernel'])})" if others else ""
        s = f"The {what}: the {k} kernel fits the data best{gap}"
    else:
        s = f"The {what}: the {k} kernel ({'given' if ch.get('kernel_source') == 'given' else 'the default'})"
    s += {"fitted": f", length-scales {ls} nm fitted to the data", "given": f", length-scales {ls} nm as given"}.get(ch.get("lengths_source"), f", the default length-scales {ls} nm")
    s += f" ({ch['n_samples']} samples on {ch['n_points']} points)." if ch.get("n_samples") else "."
    left = 100 * float(tr.get("left", 0.0))
    if tr.get("source") == "rule":
        s += (f" {tr.get('n')} functions are the fewest that leave out at most {100 * float(tr.get('delta', 0.001)):.2g} % of the prior variance (they leave out {left:.3g} %).")
    elif tr.get("source") == "cap":
        s += f" {tr.get('n')} functions (the largest number) leave out {left:.3g} % of the prior variance; the rule asks for {tr.get('needed')}."
    else:
        s += f" {tr.get('n')} functions as given leave out {left:.3g} % of the prior variance."
    nc = ch.get("noise") or {}
    if nc.get("above_noise"):
        s += (f" What they leave out is about {nc['error_sd']:.2g} per point, more than the noise the data show ({nc['noise_sd']:.2g}): a share left out of "
              f"{100 * nc['delta_noise']:.2g} % would bring it down to the noise.")
    return s


# ----------------------------------------------------------------------------- what the page shows to judge the choice
N_DRAWS = 3                          # draws of the fitted process shown
N_SHOWN = 3                          # real samples shown next to them (the smallest, the median and the largest by size)
N_CURVE = 60                         # points of every model semivariogram


def semivariogram(Y: np.ndarray, axes: list, index: np.ndarray, ch: dict) -> list:
    """Per axis the empirical semivariogram of the samples ``Y`` ``(N, M)`` as they are (FluoViz's ``hyper.empirical_variogram``, which centres its input: given ``[Y; -Y]``,
    whose mean is zero, it leaves the samples as they are, like the likelihood), and for every candidate the semivariogram of its fitted process,
    ``s2 + a (1 - k(h / length))``: ``[{axis, lags, gamma, h, curves: [{kernel, gamma}]}]``."""
    dom, order = points_domain(axes, index)
    Yd = np.asarray(Y, float)[:, order]
    vg = empirical_variogram(np.vstack([Yd, -Yd]), dom)
    out = []
    for a, v in enumerate(vg):
        top = float(v["lags"].max()) if v["lags"].size else float(dom.extent()[a])
        h = np.linspace(0.0, top, N_CURVE)
        curves = []
        for c in ch.get("candidates") or []:
            if c.get("amplitude") is None or c.get("noise_variance") is None:
                continue
            g = c["noise_variance"] + c["amplitude"] * (1.0 - corr(c["kernel"], h / float(c["lengths"][a])))
            g[0] = 0.0                                                                    # a semivariogram is zero at distance zero; the noise is its jump just after
            curves.append({"kernel": c["kernel"], "gamma": g})
        out.append({"axis": v["axis"], "lags": v["lags"], "gamma": v["gamma"], "h": h, "curves": curves})
    return out


def residuals(Y: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The root mean square of every sample's residual after the least-squares fit of the basis ``B`` ``(M, n)`` on its observed points, and the number of those points."""
    rms, cnt = np.full(Y.shape[0], np.nan), np.zeros(Y.shape[0], int)
    for i, y in enumerate(np.asarray(Y, float)):
        ok = np.isfinite(y)
        cnt[i] = int(ok.sum())
        if cnt[i] <= B.shape[1]:
            continue
        c, *_ = np.linalg.lstsq(B[ok], y[ok], rcond=None)
        rms[i] = float(np.sqrt(np.mean((y[ok] - B[ok] @ c) ** 2)))
    return rms, cnt


def views(Y: np.ndarray, B: np.ndarray, axes: list, index: np.ndarray, ch: dict, spectrum, ids: list, seed: int = 0, vg_data: tuple | None = None) -> dict:
    """What the page draws for one measurement: the samples ``Y`` ``(N, M)`` in their units, the basis ``B`` ``(M, n)`` of the unit kernel, the choice ``ch`` (with its
    truncation and noise check), ``spectrum`` the cumulative share of the prior variance of the eigenvalues (None for a model of an older version).

    Returns ``{semivariogram, draws (k, M), samples (k, M), sample_ids, cumulative, n, cap?, delta, delta_noise, rms, expected, noise_sd, ids}``.  The draws are
    ``sqrt(a) B z`` with the fitted amplitude ``a``: the process the likelihood compared with the data, in the basis the model will use (the classes are exponentials of
    such sums with their own weights)."""
    Y = np.asarray(Y, float)
    B = np.asarray(B, float)
    tr = ch.get("truncation") or {}
    a, s2 = ch.get("amplitude"), ch.get("noise_variance")
    out = {"n": int(B.shape[1]), "delta": tr.get("delta"), "delta_noise": (ch.get("noise") or {}).get("delta_noise"), "rule": tr.get("rule"),
           "source": tr.get("source"), "ids": list(ids)}
    vY, vaxes, vindex = vg_data if vg_data is not None else (Y, axes, index)       # 1.3.0: the data the kernel was chosen on (all the data in the ranges)
    out["semivariogram"] = semivariogram(vY, vaxes, vindex, ch) if np.asarray(vY).shape[0] >= 2 else []
    scale = float(np.sqrt(a)) if a and a > 0 else float(np.sqrt(np.nanmean(Y ** 2)))
    z = np.random.default_rng(seed).standard_normal((B.shape[1], N_DRAWS))
    out["draws"] = (scale * (B @ z)).T
    size = np.sqrt(np.nanmean(Y ** 2, axis=1))
    ok = np.flatnonzero(np.isfinite(size))
    pick = ok[np.argsort(size[ok])][np.unique(np.round(np.linspace(0, ok.size - 1, min(N_SHOWN, ok.size))).astype(int))] if ok.size else np.array([], int)
    out["samples"], out["sample_ids"] = Y[pick], [ids[i] for i in pick]
    if spectrum is not None:
        cum = np.asarray(spectrum, float)
        k = int(min(cum.size, max(2 * out["n"], int(tr.get("needed") or 0) + 5, 30)))
        out["cumulative"] = cum[:k]
    rms, cnt = residuals(Y, B)
    noise = float(np.sqrt(s2)) if s2 is not None and s2 >= 0 else None
    out["rms"] = rms
    out["noise_sd"] = noise
    out["expected"] = (noise * np.sqrt(np.maximum(cnt - B.shape[1], 0) / np.maximum(cnt, 1))) if noise is not None else None
    return out

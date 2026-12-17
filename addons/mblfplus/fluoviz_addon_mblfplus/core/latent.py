"""The kernel of the basis chosen for the latent log-shapes the model uses (1.4.0; SPEC section 2).

MvtBLF+ never compares the basis functions with the data directly.  A class is ``f_k = kappa_k exp(g_k) / int exp(g_k)`` with the latent log-shape ``g_k = amp Bl alpha_k``,
``Bl`` the basis of the mode centred (weighted mean zero) and scaled to unit average prior variance (``mblfplus.bases.latent_basis``) and ``alpha_k ~ N(0, I)``: up to the
truncation, ``g_k`` is ``amp`` times a centred Gaussian process with the kernel of the basis, normalised to average variance one.  A sample is a non-negative mixture of
the classes.  The kernel, its length-scales and the amplitude are therefore chosen for that latent process, not for the samples in their units (which is what versions
1.2.0 and 1.3.0 did, ``gpchoice.GapLikelihood``):

* **Each sample's log-shape as one draw of the latent process** (the log-Gaussian / logistic Gaussian process view of a density: Leonard 1978, Lenk 1991).  A sample is
  ``y = c exp(g)`` with an unknown constant ``c`` (its size and the normaliser).  This is exact for a single class; a sample that mixes classes follows, on the log scale,
  the class that dominates it at every point (``log sum_k exp(.)`` is a smooth maximum), so it is a proxy whose bends are those of its classes plus a smooth turn where two
  classes cross.  That is the assumption, stated as such in the help.
* **The measurement error carried to the log scale** by the delta method: ``log y`` has variance about ``sd(y)^2 / y^2``, with ``sd`` the model's own measurement error at
  the medians of its priors (a floor and a proportional part, ``Config.point_noise``).  Points within ``MIN_SNR`` noise SDs of zero (where the logarithm of a noisy value is
  not near the logarithm of the signal) are left out of that sample, like the points it lacks: they say little about the shape on the log scale anyway (their variance
  is large).  So ``z_i = log y_i ~ N(c_i 1, A Kt + s2 I + diag(v_i))`` on the points the sample keeps, ``Kt`` the kernel centred with the quadrature weights and divided by
  its average variance (exactly the covariance of ``Bl alpha`` before truncation), ``A = amp^2`` the latent amplitude, ``s2`` a nugget on the log scale (what the mixture
  and the background add), ``v_i`` the delta-method variances.
* **The constant** ``c_i`` has a flat prior and is integrated out: the restricted (REML) likelihood (Patterson and Thompson 1971), ``-1/2 [log|C| + log(1'C^-1 1) + r'C^-1 r]``
  with ``r`` the residual after the generalised least-squares constant.
* **The search**: Nelder-Mead on the log length-scales, ``log A`` and ``log s2`` jointly, on a coarse copy of the points (at most ``TARGET`` points) and at most
  ``MAX_SAMPLES`` samples (evenly spread in size); the points a sample does not keep get a variance of ``BIG``, so every sample is a matrix of the same size and one batched
  Cholesky factorisation serves all of them per evaluation (the contribution of such a point is a constant that is removed).  The kernels compare by their maximised
  restricted likelihood (the same number of parameters each).

What follows on the latent scale is in ``gpchoice``: the truncation rule (theorem D.1 holds for the latent log-function; the share of the eigenvalue sum is scale free) and
the noise check, which compares the prior expected truncation error of the latent function with the measurement error after the transformation (``delta f = f delta g``).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

from fluoviz.analysis.fpca.hyper import variogram_estimate
from fluoviz.analysis.fpca.kernels import kernel_points

TARGET = 150             # the most points of the coarse copy
MAX_SAMPLES = 40         # the most samples the likelihood uses
MIN_SNR = 3.0            # a point is kept on the log scale when the value is at least this many noise SDs above zero
BIG = 1e8                # the variance given to a point a sample does not keep
MAX_EVALS = 240          # Nelder-Mead evaluations per kernel


def noise_var(Y: np.ndarray, floor: float, cv: float, sharp: float | None = None) -> np.ndarray:
    """The variance of the measurement error at the values ``Y`` as the model has it (``mblfplus.noise.noise_sd``: the floor and the proportional part joined by a smooth
    maximum of sharpness ``sharp``; without ``sharp``, ``floor^2 + (cv Y)^2``)."""
    Y = np.asarray(Y, float)
    if sharp is None:
        return float(floor) ** 2 + (float(cv) * Y) ** 2
    from .. import vendor  # noqa: F401  (puts the vendored packages on sys.path)
    from mblfplus.noise import noise_sd
    with np.errstate(all="ignore"):
        return noise_sd(np.abs(Y), float(floor), float(cv), float(sharp)) ** 2


def log_data(Y: np.ndarray, floor: float, cv: float, sharp: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``(Z, V)``: ``log Y`` and its delta-method variance ``sd^2 / Y^2`` (``sd`` the measurement error, ``noise_var``) where ``Y`` is at least ``MIN_SNR`` SDs above zero,
    NaN elsewhere."""
    Y = np.asarray(Y, float)
    with np.errstate(all="ignore"):
        sd2 = noise_var(Y, floor, cv, sharp)
        ok = np.isfinite(Y) & (Y > 0) & (Y > MIN_SNR * np.sqrt(sd2))
        Z = np.where(ok, np.log(np.where(ok, Y, 1.0)), np.nan)
        V = np.where(ok, sd2 / np.where(ok, Y, 1.0) ** 2, np.nan)
    return Z, V


def centred_kernel(kind: str, lengths, coords: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, float]:
    """The unit kernel on the points centred with the weights ``w`` (summing to one) and divided by its average variance: ``(Kt, nu)``, ``nu = 1 - w'Kw`` the average
    variance of the centred unit kernel (so a stationary process of variance ``A / nu`` has a centred version of average variance ``A``)."""
    K = kernel_points(kind, "separable", lengths, coords)
    Kw = K @ w
    wKw = float(w @ Kw)
    Kc = K - Kw[:, None] - Kw[None, :] + wKw
    nu = max(1.0 - wKw, 1e-12)
    return Kc / nu, nu


class LatentLikelihood:
    """The restricted likelihood of the log-shapes (see the module text) of the samples ``Z`` ``(n, m)`` with delta-method variances ``V`` (NaN = not kept) at ``coords``
    with weights ``w``."""

    def __init__(self, Z: np.ndarray, V: np.ndarray, coords: np.ndarray, w: np.ndarray):
        Z, V = np.asarray(Z, float), np.asarray(V, float)
        ok = np.isfinite(Z) & np.isfinite(V)
        self.ok = ok
        self.n_kept = ok.sum(axis=1)
        self.Z = np.where(ok, Z, 0.0)
        self.V = np.where(ok, V, BIG)
        self.coords, self.w = np.asarray(coords, float), np.asarray(w, float) / float(np.sum(w))
        self.n_samples, self.n_values = int(Z.shape[0]), int(ok.sum())
        self.big = float((~ok).sum()) * np.log(BIG)

    def value(self, kind: str, lengths, A: float, s2: float) -> float:
        """The restricted log-likelihood (the constant of the points not kept removed)."""
        Kt, _ = centred_kernel(kind, lengths, self.coords, self.w)
        m = Kt.shape[0]
        C = A * Kt[None, :, :] + np.einsum("ij,nj->nij", np.eye(m), s2 + self.V)
        L = np.linalg.cholesky(C)
        rhs = np.stack([self.Z, np.ones_like(self.Z)], axis=2)
        sol = np.stack([solve_triangular(L[i], rhs[i], lower=True, check_finite=False) for i in range(self.n_samples)])     # L^-1 [z, 1]
        a, b = sol[:, :, 0], sol[:, :, 1]
        bb = np.einsum("nm,nm->n", b, b)
        ab = np.einsum("nm,nm->n", a, b)
        aa = np.einsum("nm,nm->n", a, a)
        quad = aa - ab ** 2 / bb
        logdet = 2.0 * np.sum(np.log(np.diagonal(L, axis1=1, axis2=2)), axis=1)
        dof = self.n_kept - 1
        return float(-0.5 * (np.sum(logdet) - self.big + np.sum(np.log(bb)) + np.sum(quad) + np.sum(dof) * np.log(2 * np.pi)))


def coarse_pick(dom, target: int) -> tuple:
    """The coarse copy of a FluoViz domain (``Domain.coarsen``) and the positions of its points among the domain's."""
    coarse, strides = dom.coarsen(target)
    gi, cgi = dom.grid_index(), coarse.grid_index()
    pos = {tuple(int(g[j]) for g in gi): j for j in range(dom.m)}
    pick = np.array([pos[tuple(int(c[j]) * s for c, s in zip(cgi, strides))] for j in range(coarse.m)], int)
    return coarse, pick


def spread_samples(Y: np.ndarray, n: int) -> np.ndarray:
    """At most ``n`` rows of ``Y`` evenly spread in size (root mean square of the finite values), all when there are fewer."""
    size = np.sqrt(np.nanmean(np.where(np.isfinite(Y), Y, np.nan) ** 2, axis=1))
    order = np.argsort(np.nan_to_num(size, nan=-1.0), kind="stable")
    if order.size <= n:
        return np.sort(order)
    return np.sort(order[np.unique(np.round(np.linspace(0, order.size - 1, n)).astype(int))])


def fit_kernel(lik: LatentLikelihood, kind: str, lo: np.ndarray, hi: np.ndarray, start_lengths, start_A: float, start_s2: float, given=None) -> dict:
    """The length-scales (unless ``given``), ``A`` and ``s2`` of one kernel by maximum restricted likelihood (Nelder-Mead on their logs)."""
    d = lo.size
    cache: dict = {}
    lo_all = np.r_[lo, np.log(1e-4), np.log(1e-8)]
    hi_all = np.r_[hi, np.log(1e3), np.log(10.0)]

    def full(x):
        return (np.log(np.asarray(given, float)) if given is not None else x[:d]), x[-2], x[-1]

    def nll(x):
        x = np.clip(x, lo_all if given is None else lo_all[d:], hi_all if given is None else hi_all[d:])
        key = tuple(np.round(x, 4))
        if key not in cache:
            ll, la, ls = full(x)
            try:
                cache[key] = lik.value(kind, np.exp(ll), float(np.exp(la)), float(np.exp(ls)))
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                cache[key] = -np.inf
        return -cache[key]

    x0 = np.r_[np.clip(np.log(np.asarray(start_lengths, float)), lo, hi), np.log(start_A), np.log(start_s2)]
    if given is not None:
        x0 = x0[d:]
    r = minimize(nll, x0, method="Nelder-Mead", options={"xatol": 1e-2, "fatol": 1e-3, "maxfev": MAX_EVALS})
    x = np.clip(r.x, lo_all if given is None else lo_all[d:], hi_all if given is None else hi_all[d:])
    ll, la, ls = full(x)
    lengths = np.exp(ll)
    _, nu = centred_kernel(kind, lengths, lik.coords, lik.w)
    at_edge = [False] * d if given is not None else [bool(abs(v - a) < 0.02 or abs(v - b) < 0.02) for v, a, b in zip(ll, lo, hi)]
    return {"kernel": kind, "lengths": [float(v) for v in lengths], "loglik": float(-nll(x)), "amplitude": float(np.exp(la)), "noise_variance": float(np.exp(ls)),
            "process_variance": float(np.exp(la) / nu), "evaluations": len(cache), "at_edge": at_edge}


def choose_latent(Y: np.ndarray, dom, floor: float, cv: float, kinds, lo, hi, given=None, sharp: float | None = None) -> dict:
    """The candidates on the latent scale for the samples ``Y`` ``(N, m)`` on the points of the FluoViz domain ``dom`` (in its order): ``{candidates, n_samples, n_points,
    n_values, Z (the log data on the domain), V}``."""
    Z, V = log_data(Y, floor, cv, sharp)
    keep = np.isfinite(Z).sum(axis=1) >= 3
    Z, V, Yk = Z[keep], V[keep], np.asarray(Y, float)[keep]
    coarse, pick = coarse_pick(dom, TARGET)
    rows = spread_samples(Yk, MAX_SAMPLES)
    lik = LatentLikelihood(Z[rows][:, pick], V[rows][:, pick], coarse.coords(), coarse.w)
    with np.errstate(all="ignore"):
        Zc = Z - np.nanmean(Z, axis=1, keepdims=True)
    A0 = float(np.nanvar(Zc)) if np.isfinite(Zc).any() else 1.0
    A0 = min(max(A0, 1e-3), 1e2)
    cands = []
    for kd in kinds:
        if given is None:
            try:
                vg = variogram_estimate(np.vstack([Zc, -Zc]), dom, kd)["lengths"]
            except Exception:                                                    # noqa: BLE001 - a variogram that cannot be fitted only loses the start
                vg = [np.nan] * dom.d
            start = [x if np.isfinite(x) and x > 0 else float(np.sqrt(s * e)) for x, s, e in zip(vg, dom.step(), dom.extent())]
        else:
            start = list(given)
        cands.append(fit_kernel(lik, kd, np.asarray(lo, float), np.asarray(hi, float), start, A0, 0.05 * A0, given))
    return {"candidates": cands, "n_samples": lik.n_samples, "n_points": int(coarse.m), "n_values": lik.n_values, "Z": Z, "V": V, "Y": Yk}

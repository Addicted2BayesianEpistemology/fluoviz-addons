"""The feasible set within the noise (1.4.0; audit item 1).

The vendored ``feasible_set`` (``mblfplus.identification.shear_intervals``) takes the bound of a non-negative matrix factorisation: the shear ``S_k - a S_l`` (with
``eta_l + a eta_k``) is allowed while it stays non-negative at every point, ``a <= min_t S_k(t) / S_l(t)``.  In NMF a loading can be exactly zero, and then the minimum is
set by measured data.  Here every shape is ``exp`` of a Gaussian-process sum, strictly positive everywhere, so the minimum is always reached in the far tails, where both
shapes are orders of magnitude below the noise: what the prior extrapolates, not what the data say.  The likelihood cannot tell ``S_k - a S_l`` from ``S_k`` wherever the
negative part is below the noise, so the strict bound makes the classes look better identified than they are.

Here a shear is allowed while what it makes negative stays within ``C`` (2) measurement-error SDs, the noise the model itself has (``mblfplus.noise.noise_sd`` with the
drawn floor, coefficient of variation and sharpness, at the mean fitted signal of the point):

* shapes: ``a <= min_t (S_k(t) + C sd(t) / eta_k*) / S_l(t)``, with ``eta_k*`` the 90 % quantile of the scores of class k over the samples (a sample with a large score of k
  shows the negative part best) and ``sd(t)`` at the mean signal of the samples at t;
* scores: ``eta_il + a eta_ik >= -C / ||S_l / sd_i||``: a negative score of class l in sample i is seen through the whole of its shape, so the tolerance is C over the
  signal-to-noise norm of the shape in that sample (``sd_i`` at the sample's own fitted signal).

The strict bound is kept next to it (``strict_lower`` / ``strict_upper``, ``strict_removal_low`` / ``_high``): both are reported, the noise-aware one is the one the verdicts
use.  Draw by draw, like ``feasible_set``; only classes of the same kind are sheared."""
from __future__ import annotations

import numpy as np

from .. import vendor  # noqa: F401  (puts the vendored packages on sys.path)
from mblfplus.identification import removal_ranges, shear_intervals
from mblfplus.noise import noise_sd

C = 2.0                   # measurement-error SDs a negative part may reach before the data see it
Q_SCORE = 0.9             # the quantile of the scores of a class that shows a negative part


def _noise_sd(fit, d: int, mu: np.ndarray, idx) -> np.ndarray:
    """The SD of the measurement error of mode d at the signal ``mu`` ``(S, ...)``, per draw (S = the draws of ``idx`` flattened over the chains)."""
    S = mu.shape[0]
    if fit.noise == "constant":
        sd = np.sqrt(fit._flat("psi2", idx)[:, d - 1])
        return np.broadcast_to(sd.reshape((S,) + (1,) * (mu.ndim - 1)), mu.shape)
    par = [fit._flat(k, idx)[:, d - 1].reshape((S,) + (1,) * (mu.ndim - 1)) for k in ("sigma0", "cv", "sharp")]
    return noise_sd(np.abs(mu), *par)


def noise_intervals(fit, idx, c: float = C):
    """``(lower, upper, strict_lower, strict_upper)`` ``(S, K, K)``: entry [k, l] the interval of the shear that subtracts class l from class k, within the noise and strict."""
    surf = [fit._surface_draws(d, idx) for d in range(1, fit.D + 1)]             # per mode (chain, draw, M_d, K)
    f = np.concatenate(surf, axis=2)
    S_ = f.shape[0] * f.shape[1]
    f = f.reshape((S_,) + f.shape[2:])                                             # (S, M, K)
    eta = fit.scores()[:, idx].reshape((S_, fit.X.shape[0], fit.K))               # (S, N, K)
    slo, sup = shear_intervals(f, eta)
    K = fit.K
    # the noise per mode: at the mean signal of the samples (shapes) and at every sample's own signal (scores)
    tol_t, snr2 = [], np.zeros((S_, eta.shape[1], K))
    for d, sd_ in enumerate(surf, start=1):
        fd = sd_.reshape((S_,) + sd_.shape[2:])                                    # (S, M_d, K)
        mu_i = np.einsum("snk,smk->snm", eta, fd)                                  # (S, N, M_d) every sample's signal
        sd_i = _noise_sd(fit, d, mu_i, idx)
        snr2 += np.einsum("smk,snm->snk", fd ** 2, 1.0 / np.maximum(sd_i, 1e-300) ** 2)
        tol_t.append(_noise_sd(fit, d, mu_i.mean(axis=1), idx))                    # (S, M_d)
    sd_t = np.concatenate(tol_t, axis=1)                                           # (S, M)
    eta_q = np.quantile(eta, Q_SCORE, axis=1)                                      # (S, K)
    tol_score = c / np.sqrt(np.maximum(snr2, 1e-300))                               # (S, N, K): the tolerance of a score of class l in sample i
    lower, upper = np.zeros_like(slo), np.zeros_like(sup)
    for k in range(K):
        for l in range(K):
            if k == l:
                continue
            sl = f[..., l]
            sk = f[..., k] + c * sd_t / np.maximum(eta_q[:, k], 1e-300)[:, None]
            ratio = np.where(sl > 0, sk / np.where(sl > 0, sl, 1.0), np.inf)
            upper[:, k, l] = np.min(ratio, axis=-1)
            ek, el = eta[..., k], eta[..., l] + tol_score[..., l]
            r = np.where(ek > 0, el / np.where(ek > 0, ek, 1.0), np.inf)
            lower[:, k, l] = -np.min(r, axis=-1)
    return lower, upper, slo, sup


def feasible_set(fit, max_draws: int = 200, x_out=None, x_in=None, c: float = C) -> dict:
    """``fit.feasible_set`` within the noise: ``lower``, ``upper`` (draws, K, K) within ``c`` SDs of the measurement error, ``strict_lower`` / ``strict_upper`` the exact
    non-negativity of the vendored package; with ``x_out`` (and ``x_in``) the removal and its range over the shears, both ways (``removal_low`` / ``_high`` and
    ``strict_removal_low`` / ``_high``)."""
    idx = fit._index(max_draws)
    lower, upper, slo, sup = noise_intervals(fit, idx, c)
    g = np.asarray(fit.groups)
    same = g[:, None] == g[None, :]
    lower, upper, slo, sup = (np.where(same, x, 0.0) for x in (lower, upper, slo, sup))
    out = {"lower": lower, "upper": upper, "strict_lower": slo, "strict_upper": sup, "c": float(c)}
    if x_out is not None:
        R = fit.removals(x_out, x_in)[:, idx].reshape(-1, fit.K)
        xin = np.zeros(fit.X.shape[1]) if x_in is None else np.asarray(x_in, dtype=float).reshape(-1)
        eta_in = np.exp(np.log(fit._flat("size", idx)) + fit._flat("beta", idx) @ xin)
        lo, hi = removal_ranges(R, eta_in, lower, upper)
        slo_, shi_ = removal_ranges(R, eta_in, slo, sup)
        out.update(removal=R, removal_low=lo.min(axis=1), removal_high=hi.max(axis=1), strict_removal_low=slo_.min(axis=1), strict_removal_high=shi_.max(axis=1))
    return out

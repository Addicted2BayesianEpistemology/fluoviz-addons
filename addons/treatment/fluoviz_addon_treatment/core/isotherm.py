"""The apparent isotherm of a dose series: the Freundlich line fitted through the mass balance, and the usual log-log line beside it.

Mass balance of a bottle: ``S0 - S = D * K * S ** m`` with ``m = 1/n`` (the exponent).  As a fraction ``t = S / S0``: ``t + (kappa * D) * t ** m = 1`` with ``kappa = K * S0 ** (m - 1)``, the
loading per unit of starting signal at the starting signal (1 / dose).  ``kappa`` compares two read-outs, ``K`` does not: its unit is the unit of the read-out to the power ``1 - m``.  The signal ``S``
is fitted against the dose, which is known, with ``S0`` free and the dose-zero bottles in the fit; the usual line puts ``S`` on both axes.

With a part that does not adsorb (``f``): ``S = S0 * (f + (1 - f) * t)`` and ``t + (kappa * D) * t ** m = 1``, the Freundlich line in ``S - f * S0``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

from .dose import DoseError, _limits, sse_of, usable

LOG_M = (np.log(0.05), np.log(8.0))                # the exponents 1/n that are allowed
MIN_DOSES = 3


def remaining(u: np.ndarray, m) -> np.ndarray:
    """``t`` with ``t + u * t ** m = 1`` (``u >= 0``).  Newton's method in ``z = log t`` from the right of the root: the function is increasing and convex, so every step stays on that side."""
    u, m = np.broadcast_arrays(np.asarray(u, float), np.asarray(m, float))
    lu = np.log(np.maximum(u, 1e-300))
    z = np.minimum(0.0, -lu / m)
    for _ in range(60):
        a, b = np.exp(z), np.exp(np.clip(lu + m * z, -700, 700))
        step = (a + b - 1) / (a + m * b)
        z = z - step
        if np.max(np.abs(step), initial=0.0) < 1e-12:
            break
    return np.where(u > 0, np.exp(z), 1.0)


def shape(dose, kappa, m, f=0.0) -> np.ndarray:
    return f + (1 - f) * remaining(np.asarray(dose, float) * kappa, m)


def _profile_m(d, y, logm: np.ndarray, error: str, floor: bool):
    """For every ``log m``: the smallest sum of squares over ``kappa`` (and ``f``), and where it is."""
    dp = d[d > 0]
    lk = np.linspace(-np.log(dp.max()) - 6, -np.log(dp.min()) + 8, 41)
    G = np.linspace(0.0, 0.99, 12) if floor else np.zeros(1)
    n = logm.size
    K, F = (z.ravel()[None, :].repeat(n, 0) for z in np.meshgrid(lk, G, indexing="ij"))
    sk, sf = lk[1] - lk[0], (G[1] - G[0]) if floor else 0.0
    M = np.exp(logm)[:, None, None]
    for _ in range(8):
        t = remaining(np.exp(K)[..., None] * d, M)
        s, _s0 = sse_of(y, F[..., None] + (1 - F)[..., None] * t, error)
        k = np.argmin(np.where(np.isfinite(s), s, np.inf), axis=1)
        i = np.arange(n)
        bk, bf, bs = K[i, k], F[i, k], s[i, k]
        sk, sf = sk * 0.45, sf * 0.45
        ok, of = (z.ravel() for z in np.meshgrid(np.arange(-2, 3), np.arange(-2, 3) if floor else np.zeros(1), indexing="ij"))
        K, F = bk[:, None] + sk * ok, np.clip(bf[:, None] + sf * of, 0.0, 0.9999)
    return bs, bk, bf


@dataclass
class IsoFit:
    error: str
    s0: float
    kappa: float
    m: float
    f: float
    sse: float
    nu: int
    m_lo: float | None                              # None: the interval reaches the end of the exponents that are allowed
    m_hi: float | None
    floor: bool

    @property
    def K(self) -> float:
        """The coefficient in the units of the read-out (without a part that does not adsorb)."""
        return float(self.kappa * self.s0 ** (1 - self.m))

    @property
    def sigma(self) -> float:
        s = float(np.sqrt(self.sse / self.nu))
        return s if self.error == "relative" else s / self.s0

    def phi(self, dose) -> np.ndarray:
        return shape(dose, self.kappa, self.m, self.f)


def fit_isotherm(dose, y, error: str = "relative", floor: bool = False, level: float = 0.95) -> IsoFit:
    keep = usable(dose, y, error)
    d, s = np.asarray(dose, float)[keep], np.asarray(y, float)[keep]
    nd = np.unique(d[d > 0]).size
    k = 4 if floor else 3
    if nd < MIN_DOSES + int(floor) or d.size <= k:
        raise DoseError(f"The apparent isotherm needs bottles at {MIN_DOSES + int(floor)} or more different doses above zero and at least {k + 1} bottles.")
    grid = np.linspace(*LOG_M, 57)
    p, lk, f = _profile_m(d, s, grid, error, floor)
    i = int(np.argmin(p))
    x0 = np.array([grid[i], lk[i], f[i]])
    free = slice(0, 3 if floor else 2)

    def par(x):
        z = x0.copy()
        z[free] = x
        return z

    def resid(x):
        z = par(x)
        ph = shape(d, np.exp(z[1]), np.exp(z[0]), z[2])
        if error == "relative":
            r = np.log(s) - np.log(np.maximum(ph, 1e-300))
            return r - r.mean()
        return (s - ph * (s @ ph) / (ph @ ph)) / np.abs(s).max()

    lo = np.array([LOG_M[0], lk.min() - 20, 0.0])
    hi = np.array([LOG_M[1], lk.max() + 20, 0.99995])
    x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
    sol = optimize.least_squares(resid, x0[free], bounds=(lo[free], hi[free]), xtol=1e-12, ftol=1e-12, x_scale="jac")
    best = par(sol.x) if 2 * sol.cost < (resid(x0[free]) ** 2).sum() else x0
    m, kappa, ff = float(np.exp(best[0])), float(np.exp(best[1])), float(best[2]) if floor else 0.0
    sse, s0 = sse_of(s, shape(d, kappa, m, ff), error)
    sse = max(float(sse), 1e-18 * (1.0 if error == "relative" else float((s * s).sum())))
    nu = d.size - k
    a, b = _limits(grid, p, sse * (1 + stats.f.ppf(level, 1, nu) / nu), (np.log(m), sse))
    return IsoFit(error, float(s0), kappa, m, ff, sse, int(nu), None if a is None else min(float(np.exp(a)), m), None if b is None else max(float(np.exp(b)), m), floor)


def floor_test(plain: IsoFit, with_floor: IsoFit) -> float:
    """The test of "every part adsorbs" (F with one parameter, approximate because the part cannot be negative)."""
    F = max(plain.sse - with_floor.sse, 0.0) / max(with_floor.sse / with_floor.nu, 1e-300)
    return float(stats.f.sf(F, 1, with_floor.nu))


# ----------------------------------------------------------------------------- the usual line
def loglog(dose, y, s0: float) -> dict | None:
    """The usual plot: ``log10 q`` against ``log10 S`` with ``q = (S0 - S) / D``, and the least-squares line.  Bottles with ``S >= S0`` or ``S <= 0`` cannot be drawn (counted)."""
    d, s = np.asarray(dose, float), np.asarray(y, float)
    pos = np.isfinite(d) & np.isfinite(s) & (d > 0)
    ok = pos & (s > 0) & (s < s0)
    q = np.where(ok, (s0 - s) / np.where(d > 0, d, 1.0), np.nan)
    out = {"index": np.flatnonzero(ok), "signal": s[ok], "loading": q[ok], "dose": d[ok], "removal": 1 - s[ok] / s0, "n": int(ok.sum()), "n_lost": int(pos.sum() - ok.sum()),
           "slope": None, "slope_se": None, "intercept": None, "r2": None}
    if ok.sum() >= 3 and np.ptp(np.log(s[ok])) > 0:
        r = stats.linregress(np.log10(s[ok]), np.log10(q[ok]))
        out.update(slope=float(r.slope), slope_se=float(r.stderr), intercept=float(r.intercept), r2=float(r.rvalue ** 2))
    return out


def usual_slope_bias(fit: IsoFit, dose, n_sim: int = 400, seed: int = 0) -> dict | None:
    """What the usual line gives for data that follow ``fit`` exactly, with the scatter that was found: the median of its slope and the range of 90 % of the simulations."""
    d = np.asarray(dose, float)
    d = d[np.isfinite(d)]
    z, pos = d == 0, d > 0
    if not z.any() or pos.sum() < 3:
        return None
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((n_sim, d.size)) * fit.sigma
    t = fit.phi(d)
    S = t * np.exp(e) if fit.error == "relative" else t + e
    q = S[:, z].mean(axis=1, keepdims=True) - S[:, pos]
    ok = (q > 0) & (S[:, pos] > 0)
    x = np.log(np.where(ok, S[:, pos], 1.0))
    yv = np.log(np.where(ok, q, 1.0)) - np.log(d[pos])
    w = ok.astype(float)
    n = w.sum(axis=1)
    n1 = np.maximum(n, 1)[:, None]
    dx, dy = (x - (w * x).sum(1, keepdims=True) / n1) * w, (yv - (w * yv).sum(1, keepdims=True) / n1) * w
    use = (n >= 3) & ((dx * dx).sum(1) > 0)
    if use.sum() < 20:
        return None
    b = (dx * dy).sum(1)[use] / (dx * dx).sum(1)[use]
    return {"median": float(np.median(b)), "lo": float(np.quantile(b, 0.05)), "hi": float(np.quantile(b, 0.95)), "true": fit.m, "n": int(use.sum())}


# ----------------------------------------------------------------------------- one water at several dilutions
def compare_dilutions(series: list[tuple], error: str = "relative") -> dict:
    """``series``: ``(dose, y)`` of every dilution.  Three descriptions: an isotherm for every dilution (own ``K`` and exponent); one isotherm ``K, m`` for all (what a single substance does);
    and one curve of the fraction remaining for all (what remains does not depend on the dilution).  Both shared descriptions are tested against the separate ones (F, approximate)."""
    fits = [fit_isotherm(d, y, error) for d, y in series]
    J = len(fits)
    data = []
    for (d, y) in series:
        k = usable(d, y, error)
        data.append((np.asarray(d, float)[k], np.asarray(y, float)[k]))
    scale = [1.0 if error == "relative" else f.s0 for f in fits]

    def total(kappas, m, s0s=None):
        out = []
        for j, (d, y) in enumerate(data):
            ph = remaining(d * kappas[j], m)
            if error == "relative":
                r = np.log(y) - np.log(ph)
                out.append(r - (r.mean() if s0s is None else np.log(s0s[j])))
            else:
                s0 = (y @ ph) / (ph @ ph) if s0s is None else s0s[j]
                out.append((y - s0 * ph) / scale[j])
        return np.concatenate(out)

    sep = sum(float((total([f.kappa] * J, f.m)[a:b] ** 2).sum()) for f, (a, b) in zip(fits, _slices(data)))
    nu = sum(len(d) for d, _ in data) - 3 * J
    ls0 = np.array([np.log(f.s0) for f in fits])
    starts = [np.log(f.m) for f in fits] + [np.log(0.5), 0.0, np.log(2.0)]
    lk0 = float(np.mean([np.log(f.kappa) for f in fits]))
    best_iso = best_frac = None
    lo_m, hi_m = LOG_M
    for lm in starts:
        lm = float(np.clip(lm, lo_m + 1e-6, hi_m - 1e-6))
        a = optimize.least_squares(lambda x: total(np.exp(x[0] + (np.exp(x[1]) - 1) * x[2:]), np.exp(x[1]), np.exp(x[2:])),
                                   np.r_[lk0 - (np.exp(lm) - 1) * ls0.mean(), lm, ls0], bounds=(np.r_[-np.inf, lo_m, -np.inf * np.ones(J)], np.r_[np.inf, hi_m, np.inf * np.ones(J)]), x_scale="jac")
        b = optimize.least_squares(lambda x: total([np.exp(x[0])] * J, np.exp(x[1])), [lk0, lm], bounds=([-np.inf, lo_m], [np.inf, hi_m]), x_scale="jac")
        best_iso = a if best_iso is None or a.cost < best_iso.cost else best_iso
        best_frac = b if best_frac is None or b.cost < best_frac.cost else best_frac
    q = 2 * (J - 1)
    s2 = max(sep / nu, 1e-300)

    def test(cost):
        F = max(2 * cost - sep, 0.0) / q / s2
        return {"F": float(F), "p": float(stats.f.sf(F, q, nu))}

    return {"n_series": J, "nu": int(nu), "one_isotherm": {**test(best_iso.cost), "m": float(np.exp(best_iso.x[1]))},
            "same_fraction": {**test(best_frac.cost), "m": float(np.exp(best_frac.x[1])), "kappa": float(np.exp(best_frac.x[0]))}, "exponents": [f.m for f in fits]}


def _slices(data):
    a = 0
    for d, _ in data:
        yield a, a + len(d)
        a += len(d)

"""Dose series: the fraction of a read-out that remains against the dose, with intervals from the profile of the error.

The curve is ``S(D) = S0 * phi(D)`` with ``phi(D) = f + (1 - f) / (1 + (D / D50) ** h)``: ``S0`` is the signal without carbon (a parameter, estimated from the dose-zero bottles and
the others together), ``D50`` and ``h`` the position and the steepness, ``f`` the part that no dose removes.  The dose is known without error, so it stays on the x axis.

Every question about the curve ("which dose removes half?", "how much remains at 10 mg/L?") is the same constraint: the curve passes through a point ``(D, v)``.  :func:`profile`
gives the smallest sum of squares of the curves through a point, over ``h``, ``f`` and ``S0``, by a grid that is refined five times (no starting values, so no local minimum by accident).
An interval holds the points whose sum of squares is below ``SSE_min * (1 + F(1, nu) / nu)``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, stats

ERRORS = ("relative", "constant")
FLOORS = ("free", "zero")
LOG_H = (np.log(0.2), np.log(8.0))                 # the steepness h that is allowed
G_MAX = 0.999                                      # f = g * v, g below this
LOGIT_V = np.linspace(-9.0, 9.0, 73)               # the fraction remaining, for the search of v
MIN_DOSES = {"free": 4, "zero": 3}                 # different doses above zero that a fit needs


class DoseError(ValueError):
    """The bottles do not allow the fit; the message says why, in words for the page."""


# ----------------------------------------------------------------------------- the error of a shape
def sse_of(y: np.ndarray, phi: np.ndarray, error: str) -> tuple[np.ndarray, np.ndarray]:
    """``(sum of squares, S0)`` of the shapes ``phi (..., n)`` for the signals ``y (n)``, with the best ``S0``.  ``relative``: errors proportional to the signal (differences of
    logarithms); ``constant``: errors of one size."""
    if error == "relative":
        r = np.log(y) - np.log(np.maximum(phi, 1e-300))
        m = r.mean(axis=-1)
        return ((r - m[..., None]) ** 2).sum(axis=-1), np.exp(m)
    a = (phi * y).sum(axis=-1)
    b = (phi * phi).sum(axis=-1)
    return np.maximum((y * y).sum() - a * a / b, 0.0), a / b


def curve(dose, d50: float, h: float, f: float) -> np.ndarray:
    d = np.asarray(dose, float)
    with np.errstate(divide="ignore", over="ignore"):
        return f + (1 - f) / (1 + (d / d50) ** h)


def _through(dose, D0, v, logh, g):
    """The curves through ``(D0, v)``: ``u = (1 - v) / (v - f) * (D / D0) ** h``, ``phi = f + (1 - f) / (1 + u)``, with ``f = g * v``.  Arrays broadcast; a last axis for the bottles is added."""
    f = g * v
    lr = np.log((1 - v) / (v - f))[..., None]
    pos = dose > 0
    ld = np.where(pos, np.log(np.where(pos, dose, 1.0)), 0.0)
    e = np.clip(lr + np.exp(logh)[..., None] * (ld - np.log(D0)[..., None]), -700, 700)
    u = np.where(pos, np.exp(e), 0.0)
    return f[..., None] + (1 - f)[..., None] / (1 + u)


def profile(dose, y, D0, v, error: str = "relative", floor: str = "free", chunk: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The smallest sum of squares of the curves through the points ``(D0[i], v[i])``, and the ``log h`` and ``g`` of the best one."""
    D0, v = np.broadcast_arrays(np.asarray(D0, float), np.asarray(v, float))
    dose, y = np.asarray(dose, float), np.asarray(y, float)
    out = [np.empty(D0.size) for _ in range(3)]
    flat = D0.ravel(), v.ravel()
    for a in range(0, D0.size, chunk):
        d, w = flat[0][a:a + chunk], flat[1][a:a + chunk]
        m = d.size
        H = np.linspace(*LOG_H, 19)
        G = np.linspace(0.0, G_MAX, 11) if floor == "free" else np.zeros(1)
        lh, g = (z.ravel()[None, :].repeat(m, 0) for z in np.meshgrid(H, G, indexing="ij"))
        sh, sg = H[1] - H[0], (G[1] - G[0]) if floor == "free" else 0.0
        for _ in range(6):
            s, _s0 = sse_of(y, _through(dose, d[:, None], np.broadcast_to(w[:, None], lh.shape), lh, g), error)
            k = np.nanargmin(np.where(np.isfinite(s), s, np.inf), axis=1)
            i = np.arange(m)
            bh, bg, bs = lh[i, k], g[i, k], s[i, k]
            sh, sg = sh * 0.45, sg * 0.45
            oh, og = (z.ravel() for z in np.meshgrid(np.arange(-2, 3), np.arange(-2, 3) if floor == "free" else np.zeros(1), indexing="ij"))
            lh = np.clip(bh[:, None] + sh * oh, *LOG_H)
            g = np.clip(bg[:, None] + sg * og, 0.0, G_MAX)
        for o, z in zip(out, (bs, bh, bg)):
            o[a:a + chunk] = z
    return tuple(o.reshape(D0.shape) for o in out)


def _limits(grid: np.ndarray, s: np.ndarray, limit: float, best: tuple | None = None) -> tuple[float | None, float | None]:
    """Where ``s`` crosses ``limit`` on both sides of what lies below it; None where it is still below at the end of the grid.  ``best``: the place and the value of the minimum, which joins the grid
    (an interval can be narrower than a step of the grid).  Between two points the square root of the excess is a straight line, which is exact for a parabola."""
    if best is not None and grid[0] < best[0] < grid[-1]:
        k = int(np.searchsorted(grid, best[0]))
        grid, s = np.insert(grid, k, best[0]), np.insert(s, k, best[1])
    ok = np.flatnonzero(s <= limit)
    if not ok.size:
        k = int(np.argmin(s))
        return float(grid[k]), float(grid[k])
    low = min(float(s.min()), best[1] if best is not None else np.inf)
    a, b = ok[0], ok[-1]

    def cross(i, j):
        if not np.isfinite(s[j]):
            return float(grid[i])
        r = np.sqrt(np.maximum(np.array([s[i], s[j], limit]) - low, 0.0))
        return float(grid[i] + (r[2] - r[0]) / (r[1] - r[0]) * (grid[j] - grid[i])) if r[1] > r[0] else float(grid[i])

    return (None if a == 0 else cross(a, a - 1)), (None if b == len(grid) - 1 else cross(b, b + 1))


@dataclass
class DoseFit:
    dose: np.ndarray
    y: np.ndarray
    error: str
    floor: str
    s0: float
    d50: float
    h: float
    f: float
    sse: float
    nu: int
    limit: float                                    # sum of squares of the edge of a 95 % interval
    sse_flat: float                                 # one level for every dose
    level: float = 0.95
    notes: list = field(default_factory=list)

    @property
    def sigma(self) -> float:
        """The scatter of the bottles around the curve: relative (0.05 = 5 %), or as a fraction of S0 with a constant error."""
        s = float(np.sqrt(self.sse / self.nu))
        return s if self.error == "relative" else s / self.s0

    def phi(self, dose) -> np.ndarray:
        return curve(dose, self.d50, self.h, self.f)

    @property
    def p_flat(self) -> float:
        """The test of "the dose changes nothing" against the curve (F, approximate)."""
        q = (4 if self.floor == "free" else 3) - 1
        F = max(self.sse_flat - self.sse, 0.0) / q / max(self.sse / self.nu, 1e-300)
        return float(stats.f.sf(F, q, self.nu))

    def dose_for(self, removal: float) -> dict:
        """The dose that removes ``removal`` (0 to 1), with its interval.  ``value`` None: the fitted curve never removes that much.  ``hi`` None: the data set no upper limit."""
        v = 1.0 - removal
        dp = self.dose[self.dose > 0]
        lo, hi = np.log(dp.min() / 30), np.log(dp.max() * 100)
        grid = np.linspace(lo, hi, 141)
        s, _h, _g = profile(self.dose, self.y, np.exp(grid), v, self.error, self.floor)
        value = None
        if self.f < v:
            value = float(self.d50 * ((1 - v) / (v - self.f)) ** (1 / self.h))
            if value > dp.max() * 100:
                value = None
        a, b = _limits(grid, s, self.limit, None if value is None else (np.log(value), self.sse))
        never = value is None and float(s.min()) > self.limit             # no curve through this removal agrees with the bottles
        out = {"removal": float(removal), "value": value, "lo": None if (a is None or never) else float(np.exp(a)), "hi": None if (b is None or never) else float(np.exp(b)),
               "max_dose": float(dp.max()), "excluded": bool(never)}
        out["beyond"] = bool(value is None or value > dp.max())
        out["below"] = bool(value is not None and value < dp.min())
        if value is None:
            out["hi"] = None
        return out

    def remaining_at(self, dose) -> dict:
        """The fraction remaining at every dose of ``dose``, with its interval (arrays)."""
        d = np.atleast_1d(np.asarray(dose, float))
        lo, hi = np.ones(d.size), np.ones(d.size)
        pos = np.flatnonzero(d > 0)
        if pos.size:
            v = 1 / (1 + np.exp(-LOGIT_V))
            s, _h, _g = profile(self.dose, self.y, d[pos][:, None], v[None, :], self.error, self.floor)
            here = np.clip(self.phi(d), 1e-12, 1 - 1e-12)
            for j, i in enumerate(pos):
                a, b = _limits(LOGIT_V, s[j], self.limit, (np.log(here[i] / (1 - here[i])), self.sse))
                lo[i] = 0.0 if a is None else 1 / (1 + np.exp(-a))
                hi[i] = 1.0 if b is None else 1 / (1 + np.exp(-b))
        p = self.phi(d)
        return {"dose": d, "value": p, "lo": np.minimum(lo, p), "hi": np.maximum(hi, p)}


def usable(dose, y, error: str = "relative") -> np.ndarray:
    """The bottles a fit can use: a dose and a signal, and a positive signal when the error is relative."""
    d, s = np.asarray(dose, float), np.asarray(y, float)
    ok = np.isfinite(d) & np.isfinite(s) & (d >= 0)
    return ok & (s > 0) if error == "relative" else ok


def fit_dose(dose, y, error: str = "relative", floor: str = "free", level: float = 0.95) -> DoseFit:
    """Fit the curve to the bottles (``dose`` 0 = without carbon)."""
    if error not in ERRORS or floor not in FLOORS:
        raise ValueError("unknown error or floor")
    keep = usable(dose, y, error)
    d, s = np.asarray(dose, float)[keep], np.asarray(y, float)[keep]
    nd = np.unique(d[d > 0]).size
    if nd < MIN_DOSES[floor]:
        raise DoseError(f"The curve needs bottles at {MIN_DOSES[floor]} or more different doses above zero with a usable signal; there are {nd}.")
    k = 4 if floor == "free" else 3
    nu = d.size - k
    if nu < 1:
        raise DoseError(f"The curve has {k} parameters and needs at least {k + 1} bottles with a usable signal; there are {d.size}.")
    if error == "constant" and not s[d == d.min()].mean() > 0:
        raise DoseError("The signal without carbon is not positive.")
    dref = float(np.exp(np.log(d[d > 0]).mean()))
    v = 1 / (1 + np.exp(-LOGIT_V))
    p, lh, g = profile(d, s, dref, v, error, floor)
    i = int(np.argmin(p))
    v0, f0 = v[i], g[i] * v[i]
    x0 = np.array([np.log(dref * ((v0 - f0) / (1 - v0)) ** np.exp(-lh[i])), lh[i], f0])
    lo_b = np.array([np.log(d[d > 0].min()) - 12, LOG_H[0], 0.0])
    hi_b = np.array([np.log(d.max()) + 25, LOG_H[1], 0.9999])
    free = slice(0, 3 if floor == "free" else 2)

    def par(x):
        z = x0.copy()
        z[free] = x
        return z

    def resid(x):
        z = par(x)
        ph = curve(d, np.exp(z[0]), np.exp(z[1]), z[2])
        if error == "relative":
            r = np.log(s) - np.log(np.maximum(ph, 1e-300))
            return r - r.mean()
        return (s - ph * (s @ ph) / (ph @ ph)) / np.abs(s).max()

    x0 = np.clip(x0, lo_b + 1e-9, hi_b - 1e-9)
    best = x0
    sol = optimize.least_squares(resid, x0[free], bounds=(lo_b[free], hi_b[free]), xtol=1e-12, ftol=1e-12, x_scale="jac")
    if 2 * sol.cost < (resid(x0[free]) ** 2).sum():
        best = par(sol.x)
    d50, h, f = float(np.exp(best[0])), float(np.exp(best[1])), float(best[2]) if floor == "free" else 0.0
    sse, s0 = sse_of(s, curve(d, d50, h, f), error)
    sse = max(float(sse), 1e-18 * (1.0 if error == "relative" else float((s * s).sum())))
    fl, _ = sse_of(s, np.ones(d.size), error)
    lim = sse * (1 + stats.f.ppf(level, 1, nu) / nu)
    return DoseFit(d, s, error, floor, float(s0), d50, h, f, sse, int(nu), float(lim), float(fl), level)

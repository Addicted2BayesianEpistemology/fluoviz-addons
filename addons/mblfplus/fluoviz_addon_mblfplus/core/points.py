"""Which points of the data the model takes (1.3.0; SPEC section 2, "The points").  numpy only.

Per measurement the request says how (``Config.points``): ``all`` the data in the ranges, a ``share`` of them ``even``ly spread, or a share placed ``adaptive``ly, closer
where the samples bend; ``auto`` (the default) is all the data when they are at most ``AUTO_POINTS`` points, and otherwise the adaptive placement of that many.  A request
of an older version gives the spacings in nm instead (``steps``; ``data.pick_axis``), and reads exactly as before.

The points of the EEM stay a product grid: a set of emission wavelengths times a set of excitation wavelengths, at the pixels of the domain (the scatter is not data).
Everything downstream needs that (the pictures of the classes, the tensor-product basis, a saved model applied to new samples, the comparison of two fits), and the
quadrature weights of the vendored package already handle uneven spacings (``quadrature_weights``: the product of the trapezoid weights of the two axes).  Points are taken,
never averaged (an average of k pixels has a k times smaller noise variance, and the measurement-error model is made for single pixels).

**The adaptive placement** keeps the points from which the samples could be drawn again with the smallest error.  Between two kept wavelengths h apart a curve f is
replaced by the straight line through its ends; that error, squared and integrated, is ``h^5 f''^2 / 120`` (to leading order), and in units of the measurement error
``sigma(x)`` of the model (floor plus proportional, the medians of the noise priors) it is ``h^5 f''^2 / (120 sigma^2)``.  Summed over the samples and the intervals, it is
smallest for a fixed number of points when their density is ``rho(x) ~ a(x)^(1/5)``, ``a(x)`` the mean of ``f_i''(x)^2 / sigma_i(x)^2`` over the samples (the
equidistribution principle: de Boor 1974, "Good approximation by splines with variable knots. II"; Carey and Dinh 1985).  On a product grid the error of bilinear
interpolation is the sum of one such term per axis, so the best product grid takes each axis by its own density, with ``a`` averaged over the other axis, and splits
the points between the axes as ``n_em / n_ex = (A / B)^(1/4)``, ``A = (int a_em^(1/5))^5`` and ``B`` likewise (the error of n optimally placed points along an axis is
``A / (120 n^4)``).  Four practical points:

* ``f''`` is measured by second differences over the spacing the share would give evenly (``stride``), not over the instrument's spacing: what bends between two
  pixels cannot be kept anyway, and at the instrument's spacing the second differences of the noise (``6 sigma^2 / h^4``) would hide those of the signal.  The part of
  ``a`` the noise contributes is subtracted (exactly, for independent errors of the model's size) with two standard errors of its mean over the samples, and what is
  left is clipped at zero.
* The density is that of ``a + a0`` with ``a0 = 120 / h0^4`` (``h0`` the even spacing): a bend whose error at the even spacing is smaller than the measurement error does
  not call for more points.  Without this floor the fifth root would turn the smallest leftovers of the noise into large densities (the regularised monitor function of
  moving-mesh methods).
* A quarter of the density (``EVEN_SHARE``) is spread evenly, so that no part of the domain is left without points (the gap between two points is at most four times the
  even spacing), and the model still sees flat regions where a class might be.
* The first and the last wavelength of each axis are always kept.

The kernel of the basis is chosen on all the data in the ranges (``core.data``), not only on the points kept: the kernel describes the data, the placement only decides
where the model looks, and points crowded where the samples bend would otherwise pull the length-scales shorter.
"""
from __future__ import annotations

import numpy as np

METHODS = ("auto", "all", "even", "adaptive")
AUTO_POINTS = {"eem": 500, "abs": 250}    # ``auto``: all the data up to this many points, else the adaptive placement of this many (about the size of the 10 nm grid of earlier versions on a real EEM)
EVEN_SHARE = 0.25                         # the share of the density of the adaptive placement spread evenly
MIN_POINTS = {"eem": 20, "abs": 5}


def in_range(axis: np.ndarray, rng) -> np.ndarray:
    """Indices of the points of a sorted axis inside ``rng`` (``[lo, hi]`` nm; None = the whole axis)."""
    axis = np.asarray(axis, float)
    if rng is None:
        return np.arange(axis.size)
    return np.flatnonzero((axis >= float(rng[0]) - 1e-9) & (axis <= float(rng[1]) + 1e-9))


def place(u: np.ndarray, density: np.ndarray, n: int) -> np.ndarray:
    """``n`` distinct indices of the sorted positions ``u`` placed at the quantiles of ``density`` (one value per position; the trapezoid rule between positions), the
    first and the last always among them.  A constant density gives points evenly spread in nm."""
    u = np.asarray(u, float)
    N = u.size
    n = int(min(max(n, 1), N))
    if n >= N:
        return np.arange(N)
    if n == 1:
        return np.array([0])
    rho = np.maximum(np.asarray(density, float), 0.0)
    if not np.isfinite(rho).all() or rho.sum() <= 0:
        rho = np.ones(N)
    F = np.concatenate([[0.0], np.cumsum(0.5 * (rho[1:] + rho[:-1]) * np.diff(u))])
    F = F / F[-1] if F[-1] > 0 else np.linspace(0.0, 1.0, N)
    out = np.empty(n, int)
    last = -1
    for k, t in enumerate(np.linspace(0.0, 1.0, n)):
        j = int(np.argmin(np.abs(F - t)))
        j = min(max(j, last + 1), N - (n - k))                                    # distinct, increasing, and room left for the rest
        out[k] = last = j
    return out


def spacing(u: np.ndarray) -> float:
    """The mean distance between successive kept positions (nm)."""
    u = np.asarray(u, float)
    return float((u[-1] - u[0]) / (u.size - 1)) if u.size > 1 else 0.0


def bend(G: np.ndarray, u: np.ndarray, axis: int, stride: int, var: np.ndarray) -> np.ndarray:
    """``a(x)`` along ``axis`` (1 or 2) of the samples ``G`` ``(N, n1[, n2])`` (NaN = not measured) at positions ``u``: the mean over the samples (and the other axis) of the
    squared second divided difference over ``stride`` positions, divided by the variance ``var`` of the measurement error (same shape as ``G``), less what independent
    errors of that variance contribute and two standard errors of that mean, clipped at zero, plus the floor ``120 / h0^4`` (the bend whose error at the even spacing ``h0`` equals the measurement error); times the length of the other axis (so that the terms of the two axes add up).  Positions within ``stride`` of
    the ends take the nearest value."""
    G = np.moveaxis(np.asarray(G, float), axis, 1)
    V = np.moveaxis(np.asarray(var, float), axis, 1)
    n = G.shape[1]
    s = int(max(1, stride))
    out = np.full(n, np.nan)
    if n < 2 * s + 1:
        return np.zeros(n)
    j = np.arange(s, n - s)
    hl, hr = u[j] - u[j - s], u[j + s] - u[j]
    c1, c2 = 2.0 / ((hl + hr) * hr), 2.0 / ((hl + hr) * hl)
    shp = (1, -1) + (1,) * (G.ndim - 2)
    d2 = c1.reshape(shp) * G[:, j + s] - (c1 + c2).reshape(shp) * G[:, j] + c2.reshape(shp) * G[:, j - s]
    noise = (c1 ** 2 + c2 ** 2 + (c1 + c2) ** 2).reshape(shp)
    with np.errstate(all="ignore"):
        q = d2 ** 2 / V[:, j] - noise
        red = tuple(k for k in range(q.ndim) if k != 1)
        m = np.nanmean(q, axis=red)
        cnt = np.sum(np.isfinite(q), axis=red)
        se = np.nanstd(q, axis=red) / np.sqrt(np.maximum(cnt, 1))
    # only the bend that stands out of the noise: what is left after subtracting the noise is kept when it is more than two standard errors above zero (the fifth
    # root of the density would otherwise blow up the small positive leftovers of pure noise)
    out[j] = np.maximum(np.nan_to_num(m - 2.0 * se, nan=0.0), 0.0)
    out[: s] = out[s]
    out[n - s:] = out[n - s - 1]
    # the floor of the monitor function: a bend whose error of linear interpolation at the even spacing h0 (about h0^4 a / 120 in units of the noise variance) is
    # below the measurement error does not need more points, so a0 = 120 / h0^4 is added everywhere (where the samples are flat or only noisy, the points stay even)
    h0 = s * float(np.mean(np.diff(u)))
    return out + (120.0 / h0 ** 4 if h0 > 0 else 0.0)


def density(a: np.ndarray) -> np.ndarray:
    """The density of the adaptive placement: ``a^(1/5)`` over its mean, mixed with an even density (``EVEN_SHARE``)."""
    g = np.maximum(np.asarray(a, float), 0.0) ** 0.2
    if not g.size or g.mean() <= 0:
        return np.ones(g.size)
    return (1.0 - EVEN_SHARE) * g / g.mean() + EVEN_SHARE


def _error_size(u: np.ndarray, a: np.ndarray) -> float:
    """``(int a^(1/5))^5``: the interpolation error of an optimal placement of n points along this axis is this over ``120 n^4``."""
    g = np.maximum(np.asarray(a, float), 0.0) ** 0.2
    return float(np.sum(0.5 * (g[1:] + g[:-1]) * np.diff(u)) ** 5) if u.size > 1 else 0.0


def noise_var(Y: np.ndarray, floor: float, cv: float, sharp: float | None = None) -> np.ndarray:
    """The variance of the measurement error the noise priors expect at every value: the smooth maximum of the floor and the proportional part with the sharpness ``sharp``,
    as the likelihood has it (``mblfplus.noise.noise_sd``, 1.4.0, audit item 6: the fluorescence's sharpness of 0.6 gives about twice the SD of the form below at the knee);
    without ``sharp`` (requests before 1.4.0) ``floor^2 + (cv y)^2``."""
    if sharp is not None:
        from .. import vendor  # noqa: F401  (puts the vendored packages on sys.path)
        from mblfplus.noise import noise_sd
        with np.errstate(all="ignore"):
            return noise_sd(np.maximum(np.asarray(Y, float), 0.0), float(floor), float(cv), float(sharp)) ** 2
    with np.errstate(all="ignore"):
        return floor ** 2 + (cv * np.maximum(np.asarray(Y, float), 0.0)) ** 2


def resolve(method: str, share: float | None, total: int, mode: str) -> tuple[str, float]:
    """``auto`` -> ``all`` when the data are at most ``AUTO_POINTS[mode]`` points, else ``adaptive`` with that many; the share kept (1 for all)."""
    if method == "auto":
        cap = AUTO_POINTS[mode]
        return ("all", 1.0) if total <= cap else ("adaptive", cap / float(total))
    if method == "all":
        return "all", 1.0
    return method, float(share)


# ----------------------------------------------------------------------------- the EEM
def select_eem(Y: np.ndarray, em: np.ndarray, ex: np.ndarray, gi: tuple, ie: np.ndarray, ix: np.ndarray, method: str, share: float | None,
               floor: float, cv: float, sharp: float | None = None) -> dict:
    """The emission and excitation wavelengths kept, from the in-range positions ``ie``, ``ix`` of the axes ``em``, ``ex``; ``Y`` ``(N, m)`` the samples at the pixels of
    the domain with grid indices ``gi``.  Returns ``{ke, kx, method, asked, share, n_points, n_total, spacing: [em, ex], counts: [n_em, n_ex], bend: {em, ex} | None,
    density: {em, ex} | None}`` (``asked`` the method of the request, ``method`` what it resolved to)."""
    em, ex = np.asarray(em, float), np.asarray(ex, float)
    inside = np.isin(gi[0], ie) & np.isin(gi[1], ix)
    total = int(inside.sum())
    how, s = resolve(method, share, total, "eem")
    pos_e = {int(i): k for k, i in enumerate(ie)}
    pos_x = {int(i): k for k, i in enumerate(ix)}
    rows = np.array([pos_e.get(int(i), -1) for i in gi[0]])
    cols = np.array([pos_x.get(int(j), -1) for j in gi[1]])
    present = np.zeros((ie.size, ix.size), bool)
    present[rows[inside], cols[inside]] = True

    def count(se, sx):
        return int(present[np.ix_(se, sx)].sum())

    out = {"asked": method, "method": how, "n_total": total, "bend": None, "density": None}
    if how == "all" or total == 0:
        se, sx = np.arange(ie.size), np.arange(ix.size)
    else:
        target = max(MIN_POINTS["eem"], int(round(s * total)))
        ue, ux = em[ie], ex[ix]
        best = None
        for ne in range(2, ie.size + 1):                                         # equal shares of the two axes: the even grid
            nx = int(min(max(round(ne * ix.size / ie.size), 2), ix.size))
            c = count(place(ue, np.ones(ue.size), ne), place(ux, np.ones(ux.size), nx))
            if best is None or abs(c - target) < abs(best[2] - target):
                best = (ne, nx, c)
        ne, nx = best[0], best[1]
        if how == "even":
            se, sx = place(ue, np.ones(ue.size), ne), place(ux, np.ones(ux.size), nx)
        else:
            G = np.full((Y.shape[0], ie.size, ix.size), np.nan)
            G[:, rows[inside], cols[inside]] = np.asarray(Y, float)[:, inside]
            V = noise_var(G, floor, cv, sharp)
            own_e, own_x = float(np.median(np.diff(ue))), float(np.median(np.diff(ux)))
            st_e = int(max(1, round(spacing(ue[place(ue, np.ones(ue.size), ne)]) / own_e)))
            st_x = int(max(1, round(spacing(ux[place(ux, np.ones(ux.size), nx)]) / own_x)))
            a_e = bend(G, ue, 1, st_e, V) * (ux[-1] - ux[0])
            a_x = bend(G, ux, 2, st_x, V) * (ue[-1] - ue[0])
            de, dx = density(a_e), density(a_x)
            A, B = _error_size(ue, a_e), _error_size(ux, a_x)
            r = (A / B) ** 0.25 if A > 0 and B > 0 else ie.size / ix.size          # n_em / n_ex
            best = None
            for ne in range(2, ie.size + 1):
                nx = int(min(max(round(ne / r), 2), ix.size))
                c = count(place(ue, de, ne), place(ux, dx, nx))
                if best is None or abs(c - target) < abs(best[2] - target):
                    best = (ne, nx, c)
            se, sx = place(ue, de, best[0]), place(ux, dx, best[1])
            out["bend"], out["density"] = {"em": a_e, "ex": a_x}, {"em": de, "ex": dx}
    ke, kx = ie[se], ix[sx]
    n = count(se, sx)
    out.update(ke=ke, kx=kx, n_points=n, share=(n / total if total else 0.0), spacing=[spacing(em[ke]), spacing(ex[kx])], counts=[int(ke.size), int(kx.size)])
    return out


# ----------------------------------------------------------------------------- the absorbance
def select_abs(A: np.ndarray, wl: np.ndarray, inside: np.ndarray, method: str, share: float | None, floor: float, cv: float, sharp: float | None = None) -> dict:
    """The wavelengths of the absorbance kept, from the in-range positions ``inside`` of ``wl``; ``A`` ``(N, n_wl)`` the spectra (NaN rows = none).  Returns
    ``{k, method, asked, share, n_points, n_total, spacing, bend | None, density | None}``."""
    wl = np.asarray(wl, float)
    u = wl[inside]
    total = int(inside.size)
    how, s = resolve(method, share, total, "abs")
    out = {"asked": method, "method": how, "n_total": total, "bend": None, "density": None}
    if how == "all" or total == 0:
        sel = np.arange(total)
    else:
        n = int(min(max(MIN_POINTS["abs"], round(s * total)), total))
        if how == "even":
            sel = place(u, np.ones(u.size), n)
        else:
            G = np.asarray(A, float)[:, inside]
            G = G[np.isfinite(G).any(axis=1)]
            st = int(max(1, round(spacing(u[place(u, np.ones(u.size), n)]) / float(np.median(np.diff(u))))))
            a = bend(G, u, 1, st, noise_var(G, floor, cv, sharp)) if G.shape[0] else np.zeros(u.size)
            d = density(a)
            sel = place(u, d, n)
            out["bend"], out["density"] = a, d
    k = inside[sel]
    out.update(k=k, n_points=int(k.size), share=(k.size / total if total else 0.0), spacing=spacing(wl[k]))
    return out

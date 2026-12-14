"""Functional data of one mode, its quadrature weights, and the per-sample summaries the likelihood needs.

Taken from mblf (`mblf/data.py`) with two additions for the non-negative models: quadrature weights (the integrals
of the unit-volume convention) and `rescale` (the only preparation that keeps a sum of classes a sum: one positive
number per mode; the data are never centred).
"""

import numpy as np

# Singular values of the observed basis rows below this fraction of the largest are treated as zero (their data
# energy goes to the residual sum of squares).
SINGULAR_RTOL = float(np.sqrt(np.finfo(float).eps))


class FunctionalData:
    """Curves of one mode observed on a common grid.

    Parameters
    ----------
    coords : array, shape (M,) or (M, q)
        Locations of the grid (q-dimensional domains are allowed).
    data : array, shape (M, N)
        One column per sample, on the raw scale (not centred); NaN marks a missing value.

    weights : array (M,), optional
        Quadrature weights of the grid (any positive scale; normalised to sum one). Default `quadrature_weights`.
    """

    def __init__(self, coords, data, weights=None):
        coords = np.asarray(coords, dtype=float)
        self.coords = coords[:, None] if coords.ndim == 1 else coords
        self.data = np.asarray(data, dtype=float)
        if self.data.ndim != 2 or self.data.shape[0] != self.coords.shape[0]:
            raise ValueError("data must have shape (M, N), one row per location")
        w = quadrature_weights(self.coords) if weights is None else np.asarray(weights, dtype=float)
        if w.shape != (self.M,) or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("weights must be M non-negative numbers, not all zero")
        self.weights = w / w.sum()
        self.basis = None          # basis matrix (M, p)
        self.basis_info = None     # the GPBasis object when the basis is a GP eigenbasis
        self.scale = 1.0           # the data are the original values divided by this number

    @property
    def M(self):
        return self.data.shape[0]

    @property
    def N(self):
        return self.data.shape[1]

    def set_basis(self, B):
        """Use a given basis matrix B of shape (M, p)."""
        B = np.asarray(B, dtype=float)
        if B.ndim != 2 or B.shape[0] != self.M:
            raise ValueError(f"the basis must have {self.M} rows")
        self.basis, self.basis_info = B, None
        return self

    def set_gp_basis(self, basis):
        """Fit a `mblf.bases.GPBasis` to these curves (on this grid) and use it."""
        basis.fit(self.coords, self.data)
        self.basis, self.basis_info = basis.evaluate(self.coords), basis
        return self

    def rescale(self, scale=None):
        """Divide the data by one positive number (default: their root mean square) and remember it in ``scale``."""
        if scale is None:
            scale = float(np.sqrt(np.nanmean(self.data ** 2)))
        if not scale > 0:
            raise ValueError("the scale must be positive")
        self.data = self.data / scale
        self.scale = self.scale * scale
        return self

    def subset(self, columns):
        """The same mode restricted to some samples (basis, weights and scale are kept)."""
        out = FunctionalData(self.coords, self.data[:, columns], self.weights)
        out.basis, out.basis_info, out.scale = self.basis, self.basis_info, self.scale
        return out

    def semivariogram(self, n_lags=15, max_range=None, min_pairs=30):
        """Pooled empirical (Matheron) semivariogram of the curves.

        Returns the bin centres, gamma (NaN for bins with fewer than ``min_pairs`` pairs) and the pair counts.
        """
        from scipy.spatial.distance import pdist

        h = pdist(self.coords)
        if max_range is None:
            max_range = 0.5 * float(h.max())
        edges = np.linspace(0.0, max_range, n_lags + 1)
        centres = 0.5 * (edges[:-1] + edges[1:])
        b = np.digitize(h, edges) - 1
        b[h == edges[-1]] = n_lags - 1
        in_range = (b >= 0) & (b < n_lags)
        iu, ju = np.triu_indices(self.M, k=1)
        total, count = np.zeros(n_lags), np.zeros(n_lags, dtype=int)
        for y in self.data.T:
            ok = ~np.isnan(y[iu]) & ~np.isnan(y[ju]) & in_range
            total += np.bincount(b[ok], weights=0.5 * (y[ju] - y[iu])[ok] ** 2, minlength=n_lags)
            count += np.bincount(b[ok], minlength=n_lags)
        gamma = np.where(count >= min_pairs, total / np.maximum(count, 1), np.nan)
        return centres, gamma, count


def mode_summaries(B, Y, rtol=SINGULAR_RTOL):
    """Least-squares summaries of every subject of one mode (Theorem 2 of the paper).

    For subject n with observed basis rows B_n (SVD U S V'), keeping the singular values above ``rtol`` times the largest:
    T_n = V S^{-1} U' y_n, rss_n = ||y_n - U U' y_n||^2 and G_n = S V' (zero-padded to p x p rows), so that
    ||y_n - B_n theta||^2 = rss_n + ||G_n (T_n - theta)||^2 for every theta. Subjects with the same missing values
    share one SVD.

    Returns
    -------
    T : (p, N), rss : (N,), n_obs : (N,), G : (N, p, p)
    """
    B = np.asarray(B, dtype=float)
    Y = np.asarray(Y, dtype=float)
    M, p = B.shape
    N = Y.shape[1]
    T, rss, G = np.zeros((p, N)), np.zeros(N), np.zeros((N, p, p))
    observed = ~np.isnan(Y)
    n_obs = observed.sum(axis=0)
    patterns, which = np.unique(observed.T, axis=0, return_inverse=True)
    which = np.asarray(which).reshape(-1)
    for g, pattern in enumerate(patterns):
        rows, cols = np.flatnonzero(pattern), np.flatnonzero(which == g)
        if rows.size == 0:
            continue
        U, s, Vt = np.linalg.svd(B[rows], full_matrices=False)
        keep = s > rtol * s[0] if s[0] > 0 else np.zeros(s.size, dtype=bool)
        U, s, Vt = U[:, keep], s[keep], Vt[keep]
        sgn = np.sign(Vt[np.arange(s.size), np.abs(Vt).argmax(axis=1)])   # a fixed sign (as in R)
        U, Vt = U * sgn, Vt * sgn[:, None]
        y = Y[np.ix_(rows, cols)]
        z = U.T @ y
        T[:, cols] = Vt.T @ (z / s[:, None])
        rss[cols] = np.sum((y - U @ z) ** 2, axis=0)
        G[cols, : s.size, :] = s[:, None] * Vt
    return T, rss, n_obs, G


def _trapezoid(x):
    """Trapezoidal weights of the sorted distinct values x (one value: weight one)."""
    if x.size == 1:
        return np.ones(1)
    gaps = np.diff(x)
    w = np.zeros(x.size)
    w[:-1] += 0.5 * gaps
    w[1:] += 0.5 * gaps
    return w


def quadrature_weights(coords):
    """Quadrature weights of the points of a grid, summing to one.

    One-dimensional grid: the trapezoidal rule. Points of a two-dimensional product grid (an EEM, possibly with
    excised pixels): the product of the trapezoidal weights of the two axes, at the points present. Anything else:
    equal weights.
    """
    x = np.asarray(coords, dtype=float).reshape(len(coords), -1)
    if x.shape[1] == 1:
        u, inv, counts = np.unique(x[:, 0], return_inverse=True, return_counts=True)
        inv = np.asarray(inv).reshape(-1)
        w = _trapezoid(u)[inv] / counts[inv]
    elif x.shape[1] == 2:
        u1, i1 = np.unique(x[:, 0], return_inverse=True)
        u2, i2 = np.unique(x[:, 1], return_inverse=True)
        w = _trapezoid(u1)[np.asarray(i1).reshape(-1)] * _trapezoid(u2)[np.asarray(i2).reshape(-1)]
    else:
        w = np.ones(x.shape[0])
    if not w.sum() > 0:
        w = np.ones(x.shape[0])
    return w / w.sum()

"""Initial values: a weighted non-negative matrix factorisation of the smoothed signals of all modes together.

Starting every chain from one NMF (with a small jitter) places the chains in the same order of the classes, so
that the K! equivalent modes of the posterior are not mixed between chains (they are relabelled afterwards anyway,
`mblfplus.identification`).
"""

import numpy as np

from .data import mode_summaries


def nmf(V, Q, K, zero_rows=None, n_starts=5, n_iter=300, seed=0, eps=1e-12):
    """Weighted NMF: min sum Q (V - W H)^2 with W, H >= 0 (Lee-Seung multiplicative updates).

    V, Q : (M, N) data and non-negative weights; zero_rows : (M, K) boolean, entries of W held at zero.
    Returns W (M, K), H (K, N) of the best of ``n_starts`` random starts.
    """
    rng = np.random.default_rng(seed)
    M, N = V.shape
    level = np.sqrt(max(float(np.sum(Q * V) / max(np.sum(Q), eps)), eps) / K)
    best = None
    for _ in range(n_starts):
        W = level * rng.uniform(0.5, 1.5, (M, K))
        H = level * rng.uniform(0.5, 1.5, (K, N))
        if zero_rows is not None:
            W[zero_rows] = 0.0
        QV = Q * V
        for _ in range(n_iter):
            H *= (W.T @ QV) / (W.T @ (Q * (W @ H)) + eps)
            W *= (QV @ H.T) / ((Q * (W @ H)) @ H.T + eps)
        loss = float(np.sum(Q * (V - W @ H) ** 2))
        if best is None or loss < best[0]:
            best = (loss, W, H)
    return best[1], best[2]


def nmf_start(modes, kind, is_ref, seed=0):
    """Non-negative starting point of the classes.

    modes : list of FunctionalData with bases; kind, is_ref : (D, K) as in the Stan programs.
    Returns f (list over modes of (M_d, K) loadings on the grid: unit volume in the reference mode of the class,
    zero where the class is absent) and eta (K, N), with positive entries.
    """
    D, K = kind.shape
    blocks, weights, sizes = [], [], []
    for d, m in enumerate(modes):
        T, _, n_obs, _ = mode_summaries(m.basis, m.data)
        V = np.clip(m.basis @ T, 0.0, None)
        q = m.weights[:, None] * (n_obs > 0)[None, :].astype(float)
        q = q / max(float(np.sum(q * V * V)), 1e-300)                  # every mode weighs the same
        blocks.append(V)
        weights.append(q)
        sizes.append(V.shape[0])
    V, Q = np.vstack(blocks), np.vstack(weights)
    zero = np.vstack([np.repeat((kind[d] == 0)[None, :], sizes[d], axis=0) for d in range(D)])
    W, H = nmf(V, Q, K, zero_rows=zero, seed=seed)
    split = np.cumsum([0] + sizes)
    f = [W[split[d]:split[d + 1]] for d in range(D)]
    for k in range(K):
        d_ref = int(np.flatnonzero(is_ref[:, k])[0])
        vol = max(float(modes[d_ref].weights @ f[d_ref][:, k]), 1e-12)
        for d in range(D):
            f[d][:, k] /= vol
        H[k] *= vol
    H = np.maximum(H, 1e-3 * np.maximum(H.max(axis=1, keepdims=True), 1e-12))
    return f, H


def ridge_log_fit(f, basis, weights, amp, floor=1e-3):
    """Standardised latent coefficients z (q,) with exp(basis (amp z)) proportional to f, by ridge least squares of
    the centred log of f (floored at ``floor`` times its maximum)."""
    x = np.log(np.maximum(f, floor * max(float(f.max()), 1e-300)))
    x = x - weights @ x
    Bw = basis * np.sqrt(weights)[:, None]
    A = amp * Bw
    z = np.linalg.solve(A.T @ A + 1e-2 * np.eye(A.shape[1]), A.T @ (np.sqrt(weights) * x))
    return z

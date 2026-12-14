"""The scores of a sample given its data: the one integral of the non-negative models without a closed form.

Report, section "The posterior" of chapter 3. Given the loadings, theta_di is Gaussian and linear and integrates out
as in MvtBLF: with the Gram summaries of `mblfplus.data.mode_summaries` (R = G_i, z = R T_i, rss, m observed values)
and E_d = psi2_d I + R diag(1/tau_d) R',

    log p(y_di | eta_i) = c_d - 1/2 (z - R Lambda_d eta)' E_d^{-1} (z - R Lambda_d eta)
                        = c_d - 1/2 z'E_d^{-1} z + h_d' eta - 1/2 eta' H_d eta,

c_d = -m/2 log(2 pi psi2_d) + p/2 log psi2_d - rss/(2 psi2_d) - 1/2 log|E_d|, h_d = Lambda_d'R'E_d^{-1} z and
H_d = Lambda_d'R'E_d^{-1} R Lambda_d. Only the K scores remain. With u = log eta ~ N(mu_i, Omega),

    log p(y_i) = sum_d (c_d - 1/2 z'E_d^{-1} z) + log int exp(h'e^u - 1/2 e^u' H e^u) N(u | mu_i, Omega) du.

The K-dimensional integral is computed by importance sampling from a multivariate t centred at the mode of the
integrand (Newton), with the Laplace precision as scale. The same weights give the conditional mean of the scores and
draws from their conditional distribution (prediction across modes).
"""

import numpy as np
from scipy.special import gammaln, logsumexp

LOG_2PI = np.log(2 * np.pi)


def gaussian_terms(summaries, lam, sig2, psi2, samples):
    """The Gaussian part of the likelihood of some samples with theta integrated out.

    Parameters
    ----------
    summaries : list over modes of (T (p, N), rss (N,), n_obs (N,), G (N, p, p)); None skips a mode
    lam : list over modes of arrays (S, p_d, K): the loadings on the data basis
    sig2 : list over modes of arrays (S, p_d): variances 1/tau
    psi2 : array (S, D)
    samples : indices of the samples

    Returns
    -------
    c (S, n), h (S, n, K), H (S, n, K, K): log p(y_i | eta) = c + h'eta - 1/2 eta'H eta for every draw and sample.
    Samples with the same missing values in every mode share one factorisation per draw.
    """
    samples = np.asarray(samples, dtype=int)
    S, K = psi2.shape[0], lam[0].shape[2]
    n = samples.size
    c, h, H = np.zeros((S, n)), np.zeros((S, n, K)), np.zeros((S, n, K, K))
    for d, summ in enumerate(summaries):
        if summ is None:
            continue
        T, rss, n_obs, G = summ
        psi = psi2[:, d]
        # samples with the same Gram factor share E and its Cholesky factor
        keys = {}
        for j, i in enumerate(samples):
            if n_obs[i] == 0:
                continue
            keys.setdefault(G[i].tobytes(), []).append(j)
        for js in keys.values():
            R = G[samples[js[0]]]
            p = R.shape[0]
            E = (R[None] * sig2[d][:, None, :]) @ R.T + psi[:, None, None] * np.eye(p)
            Lc = np.linalg.cholesky(E)
            RL = R @ lam[d]                                                      # (S, p, K)
            Z = np.stack([R @ T[:, samples[j]] for j in js], axis=-1)            # (p, n_g)
            rhs = np.concatenate([RL, np.broadcast_to(Z, (S,) + Z.shape)], axis=-1)
            sol = np.linalg.solve(Lc, rhs)                                       # L^{-1} [RL, Z]
            A, Bz = sol[..., :K], sol[..., K:]
            logdet = 2 * np.sum(np.log(np.diagonal(Lc, axis1=1, axis2=2)), axis=1)
            HA = np.swapaxes(A, 1, 2) @ A                                        # (S, K, K)
            hA = np.swapaxes(A, 1, 2) @ Bz                                       # (S, K, n_g)
            quad = np.sum(Bz * Bz, axis=1)                                       # (S, n_g)
            for g, j in enumerate(js):
                i = samples[j]
                c[:, j] += (-0.5 * n_obs[i] * (LOG_2PI + np.log(psi)) + 0.5 * p * np.log(psi) - 0.5 * rss[i] / psi
                            - 0.5 * logdet - 0.5 * quad[:, g])
                h[:, j] += hA[:, :, g]
                H[:, j] += HA
    return c, h, H



def gaussian_terms_pixels(data, bases, lam, sig2, var, samples):
    """As `gaussian_terms`, with a variance per pixel (the measurement error that grows with the signal).

    With V = diag(var) on the observed pixels and A = B Lambda, y ~ N(A eta, B diag(sig2) B' + V); by Woodbury,
    with C = diag(1/sig2) + B'V^-1 B, b = B'V^-1 y and G = B'V^-1 B,

        B'Sigma^-1 y = b - G C^-1 b,   B'Sigma^-1 B = G - G C^-1 G,
        log|Sigma| = sum log V + log|C| + sum log sig2,   y'Sigma^-1 y = sum y^2/V - b'C^-1 b.

    Parameters
    ----------
    data : list over modes of Y (M_d, N) (NaN missing) or None; bases : list of B_d (M_d, p_d)
    lam, sig2 : as `gaussian_terms`; var : list over modes of arrays (S, M_d, n): the noise variance of every pixel
        of every sample for every draw (None where the mode is skipped)
    Returns c (S, n), h (S, n, K), H (S, n, K, K).
    """
    samples = np.asarray(samples, dtype=int)
    S, K = lam[0].shape[0], lam[0].shape[2]
    n = samples.size
    c, h, H = np.zeros((S, n)), np.zeros((S, n, K)), np.zeros((S, n, K, K))
    for d, Y in enumerate(data):
        if Y is None:
            continue
        B = bases[d]
        p = B.shape[1]
        for j, i in enumerate(samples):
            ok = np.isfinite(Y[:, i])
            if not ok.any():
                continue
            Bo, y = B[ok], Y[ok, i]
            W = 1.0 / var[d][:, ok, j]                                            # (S, m)
            G = np.einsum("mp,sm,mq->spq", Bo, W, Bo)
            b = np.einsum("mp,sm->sp", Bo, W * y)
            C = G + np.eye(p)[None] / sig2[d][:, :, None]
            Lc = np.linalg.cholesky(C)
            Cinv_b = np.linalg.solve(C, b[..., None])[..., 0]
            Cinv_G = np.linalg.solve(C, G)
            By = b - np.einsum("spq,sq->sp", G, Cinv_b)                          # B'Sigma^-1 y
            BB = G - G @ Cinv_G                                                  # B'Sigma^-1 B
            logdet = (np.sum(np.log(var[d][:, ok, j]), axis=1) + 2 * np.sum(np.log(np.diagonal(Lc, axis1=1, axis2=2)), axis=1)
                      + np.sum(np.log(sig2[d]), axis=1))
            quad = np.sum(W * y * y, axis=1) - np.einsum("sp,sp->s", b, Cinv_b)
            c[:, j] += -0.5 * (ok.sum() * LOG_2PI + logdet + quad)
            h[:, j] += np.einsum("spk,sp->sk", lam[d], By)
            H[:, j] += np.einsum("spk,spq,sql->skl", lam[d], BB, lam[d])
    return c, h, H


def _objective(u, h, H, mu, Oinv):
    """h'e^u - 1/2 e^u'H e^u - 1/2 (u - mu)'Omega^{-1}(u - mu) for every row of u (S, K)."""
    e = np.exp(u)
    r = u - mu
    return (np.einsum("sk,sk->s", h, e) - 0.5 * np.einsum("sk,skl,sl->s", e, H, e)
            - 0.5 * np.einsum("sk,skl,sl->s", r, Oinv, r))


def _newton(h, H, mu, Oinv, max_iter=100, tol=1e-9):
    """Mode of the integrand in u = log eta, for every draw (rows), by damped Newton steps with a positive definite
    curvature (the negative Hessian with its indefinite diagonal part dropped). Returns the mode and that curvature."""
    S, K = mu.shape
    eye = np.eye(K)
    # start from the prior mean or from the log of the clipped least-squares scores, whichever is better
    ls = np.linalg.solve(H + 1e-8 * (np.trace(H, axis1=1, axis2=2)[:, None, None] + 1e-12) * eye, h[..., None])[..., 0]
    start = np.log(np.clip(ls, 1e-6 * np.maximum(np.abs(ls).max(axis=1, keepdims=True), 1e-300), None))
    f_mu, f_ls = _objective(mu, h, H, mu, Oinv), _objective(start, h, H, mu, Oinv)
    u = np.where((f_ls > f_mu)[:, None] & np.isfinite(f_ls)[:, None], start, mu)
    f = np.maximum(f_mu, np.where(np.isfinite(f_ls), f_ls, -np.inf))
    for _ in range(max_iter):
        e = np.exp(u)
        gl = e * (h - np.einsum("skl,sl->sk", H, e))
        grad = gl - np.einsum("skl,sl->sk", Oinv, u - mu)
        J = e[:, :, None] * H * e[:, None, :] + Oinv - np.minimum(gl, 0)[:, :, None] * eye
        step = np.linalg.solve(J, grad[..., None])[..., 0]
        t = np.ones(S)
        for _ in range(30):
            f_new = _objective(u + t[:, None] * step, h, H, mu, Oinv)
            bad = ~(f_new >= f - 1e-12 * np.abs(f))
            if not bad.any():
                break
            t = np.where(bad, 0.5 * t, t)
        u_new = u + t[:, None] * step
        f = np.maximum(f, np.where(np.isfinite(f_new), f_new, -np.inf))
        done = np.max(np.abs(u_new - u)) < tol
        u = u_new
        if done:
            break
    e = np.exp(u)
    gl = e * (h - np.einsum("skl,sl->sk", H, e))
    J = e[:, :, None] * H * e[:, None, :] + Oinv - np.minimum(gl, 0)[:, :, None] * eye
    return u, J


def _mvt_logpdf(x, loc, chol_cov, df):
    """Log density of the multivariate t (rows), with cov = chol_cov chol_cov'."""
    K = x.shape[-1]
    z = np.linalg.solve(chol_cov[:, None], (x - loc[:, None])[..., None])[..., 0]          # (S, J, K)
    logdet = np.sum(np.log(np.diagonal(chol_cov, axis1=-2, axis2=-1)), axis=-1)            # (S,)
    return (gammaln((df + K) / 2) - gammaln(df / 2) - 0.5 * K * np.log(df * np.pi) - logdet[:, None]
            - 0.5 * (df + K) * np.log1p(np.sum(z * z, axis=-1) / df))


def integrate_scores(h, H, mu, chol_Omega, n_importance=64, df=5.0, rng=None):
    """The score integral of one sample for every draw.

    Parameters
    ----------
    h (S, K), H (S, K, K) : Gaussian terms of the sample (`gaussian_terms`)
    mu (S, K) : prior mean of u = log eta; chol_Omega (S, K, K): Cholesky factor of its covariance
    n_importance : importance draws per posterior draw
    rng : numpy Generator (common random numbers make the result a smooth function of the draws)

    Returns
    -------
    dict with ``log_integral`` (S,): log int exp(h'e^u - 1/2 e^u'He^u) N(u | mu, Omega) du; ``mean`` (S, K): the
    conditional mean of eta; ``draw`` (S, K): one draw of eta from its conditional distribution; ``mode`` (S, K):
    the mode in u; ``ess`` (S,): the effective size of the importance weights.
    """
    rng = np.random.default_rng(rng)
    S, K = mu.shape
    eye = np.eye(K)
    Oinv = np.linalg.solve(chol_Omega, np.broadcast_to(eye, (S, K, K)))
    Oinv = np.swapaxes(Oinv, 1, 2) @ Oinv
    u0, J = _newton(h, H, mu, Oinv)
    chol_prop = np.linalg.cholesky(np.linalg.inv(J))
    z = rng.standard_normal((S, n_importance, K))
    w_chi = rng.chisquare(df, (S, n_importance)) / df
    u = u0[:, None] + np.einsum("skl,sjl->sjk", chol_prop, z) / np.sqrt(w_chi)[..., None]  # (S, J, K)
    e = np.exp(u)
    lik = np.einsum("sk,sjk->sj", h, e) - 0.5 * np.einsum("sjk,skl,sjl->sj", e, H, e)
    zp = np.linalg.solve(chol_Omega[:, None], (u - mu[:, None])[..., None])[..., 0]
    log_prior = (-0.5 * np.sum(zp * zp, axis=-1) - 0.5 * K * LOG_2PI
                 - np.sum(np.log(np.diagonal(chol_Omega, axis1=1, axis2=2)), axis=1)[:, None])
    lw = lik + log_prior - _mvt_logpdf(u, u0, chol_prop, df)
    lw = np.where(np.isfinite(lw), lw, -np.inf)
    log_integral = logsumexp(lw, axis=1) - np.log(n_importance)
    wn = np.exp(lw - logsumexp(lw, axis=1, keepdims=True))
    mean = np.einsum("sj,sjk->sk", wn, e)
    pick = (wn.cumsum(axis=1) < rng.uniform(size=(S, 1))).sum(axis=1).clip(0, n_importance - 1)
    return {"log_integral": log_integral, "mean": mean, "draw": e[np.arange(S), pick], "mode": u0,
            "ess": 1.0 / np.sum(wn * wn, axis=1)}

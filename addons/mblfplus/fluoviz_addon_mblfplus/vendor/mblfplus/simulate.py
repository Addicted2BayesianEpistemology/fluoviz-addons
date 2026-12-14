"""Synthetic EEMs and absorbance spectra of mixtures with known classes (for tests and demonstrations).

Every fluorescent class is one fluorophore: a bilinear surface u_k(lambda) v_k(mu) with Gaussian bands, and an
absorbance spectrum v_k(mu) / phi_k (the Kasha-Vavilov rule). A dark class absorbs and does not fluoresce. Scores are
log-normal with a treatment indicator x_i: log eta_ik = gamma_k + beta_k x_i + zeta_ik, so the removal of class k is
1 - e^{beta_k}. Noise is white. Units: the surfaces have unit mean over the EEM domain, so a score is the mean level
of the class (as in the models).
"""

import numpy as np

from .data import quadrature_weights
from .noise import ROUNDING_SD, noise_sd


def _band(x, centre, width):
    return np.exp(-0.5 * ((x - centre) / width) ** 2)


def simulate_mixtures(N=40, emission=None, excitation=None, absorbance=None, classes=None, dark=None, beta=None,
                      gamma=None, Omega=None, noise=(0.01, 0.005), treated_share=0.5, excise_scatter=False, seed=0,
                      noise_model="smooth_max", abs_unit=0.01):
    """Simulate N samples.

    classes : list of dicts with emission/excitation band centres and widths (default: three DOM-like classes);
    dark : list of dicts with an absorbance band (default none); beta, gamma : per class (fluorescent then dark);
    Omega : covariance of the log-scores.
    noise_model : "smooth_max" (default; the noise of `mblfplus.noise` at the values of the report on the spectral
        noise) or "constant": SDs noise = (fluorescence, absorbance) relative to the mean level.
    abs_unit : absorbance (AU) of a unit of class score at the peak scale; the absorbance is returned in AU.
    excise_scatter : remove the pixels within 15 nm of the first-order Rayleigh line (lambda = mu).

    Returns a dict with ``eem`` (coords (M, 2) emission/excitation, Y (M, N)), ``absorbance`` (wavelengths, Y),
    ``X`` (N, 1) treatment, ``eta`` (N, K), ``S`` (M, K) true surfaces (unit mean), ``eps`` (M_a, K) true absorbance
    spectra, ``u``, ``v`` (on the emission axis and the absorbance axis), ``phi``, ``removal`` (K,).
    """
    rng = np.random.default_rng(seed)
    em = np.arange(300.0, 551.0, 10.0) if emission is None else np.asarray(emission, float)
    ex = np.arange(240.0, 451.0, 10.0) if excitation is None else np.asarray(excitation, float)
    ab = np.arange(240.0, 501.0, 10.0) if absorbance is None else np.asarray(absorbance, float)
    if classes is None:
        classes = [dict(em=(450, 45), ex=[(260, 15, 1.0), (340, 30, 0.45)], phi=0.8),     # humic-like
                   dict(em=(410, 35), ex=[(250, 15, 1.0), (310, 20, 0.6)], phi=0.6),     # marine-humic-like
                   dict(em=(340, 20), ex=[(275, 12, 1.0)], phi=0.3)]                     # protein-like
    dark = [] if dark is None else dark
    Kf, Kd = len(classes), len(dark)
    K = Kf + Kd
    beta = np.r_[[-0.2, -0.6, -1.2], np.zeros(Kd)][:K] if beta is None else np.asarray(beta, float)
    gamma = np.log(np.r_[[1.0, 0.6, 0.4], np.ones(Kd)][:K]) if gamma is None else np.asarray(gamma, float)
    Omega = 0.3 ** 2 * (0.7 * np.eye(K) + 0.3) if Omega is None else np.asarray(Omega, float)
    grid = np.array([(l, m) for m in ex for l in em])
    if excise_scatter:
        grid = grid[np.abs(grid[:, 0] - grid[:, 1]) > 15]
    keep_em = grid[:, 0] >= grid[:, 1] + 10                          # emission at longer wavelength than excitation
    grid = grid[keep_em]
    w = quadrature_weights(grid)
    mu_axis = np.unique(np.r_[ex, ab])
    u = np.stack([_band(em, *c["em"]) for c in classes], axis=1)
    v = np.stack([sum(a * _band(mu_axis, c0, wd) for c0, wd, a in c["ex"]) for c in classes], axis=1)
    iu = np.searchsorted(em, grid[:, 0])
    iv = np.searchsorted(mu_axis, grid[:, 1])
    S = u[iu] * v[iv]
    vol = w @ S
    S /= vol
    phi = np.array([c["phi"] for c in classes])
    ia = np.searchsorted(mu_axis, ab)
    eps = np.zeros((ab.size, K))
    eps[:, :Kf] = v[ia] / vol / phi                                  # the absorbance of a unit of fluorescence
    for j, c in enumerate(dark):
        eps[:, Kf + j] = sum(a * _band(ab, c0, wd) for c0, wd, a in c["bands"])
    S_all = np.zeros((grid.shape[0], K))
    S_all[:, :Kf] = S
    x = (rng.uniform(size=N) < treated_share).astype(float)
    zeta = rng.multivariate_normal(np.zeros(K), Omega, size=N)
    eta = np.exp(gamma[None] + x[:, None] * beta[None] + zeta)
    m1 = S_all @ eta.T
    eps = eps * abs_unit                                             # absorbance in AU
    m2 = eps @ eta.T
    if noise_model == "smooth_max":
        # the noise of the report on the spectral noise: floor 2 % of the median signal, 3 % proportional above the
        # knee, k = 0.6 (EEM); the rounding to three decimals of AU and 0.35 %, k = 2 (absorbance)
        sd1 = noise_sd(m1, 0.02 * np.median(np.abs(m1)), 0.03, 0.6)
        sd2 = noise_sd(m2, ROUNDING_SD, 0.0035, 2.0)
    else:
        sd1, sd2 = noise[0] * m1.mean(), noise[1] * m2.mean()
    Y1 = m1 + sd1 * rng.standard_normal(m1.shape)
    Y2 = m2 + sd2 * rng.standard_normal(m2.shape)
    return {"eem": (grid, Y1), "absorbance": (ab, Y2), "X": x[:, None], "eta": eta, "S": S_all, "eps": eps,
            "u": u, "v": v, "mu_axis": mu_axis, "phi": phi / abs_unit, "removal": 1 - np.exp(beta), "gamma": gamma,
            "beta": beta, "n_dark": Kd}

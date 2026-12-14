"""MvtBLF+ (`MvtBLFPlus`): the multivariate Bayesian latent factor model with non-negative components; and the
machinery it shares with BFP (`NonNegativeFactorModel`).

Model (report "Bayesian factor models for EEMs: theory", chapter 3 and appendix B), samples i, classes k, modes d:

    log eta_ik = gamma_k + beta_k' x_i + zeta_ik,   zeta_i ~ N_K(0, Omega)
    f_dk       = kappa_dk exp(Bl_d alpha_dk) / int exp(Bl_d alpha_dk)       (unit volume in the reference mode)
    theta_di   ~ N(sum_k eta_ik P_d f_dk, diag(1/tau_d)),
    y_dim      ~ N((B_d theta_di)_m, sd_d(mu)^2),  sd_d(mu) = (sigma0_d^k + (c_d |mu|)^k)^(1/k)   (noise="smooth_max")
             or N((B_d theta_di)_m, psi2_d)                                                (noise="constant").

The default measurement error is a floor below a knee and a proportional noise above it, joined by a smooth maximum,
with priors from the report on the spectral noise (`mblfplus.noise`). With noise="constant" theta is integrated out
(the Gram form of mblf); with the smooth maximum theta is sampled and the likelihood is on the observed pixels.

Mode indices are 1-based in every public method, as in mblf. Posterior draws are arrays (chain, draw, ...).
Mode 1 is the reference of scale (the fluorescence); dark classes have no fluorescence and unit volume in mode 2.
"""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from . import diagnostics as dg
from .bases import latent_basis, projection
from .data import FunctionalData, mode_summaries
from .identification import (congruence_features, relabel_permutations, removal_ranges, shear_intervals)
from .init import nmf_start, ridge_log_fit
from .noise import noise_sd, resolve_noise_priors
from .scores import gaussian_terms, gaussian_terms_pixels, integrate_scores

THETA_PARAMS = {"noncentred": 0, "centred": 1, "whitened": 2}

STAN_DIR = Path(__file__).parent / "stan"


def stan_model(name, stan_dir=STAN_DIR, cache_env="MBLFPLUS_CACHE_DIR", cache_name="mblfplus"):
    """Compiled CmdStan program ``name``, cached in $MBLFPLUS_CACHE_DIR (default ~/.cache/mblfplus).

    The program is copied to the cache first: CmdStan's makefiles fail on paths with spaces. A file lock makes
    parallel processes compile it once. cmdstanpy is imported here only, so the rest of the package needs numpy and
    scipy alone (as the fluoViz add-on of mblf requires of a vendored package).
    """
    import cmdstanpy

    code = (Path(stan_dir) / f"{name}.stan").read_text()
    cache = Path(os.environ.get(cache_env, Path.home() / ".cache" / cache_name))
    cache.mkdir(parents=True, exist_ok=True)
    stan_file = cache / f"{name}_{hashlib.sha1(code.encode()).hexdigest()[:10]}.stan"
    try:
        import fcntl
    except ImportError:  # not on Unix: no lock
        fcntl = None
    with open(cache / f"{stan_file.stem}.lock", "w") as lock:
        if fcntl:
            fcntl.flock(lock, fcntl.LOCK_EX)
        if not stan_file.exists():
            stan_file.write_text(code)
        return cmdstanpy.CmdStanModel(stan_file=str(stan_file))


def thin_index(n_chains, n_draws, max_draws):
    """Draw indices (per chain) that keep at most ``max_draws`` draws in total, evenly spaced."""
    if max_draws is None or n_chains * n_draws <= max_draws:
        return np.arange(n_draws)
    return np.arange(0, n_draws, int(np.ceil(n_chains * n_draws / max_draws)))


def unit_volume(x, w):
    """exp(x) normalised to unit weighted sum along axis -2 (x: (..., M, K), w: (M,)); as the Stan function."""
    g = np.exp(x - x.max(axis=-2, keepdims=True))
    return g / np.einsum("m,...mk->...k", w, g)[..., None, :]


class NonNegativeFactorModel:
    """What MvtBLF+ and BFP share: the skeleton of MvtBLF (Gram form, coefficient deviations, noise), log-normal
    scores with covariates and a free covariance, class sizes under a multiplicative gamma process, relabelling,
    the score integral, prediction, PSIS-LOO and the feasible set. Subclasses build the loadings."""

    program = None                # name of the Stan program
    stan_dir = STAN_DIR
    # class axes of every stored draw (axes counted after chain and draw)
    class_axes = {"size": (0,), "beta": (0,), "s": (0,), "Corr": (0, 1), "log_eta": (0,), "alpha": (1,),
                  "log_kappa": (1,), "Lambda": (1,)}

    def __init__(self, n_components, n_dark=0, a_psi=2.0, b_psi=2.0, a_tau=2.0, b_tau=0.02, a1=2.0, a2=2.0, nu=3.0,
                 b_size=1.0, sigma_beta=1.5, sigma_s=1.0, lkj_eta=2.0, amp_median=2.0, amp_sd=0.5, kappa_sd=2.0,
                 latent_n_basis=None, centered_scores=True, centered_alpha=True, noise="smooth_max",
                 noise_priors=None, theta_param="whitened"):
        self.K = int(n_components) + int(n_dark)
        self.n_dark = int(n_dark)
        if int(n_components) < 1:
            raise ValueError("at least one fluorescent class is needed")
        self.priors = dict(a_psi=a_psi, b_psi=b_psi, a_tau=a_tau, b_tau=b_tau, a1=a1, a2=a2, nu=nu, b_size=b_size,
                           sigma_beta=sigma_beta, sigma_s=sigma_s, lkj_eta=lkj_eta, amp_median=amp_median,
                           amp_sd=amp_sd, kappa_sd=kappa_sd)
        self.latent_n_basis = latent_n_basis
        self.centered_scores, self.centered_alpha = bool(centered_scores), bool(centered_alpha)
        if noise not in ("smooth_max", "constant"):
            raise ValueError('noise must be "smooth_max" or "constant"')
        if theta_param not in THETA_PARAMS:
            raise ValueError(f"theta_param must be one of {sorted(THETA_PARAMS)}")
        self.noise, self.noise_priors, self.theta_param = noise, noise_priors, theta_param
        self.draws = self.sample_stats = self.modes = self.X = None
        self.info = {}

    # ------------------------------------------------------------------------------------------------ settings
    def _per_mode(self, name, D):
        v = np.asarray(self.priors[name], dtype=float)
        return np.full(D, float(v)) if v.ndim == 0 else v

    @property
    def groups(self):
        """Group of every class: 0 fluorescent, 1 dark (dark classes come last)."""
        return np.r_[np.zeros(self.K - self.n_dark, int), np.ones(self.n_dark, int)]

    dark_mode = 2                 # reference mode (1-based) of the dark classes: the absorbance

    def kinds(self, D):
        """kind (D, K): 0 absent, 1 free non-negative function (subclasses add others); is_ref (D, K)."""
        if self.n_dark and not 2 <= self.dark_mode <= D:
            raise ValueError("dark classes need the absorbance mode")
        kind = np.ones((D, self.K), int)
        is_ref = np.zeros((D, self.K), int)
        dark = self.groups == 1
        kind[0, dark] = 0
        is_ref[0, ~dark] = 1
        if self.n_dark:
            is_ref[self.dark_mode - 1, dark] = 1
        return kind, is_ref

    # -------------------------------------------------------------------------------------------- Stan data
    def _skeleton_data(self, modes, X):
        """Data of the skeleton: the Gram summaries of mblf, grouped by mode and shared Gram factor (theta is
        integrated out in the Stan programs)."""
        D = len(modes)
        if any(m.basis is None for m in modes):
            raise ValueError("every mode needs a basis (set_basis or set_gp_basis)")
        N = modes[0].N
        if any(m.N != N for m in modes):
            raise ValueError("all modes must have the same samples (columns)")
        X = np.zeros((N, 0)) if X is None else np.asarray(X, dtype=float).reshape(N, -1)
        summ = [mode_summaries(m.basis, m.data) for m in modes]
        p = [m.basis.shape[1] for m in modes]
        P, start, pmax = sum(p), np.cumsum([0] + p), max(p)
        Z = np.zeros((P, N))
        grp_mode, grp_n, grp_samples, Gf = [], [], [], []
        for d, (T, _, n_obs, G) in enumerate(summ):
            groups = {}
            for i in np.flatnonzero(n_obs > 0):
                groups.setdefault(G[i].tobytes(), []).append(i)
                Z[start[d]:start[d + 1], i] = G[i] @ T[:, i]
            for ids in groups.values():
                R = np.zeros((pmax, pmax))
                R[: p[d], : p[d]] = G[ids[0]]
                grp_mode.append(d + 1)
                grp_n.append(len(ids))
                grp_samples.extend(i + 1 for i in ids)
                Gf.append(R)
        data = dict(N=N, D=D, K=self.K, L=X.shape[1], X=X.T, P=P, p=p, p_max=pmax, Z=Z,
                    sum_rss=[float(s[1].sum()) for s in summ], sum_M=[int(s[2].sum()) for s in summ],
                    n_present=[int(np.sum(s[2] > 0)) for s in summ], G=len(grp_mode), grp_mode=grp_mode,
                    grp_n=grp_n, grp_start=np.r_[0, np.cumsum(grp_n)].astype(int), grp_samples=grp_samples,
                    Gf=np.array(Gf))
        for name in ("a_psi", "b_psi", "a_tau", "b_tau"):
            data[name] = self._per_mode(name, D)
        for name in ("a1", "a2", "nu", "b_size", "sigma_beta", "sigma_s", "lkj_eta", "kappa_sd"):
            data[name] = float(self.priors[name])
        data["amp_loc"] = np.log(self._per_mode("amp_median", D))
        data["amp_sd"] = self._per_mode("amp_sd", D)
        kind, is_ref = self.kinds(D)
        g = self.groups
        data.update(kind=kind, is_ref=is_ref, group_start=np.r_[1, (np.diff(g) != 0).astype(int)],
                    centered_scores=int(self.centered_scores), centered_alpha=int(self.centered_alpha))
        data.update(self._noise_data(modes, p))
        return data

    def _noise_data(self, modes, p):
        """Data of the measurement error: the observed values of every mode (column-major in its M_d x N grid), the
        data bases, and the priors of sigma0, c and k in the units of the data (`mblfplus.noise`)."""
        D, N = len(modes), modes[0].N
        smooth = self.noise == "smooth_max"
        Mx, px = max(m.M for m in modes), max(p)
        Bd = np.zeros((D, Mx, px))
        y, idx, start = [], [], [0]
        for d, m in enumerate(modes):
            Bd[d, : m.M, : p[d]] = m.basis
            if smooth:
                ok = np.isfinite(m.data.T)                           # (N, M): row-major here is column-major there
                y.append(m.data.T[ok])
                idx.append(np.flatnonzero(ok) + 1)
            start.append(start[-1] + (int(ok.sum()) if smooth else 0))
        pri = resolve_noise_priors(modes, self.noise_priors)
        tp = THETA_PARAMS[self.theta_param] if smooth else 1
        white = dict(theta_hat=np.zeros((0, 0)), n_w=0, w_packed=np.zeros(0))
        if tp == 2:
            theta_hat, packed = self.whitening(modes, pri)
            white = dict(theta_hat=theta_hat, n_w=packed.size, w_packed=packed)
        return dict(noise=int(smooth), theta_param=tp, **white, Bd=Bd, n_obs=start[-1],
                    obs_start=start, y_obs=np.concatenate(y) if y else np.zeros(0),
                    obs_idx=np.concatenate(idx).astype(int) if idx else np.zeros(0, int), **pri)

    def whitening(self, modes, pri, n_iter=5):
        """Constants of the whitened data coefficients, theta_di = theta_hat_di + W_di' z_di (theta_param="whitened").

        Given everything else, theta_di is close to normal with precision C_di = B_di' V_di^{-1} B_di + diag(tau_d) and
        mean C_di^{-1}(B_di' V_di^{-1} y_di + diag(tau_d) c_d), c_d the factor part. Here V_di is the noise variance at
        the basis fit B_di T_di of the sample's own data and at the prior medians of sigma0, c and k; tau_d and c_d
        are empirical Bayes estimates (prior Ga(a_tau, b_tau), c_d the mean over the samples), a few fixed-point
        steps. W_di = R_di^{-1} with C_di = R_di R_di', so that W_di' W_di = C_di^{-1}. The change of variables is
        exact and its Jacobian constant: the model is the centred one, only the coordinates of the sampler change.

        Returns theta_hat (P, N) and the lower triangles of all W_di, column by column, mode by mode then sample by
        sample (the layout of ``w_packed`` in the Stan programs).
        """
        D, N = len(modes), modes[0].N
        a_tau, b_tau = self._per_mode("a_tau", D), self._per_mode("b_tau", D)
        hats, packs = [], []
        for d, m in enumerate(modes):
            B, p = m.basis, m.basis.shape[1]
            s0, cv, k = np.exp(pri["floor_loc"][d]), np.exp(pri["cv_loc"][d]), np.exp(pri["sharp_loc"][d])
            G, b = np.zeros((N, p, p)), np.zeros((N, p))
            for i in range(N):
                ok = np.isfinite(m.data[:, i])
                if ok.sum() == 0:
                    continue
                Bo, yo = B[ok], m.data[ok, i]
                T = np.linalg.lstsq(Bo, yo, rcond=None)[0]
                V = noise_sd(Bo @ T, s0, cv, k) ** 2
                G[i] = Bo.T @ (Bo / V[:, None])
                b[i] = Bo.T @ (yo / V)
            tau, c = np.full(p, a_tau[d] / b_tau[d]), np.zeros(p)
            for _ in range(n_iter):
                C = G + np.einsum("j,jk->jk", tau, np.eye(p))[None]
                mean = np.linalg.solve(C, (b + tau * c)[..., None])[..., 0]
                var = np.diagonal(np.linalg.inv(C), axis1=1, axis2=2)
                c = mean.mean(axis=0)
                tau = (a_tau[d] + N / 2) / (b_tau[d] + 0.5 * np.sum((mean - c) ** 2 + var, axis=0))
            R = np.linalg.cholesky(C)
            W = np.linalg.inv(R)                                   # lower triangular
            low = np.tril_indices(p)
            order = np.lexsort((low[0], low[1]))                   # column by column
            hats.append(mean.T)
            packs.append(np.concatenate([W[i][low[0][order], low[1][order]] for i in range(N)]))
        return np.vstack(hats), np.concatenate(packs)

    def latent_bases(self, modes, kind):
        """Latent basis Bl_d of every mode with a free class: its data basis, centred and scaled to unit prior
        variance (`latent_basis`), or the first ``latent_n_basis`` columns of it (an int, or one value per mode).
        A mode without free classes gets a placeholder (one zero column)."""
        D = len(modes)
        n = self.latent_n_basis
        n = [n] * D if n is None or np.ndim(n) == 0 else list(n)
        return [latent_basis(m.basis, m.weights, n[d]) if np.any(kind[d] == 1) else np.zeros((m.M, 1))
                for d, m in enumerate(modes)]

    def _free_mode_data(self, modes, kind):
        """Padded arrays of the free loadings: grids, latent bases, projections, weights."""
        D = len(modes)
        bases = self.latent_bases(modes, kind)
        M = [m.M for m in modes]
        q = [b.shape[1] for b in bases]
        p = [m.basis.shape[1] for m in modes]
        Mx, qx, px = max(M), max(q), max(p)
        Bl, Pr, w = np.zeros((D, Mx, qx)), np.zeros((D, px, Mx)), np.zeros((D, Mx))
        for d, m in enumerate(modes):
            Bl[d, : M[d], : q[d]] = bases[d]
            Pr[d, : p[d], : M[d]] = projection(m.basis)
            w[d, : M[d]] = m.weights
        return dict(M=M, q=q, M_max=Mx, q_max=qx, p_max=px, Bl=Bl, Pr=Pr, w=w)

    def stan_data(self, modes, X=None):
        """The data of the Stan program for a list of `FunctionalData` modes and covariates X (N, L)."""
        data = self._skeleton_data(modes, X)
        data.update(self._free_mode_data(modes, data["kind"]))
        return data

    # ------------------------------------------------------------------------------------------------- inits
    def _loading_inits(self, data, modes, f):
        """Initial values of the loading parameters from NMF loadings f (list over modes of (M_d, K)), and the
        loadings Lambda (P, K) they give. MvtBLF+: latent coefficients of the free classes."""
        D, K = data["D"], self.K
        amp = np.exp(data["amp_loc"])
        z = np.zeros((sum(data["q"]), K))
        log_kappa = np.zeros((D - 1, K))
        Lam = np.zeros((data["P"], K))
        qs, ps = np.cumsum([0] + data["q"]), np.cumsum([0] + data["p"])
        for d in range(D):
            Bl = data["Bl"][d, : data["M"][d], : data["q"][d]]
            Pr = data["Pr"][d, : data["p"][d], : data["M"][d]]
            w = modes[d].weights
            for k in range(K):
                if data["kind"][d, k] != 1:
                    continue
                z[qs[d]:qs[d + 1], k] = ridge_log_fit(f[d][:, k], Bl, w, amp[d])
                vol = max(float(w @ f[d][:, k]), 1e-12)
                kap = 1.0 if data["is_ref"][d, k] else vol
                if not data["is_ref"][d, k]:
                    log_kappa[d - 1, k] = np.log(vol)
                fk = unit_volume((Bl @ (amp[d] * z[qs[d]:qs[d + 1], k]))[:, None], w)[:, 0]
                Lam[ps[d]:ps[d + 1], k] = kap * (Pr @ fk)
        alpha = z * np.repeat(amp, data["q"])[:, None]
        return dict(amp=amp, alpha_raw=alpha if self.centered_alpha else z, log_kappa=log_kappa), Lam

    def initial_values(self, modes, data, chains, seed=0, jitter=0.05):
        """One starting point per chain: the NMF start (`mblfplus.init`) with a small jitter."""
        f, H = nmf_start(modes, data["kind"], data["is_ref"], seed=seed)
        load, Lam = self._loading_inits(data, modes, f)
        logH = np.log(H)
        size = np.exp(logH.mean(axis=1))
        s = np.clip(logH.std(axis=1), 0.1, 2.0)
        eta_raw = logH if self.centered_scores else (logH - np.log(size)[:, None]) / s[:, None]
        summ = [mode_summaries(m.basis, m.data) for m in modes]
        T = np.vstack([sm[0] for sm in summ])
        present = np.vstack([np.repeat((sm[2] > 0)[None, :], m.basis.shape[1], axis=0) for sm, m in zip(summ, modes)])
        resid = np.where(present, T - Lam @ H, 0.0)
        tau = np.clip(present.sum(axis=1) / np.maximum(np.sum(resid ** 2, axis=1), 1e-8), 1e-2, 1e4)
        base = dict(size=size, delta=np.ones(self.K), beta=np.zeros((self.K, data["L"])), s=s, L_C=np.eye(self.K),
                    eta_raw=eta_raw, tau=tau, **load)
        if self.noise == "constant":
            base["psi2"] = np.array([max(sr / max(sm, 1), 1e-6) for sr, sm in zip(data["sum_rss"], data["sum_M"])]) + 1e-3
        else:
            # theta at the least-squares coefficients of the data (the mean of its prior where a mode is missing)
            theta = np.where(present, T, Lam @ H)
            if self.theta_param == "centred":
                base["theta_raw"] = theta
            elif self.theta_param == "noncentred":
                base["theta_raw"] = (theta - Lam @ H) * np.sqrt(tau)[:, None]
            else:                                                  # z_di = W_di'^{-1} (theta_di - theta_hat_di)
                base["theta_raw"] = self._whitened_z(data, theta)
            base.update(sigma0=np.exp(data["floor_loc"]), cv=np.exp(data["cv_loc"]), sharp=np.exp(data["sharp_loc"]))
        rng = np.random.default_rng(seed)
        out = []
        for c in range(chains):
            # zero-size parameters are left out (CmdStan reads an empty JSON array as one dimension)
            init = {k: np.array(v, dtype=float) for k, v in base.items() if np.size(v) > 0}
            if c > 0:
                for k in [k for k in init if k.endswith("_raw")]:
                    init[k] = init[k] + jitter * rng.standard_normal(init[k].shape)
            out.append(init)
        return out

    @staticmethod
    def _whitened_z(data, theta):
        """z of theta in the whitened coordinates: W_di' z_di = theta_di - theta_hat_di."""
        z, pos = np.zeros_like(theta), 0
        start = np.concatenate([[0], np.cumsum(data["p"])])
        for d, p in enumerate(data["p"]):
            low = np.tril_indices(p)
            order = np.lexsort((low[0], low[1]))
            for i in range(theta.shape[1]):
                W = np.zeros((p, p))
                W[low[0][order], low[1][order]] = data["w_packed"][pos:pos + low[0].size]
                pos += low[0].size
                seg = slice(start[d], start[d + 1])
                z[seg, i] = np.linalg.solve(W.T, theta[seg, i] - data["theta_hat"][seg, i])
        return z

    # ---------------------------------------------------------------------------------------------------- fit
    def fit(self, modes, X=None, chains=4, iter_warmup=1000, iter_sampling=1000, thin=1, max_treedepth=10,
            adapt_delta=0.9, seed=12345, init="nmf", relabel=True, parallel_chains=None, output_dir=None,
            show_progress=False, **sample_kwargs):
        """Sample the posterior with CmdStan NUTS.

        modes : list of FunctionalData with bases, on the raw (uncentred) scale; mode 1 is the fluorescence.
        X : (N, L) covariates of the log-scores (no intercept: gamma_k is the intercept).
        init : "nmf" (every chain from one NMF start, the default), "random" (Stan's), or a list of dicts.
        relabel : align the classes of all draws by congruence (`relabel`).
        Other arguments are those of `cmdstanpy.CmdStanModel.sample`.
        """
        t0 = time.perf_counter()
        modes = list(modes)
        data = self.stan_data(modes, X)
        inits = self.initial_values(modes, data, chains, seed=seed) if isinstance(init, str) and init == "nmf" \
            else (None if isinstance(init, str) else init)
        model = stan_model(self.program, self.stan_dir)
        t1 = time.perf_counter()
        fit = model.sample(data=data, chains=chains, parallel_chains=parallel_chains or chains, iter_warmup=iter_warmup,
                           iter_sampling=iter_sampling, thin=thin, max_treedepth=max_treedepth, adapt_delta=adapt_delta,
                           seed=seed, inits=inits, output_dir=output_dir, show_progress=show_progress, **sample_kwargs)
        t2 = time.perf_counter()
        self._store(fit, data, modes, X, chains)
        self.info = dict(chains=chains, iter_warmup=iter_warmup, iter_sampling=iter_sampling, thin=thin,
                         max_treedepth=max_treedepth, adapt_delta=adapt_delta, seed=seed, init=str(init)[:20],
                         seconds_prepare_compile=t1 - t0, seconds_sampling=t2 - t1)
        if relabel:
            self.relabel()
        self.info["seconds_total"] = time.perf_counter() - t0
        return self

    def _shapes(self, data):
        """Shape of every sampled quantity kept (per draw)."""
        K, D, N, L, P = data["K"], data["D"], data["N"], data["L"], data["P"]
        return {"size": (K,), "delta": (K,), "omega": (K,), "beta": (K, L), "s": (K,), "L_C": (K, K),
                "log_eta": (K, N), "amp": (D,), "alpha": (sum(data["q"]), K), "log_kappa": (D - 1, K),
                "tau": (P,), "Lambda": (P, K), **self._noise_shapes(data)}

    def _noise_shapes(self, data):
        D, N, P = data["D"], data["N"], data["P"]
        if self.noise == "constant":
            return {"psi2": (D,)}
        return {"sigma0": (D,), "cv": (D,), "sharp": (D,)}       # theta is not kept: P x N per draw

    def _store(self, fit, data, modes, X, chains):
        shapes = self._shapes(data)
        draws = {}
        for name, shape in shapes.items():
            if int(np.prod(shape)) == 0:
                a = np.zeros((fit.num_draws_sampling * chains,) + shape)
            else:
                a = np.asarray(fit.stan_variable(name)).reshape((-1,) + shape)
            draws[name] = a.reshape((chains, fit.num_draws_sampling) + shape)
        L_C = draws.pop("L_C")
        draws["Corr"] = L_C @ np.swapaxes(L_C, -1, -2)
        mv = fit.method_variables()
        draws["lp__"] = mv["lp__"].T
        self.sample_stats = {k: mv[k + "__"].T for k in ("divergent", "treedepth", "energy", "stepsize", "n_leapfrog")}
        self.draws, self.modes = draws, modes
        self.X = np.zeros((data["N"], 0)) if X is None else np.asarray(X, dtype=float).reshape(data["N"], -1)
        self.data_layout = {k: data[k] for k in ("p", "q", "M", "kind", "is_ref")}
        self.data_layout.update({k: np.asarray(data[k]).tolist() for k in self._extra_layout() if k in data})
        self.latent = [data["Bl"][d, : data["M"][d], : data["q"][d]] for d in range(data["D"])]

    def _extra_layout(self):
        """Names of further Stan data kept to rebuild the loadings after the fit (subclasses)."""
        return ()

    # ------------------------------------------------------------------------------------------------- access
    @property
    def D(self):
        return len(self.modes)

    @property
    def p(self):
        return [m.basis.shape[1] for m in self.modes]

    def rows(self, d):
        """Rows of mode d (1-based) in the stacked data coefficients."""
        start = int(np.sum(self.p[: d - 1]))
        return slice(start, start + self.p[d - 1])

    def _index(self, max_draws):
        return thin_index(*self.draws["lp__"].shape, max_draws)

    def _flat(self, name, idx=None):
        a = self.draws[name] if idx is None else self.draws[name][:, idx]
        return a.reshape((-1,) + a.shape[2:])

    def loadings(self, d):
        """Loadings lambda_dk = P_d f_dk on the data basis of mode d, (chain, draw, p_d, K)."""
        return self.draws["Lambda"][:, :, self.rows(d), :]

    def surfaces(self, d, max_draws=None, projected=False):
        """The loadings of mode d on its grid, (chain, draw, M_d, K): f_dk >= 0 (unit volume in the reference mode),
        or with ``projected`` the fitted B_d lambda_dk = B_d P_d f_dk, which may dip below zero by the truncation
        error of the basis. Classes absent from the mode are zero."""
        idx = self._index(max_draws)
        if projected:
            return np.einsum("mp,cspk->csmk", self.modes[d - 1].basis, self.loadings(d)[:, idx])
        return self._surface_draws(d, idx)

    def _surface_draws(self, d, idx):
        """f_dk for the draws idx (per chain), as the Stan program builds them."""
        kind, is_ref = np.asarray(self.data_layout["kind"]), np.asarray(self.data_layout["is_ref"])
        qs = np.cumsum([0] + list(self.data_layout["q"]))
        a = self.draws["alpha"][:, idx, qs[d - 1]:qs[d], :]
        f = unit_volume(np.einsum("mq,csqk->csmk", self.latent[d - 1], a), self.modes[d - 1].weights)
        kap = np.ones(f.shape[:2] + (self.K,))
        if d > 1:
            kap = np.where(is_ref[d - 1] == 1, 1.0, np.exp(self.draws["log_kappa"][:, idx, d - 2, :]))
        return f * (kap * (kind[d - 1] == 1))[..., None, :]

    def scores(self):
        """Scores eta (chain, draw, N, K): the mean level of every class in every sample (reference mode)."""
        return np.swapaxes(np.exp(self.draws["log_eta"]), -1, -2)

    def score_covariance(self):
        """Omega = diag(s) C diag(s), the covariance of the log-scores, (chain, draw, K, K)."""
        s = self.draws["s"]
        return s[..., :, None] * self.draws["Corr"] * s[..., None, :]

    def removals(self, x_out, x_in=None):
        """Removal of every class between two covariate values, R_k = 1 - eta_k^out / eta_k^in = 1 - e^{beta_k'(x_out
        - x_in)} (a parameter of the model), (chain, draw, K). x_in defaults to zero."""
        c = np.asarray(x_out, dtype=float).reshape(-1)
        if x_in is not None:
            c = c - np.asarray(x_in, dtype=float).reshape(-1)
        return 1.0 - np.exp(self.draws["beta"] @ c)

    # ------------------------------------------------------------------------------------------- relabelling
    def _grams(self):
        """Cholesky factors R_d (upper) of B_d'W_d B_d (weighted inner products of functions of the data bases)."""
        out = []
        for m in self.modes:
            A = m.basis.T @ (m.weights[:, None] * m.basis)
            ev, V = np.linalg.eigh(0.5 * (A + A.T))
            out.append((V * np.sqrt(np.clip(ev, 0, None))).T)                    # R'R = A
        return out

    def relabel(self):
        """Align the classes of every draw with a common reference by congruence of their loadings (fluorescent
        and dark classes separately) and permute every class-indexed draw accordingly. The multiplicative gamma
        process variables (delta, omega) keep their positions. Stores the permutations and the mean congruence of
        every draw with the reference in ``relabelling``."""
        C, S = self.draws["lp__"].shape
        lam = [self.loadings(d).reshape((C * S,) + self.loadings(d).shape[2:]) for d in range(1, self.D + 1)]
        F = congruence_features(lam, self._grams())
        perms, cong = relabel_permutations(F, self.groups, self.draws["lp__"].reshape(-1))
        for name, axes in self.class_axes.items():
            if name not in self.draws or self.draws[name].size == 0:        # (BFP without slack or deviation: no such draws)
                continue
            a = self.draws[name].reshape((C * S,) + self.draws[name].shape[2:])
            for ax in axes:
                shape = [C * S] + [1] * (a.ndim - 1)
                shape[ax + 1] = self.K
                a = np.take_along_axis(a, perms.reshape(shape), axis=ax + 1)
            self.draws[name] = a.reshape(self.draws[name].shape)
        self.relabelling = {"permutations": perms.reshape(C, S, self.K), "congruence": cong.reshape(C, S),
                            "n_switched": int(np.sum(np.any(perms != np.arange(self.K), axis=1)))}
        return self

    # ------------------------------------------------------------------------------------------- diagnostics
    def identified_quantities(self):
        """Quantities whose convergence is checked, after relabelling: log density, noise, tau (free of the
        labels), and the class quantities, identified up to the feasible set only (sizes, log-scores, covariate
        effects, spreads, correlations, loadings). Each value is an array (chain, draw, ...)."""
        K = self.K
        iu = np.triu_indices(K, 1)
        q = {"lp__": self.draws["lp__"], "tau": self.draws["tau"],
             "log_size": np.log(self.draws["size"]), "log_eta": self.draws["log_eta"],
             "s": self.draws["s"], "Lambda": self.draws["Lambda"]}
        for name in ("psi2", "sigma0", "cv", "sharp"):
            if name in self.draws:
                q[name] = self.draws[name]
        if K > 1:
            q["Corr"] = self.draws["Corr"][..., iu[0], iu[1]]
        if self.X.shape[1]:
            q["beta"] = self.draws["beta"]
        return q

    def diagnostics(self, max_rhat=1.01, min_ess=400, min_ebfmi=0.3):
        """One row of sampler and convergence diagnostics, with the worst R-hat of every group of quantities."""
        rh_all, eb_all, et_all, worst = [], [], [], {}
        for name, v in self.identified_quantities().items():
            rh, eb, et = dg.rhat(v), dg.ess_bulk(v), dg.ess_tail(v)
            rh_all.append(rh)
            eb_all.append(eb)
            et_all.append(et)
            worst[name] = float(np.nanmax(rh)) if np.isfinite(rh).any() else float("nan")
        rh, eb, et = (np.concatenate(x) for x in (rh_all, eb_all, et_all))
        e = dg.ebfmi(self.sample_stats["energy"])
        row = {"n_chains": self.info["chains"], "n_warmup": self.info["iter_warmup"],
               "n_retained": self.draws["lp__"].shape[1], "max_rhat": float(np.nanmax(rh)),
               "min_ess_bulk": float(np.nanmin(eb)), "min_ess_tail": float(np.nanmin(et)),
               "n_divergent": int(self.sample_stats["divergent"].sum()),
               "n_max_treedepth": int((self.sample_stats["treedepth"] >= self.info["max_treedepth"]).sum()),
               "min_ebfmi": float(e.min()), "max_rhat_by_quantity": worst,
               "sampling_seconds": self.info["seconds_sampling"], "total_seconds": self.info.get("seconds_total")}
        if getattr(self, "relabelling", None) is not None:
            row["n_relabelled_draws"] = self.relabelling["n_switched"]
            row["min_congruence"] = float(self.relabelling["congruence"].min())
        row["converged"] = bool(row["max_rhat"] <= max_rhat and row["min_ess_bulk"] >= min_ess
                                and row["min_ess_tail"] >= min_ess and row["n_divergent"] == 0
                                and row["min_ebfmi"] >= min_ebfmi)
        return row

    # --------------------------------------------------------------------------------------- feasible set
    def feasible_set(self, max_draws=200, x_out=None, x_in=None):
        """The freedom the likelihood leaves, draw by draw (Proposition "The shear between two classes").

        For every ordered pair (k, l), the interval [lower, upper] of the shear S_k - a S_l, eta_l + a eta_k that
        keeps every mode and every training score non-negative. With ``x_out`` (and ``x_in``), also the range of the
        removal of every class over the shears (equation shear-R): a posterior interval of a removal narrower than
        this range owes its width to the prior.

        Returns a dict with ``lower``, ``upper`` (draws, K, K) and, with x_out, ``removal`` (draws, K) and
        ``removal_low``, ``removal_high`` (draws, K): the extremes over all shears with the other classes of the same
        group.
        """
        idx = self._index(max_draws)
        f = np.concatenate([self._surface_draws(d, idx) for d in range(1, self.D + 1)], axis=2)
        f = f.reshape((-1,) + f.shape[2:])
        eta = self.scores()[:, idx].reshape((-1, self.X.shape[0], self.K))
        lower, upper = shear_intervals(f, eta)
        g = self.groups
        same = g[:, None] == g[None, :]
        lower, upper = np.where(same, lower, 0.0), np.where(same, upper, 0.0)
        out = {"lower": lower, "upper": upper}
        if x_out is not None:
            R = self.removals(x_out, x_in)[:, idx].reshape(-1, self.K)
            xin = np.zeros(self.X.shape[1]) if x_in is None else np.asarray(x_in, dtype=float).reshape(-1)
            eta_in = np.exp(np.log(self._flat("size", idx)) + self._flat("beta", idx) @ xin)
            lo, hi = removal_ranges(R, eta_in, lower, upper)
            out.update(removal=R, removal_low=lo.min(axis=1), removal_high=hi.max(axis=1))
        return out

    # ------------------------------------------------------------------------------------- score integral
    def _draw_parameters(self, idx):
        S = len(idx) * self.draws["lp__"].shape[0]
        lam = [self.loadings(d)[:, idx].reshape(S, self.p[d - 1], self.K) for d in range(1, self.D + 1)]
        sig2 = [1.0 / self.draws["tau"][:, idx, self.rows(d)].reshape(S, -1) for d in range(1, self.D + 1)]
        if self.noise == "constant":
            noise = {"psi2": self._flat("psi2", idx)}
        else:
            noise = {k: self._flat(k, idx) for k in ("sigma0", "cv", "sharp")}
        Om = self._flat_cov(idx)
        return lam, sig2, noise, np.linalg.cholesky(Om + 1e-12 * np.eye(self.K))

    def noise_sd(self, d, mu, max_draws=None):
        """SD of the measurement error of mode d at signal values mu (any shape), for every draw (chain, draw, ...).
        With noise="constant" it is sqrt(psi2_d) whatever mu."""
        idx = self._index(max_draws)
        mu = np.asarray(mu, dtype=float)
        if self.noise == "constant":
            sd = np.sqrt(self.draws["psi2"][:, idx, d - 1])
            return np.broadcast_to(sd.reshape(sd.shape + (1,) * mu.ndim), sd.shape + mu.shape)
        par = [self.draws[k][:, idx, d - 1].reshape(-1, len(idx), *(1,) * mu.ndim) for k in ("sigma0", "cv", "sharp")]
        return noise_sd(mu, *par)

    def _gaussian_terms(self, modes_Y, lam, sig2, noise, n):
        """Gaussian terms of n samples (`gaussian_terms`, or `gaussian_terms_pixels` with the smooth-maximum
        noise: its variance taken at the basis fit B_d T_di of the sample's own data, which plays the part of the
        smoothed signal of the report). modes_Y: list over modes of Y (M_d, n) or None."""
        if self.noise == "constant":
            summ = [None if Y is None else mode_summaries(m.basis, Y) for Y, m in zip(modes_Y, self.modes)]
            return gaussian_terms(summ, lam, sig2, noise["psi2"], np.arange(n))
        var = []
        for d, (Y, m) in enumerate(zip(modes_Y, self.modes)):
            if Y is None:
                var.append(None)
                continue
            T = mode_summaries(m.basis, Y)[0]
            mu = m.basis @ T                                                       # (M_d, n)
            pars = [noise[k][:, d][:, None, None] for k in ("sigma0", "cv", "sharp")]
            var.append(noise_sd(mu[None], *pars) ** 2)
        return gaussian_terms_pixels(modes_Y, [m.basis for m in self.modes], lam, sig2, var, np.arange(n))

    def _flat_cov(self, idx):
        s = self._flat("s", idx)
        return s[:, :, None] * self._flat("Corr", idx) * s[:, None, :]

    def _score_means(self, idx, X, n):
        L = self.X.shape[1]
        mu = np.broadcast_to(np.log(self._flat("size", idx))[:, None, :], (len(idx) * self.draws["lp__"].shape[0], n,
                                                                             self.K)).copy()
        if L:
            if X is None:
                raise ValueError("the model has covariates: give X of the samples")
            mu += np.einsum("skl,nl->snk", self._flat("beta", idx), np.asarray(X, dtype=float).reshape(n, L))
        return mu

    def marginal_log_likelihood(self, modes=None, X=None, max_draws=None, n_importance=64, seed=0):
        """log p(y_i | parameters of a draw), with theta integrated out exactly and the scores by importance
        sampling (`mblfplus.scores`), (draws, N). Training data unless ``modes`` (and ``X``) are given. With the
        smooth-maximum noise the variance of each pixel is taken at the basis fit of the sample's data (a plug-in:
        the noise model says how the variance depends on the noise-free signal, which is estimated)."""
        if modes is None:
            modes, X = self.modes, self.X
        idx = self._index(max_draws)
        lam, sig2, noise, cO = self._draw_parameters(idx)
        n = modes[0].N
        mu = self._score_means(idx, X, n)
        c, h, H = self._gaussian_terms([m.data for m in modes], lam, sig2, noise, n)
        rng = np.random.default_rng(seed)
        out = np.zeros(c.shape)
        for i in range(n):
            out[:, i] = c[:, i] + integrate_scores(h[:, i], H[:, i], mu[:, i], cO, n_importance, rng=rng)["log_integral"]
        return out

    def loo(self, max_draws=None, n_importance=64, seed=0):
        """PSIS-LOO over samples (whole samples held out), on the raw scale of the data."""
        C = self.draws["lp__"].shape[0]
        ll = self.marginal_log_likelihood(max_draws=max_draws, n_importance=n_importance, seed=seed)
        return dg.loo(ll.reshape(C, -1, ll.shape[1]))

    # ------------------------------------------------------------------------------------------ prediction
    def predict(self, target, sources, X=None, level=0.8, latent=True, seed=None, max_draws=None, n_importance=64):
        """Prediction of mode ``target`` for new samples from their observed source modes.

        For every posterior draw the scores of a new sample given its sources are integrated by importance sampling
        (the integral of `mblfplus.scores`); the target curve is B_T (Lambda_T eta + deviation) (+ noise).

        sources : dict {mode: array (M_d, n)} on the grid of the fit (NaN = not observed); may be empty (then the
            prediction is from the covariates alone).
        Returns a dict with ``mean`` (M_T, n), ``lower``, ``upper`` (pointwise quantiles of one predictive draw per
        posterior draw), ``scores`` (n, K): the posterior mean of the scores, and ``n_draws``.
        """
        rng = np.random.default_rng(seed)
        if target in sources:
            raise ValueError("the target cannot be a source")
        idx = self._index(max_draws)
        lam, sig2, noise, cO = self._draw_parameters(idx)
        S = lam[0].shape[0]
        if sources:
            n = np.asarray(next(iter(sources.values()))).reshape(self.modes[next(iter(sources)) - 1].M, -1).shape[1]
        elif X is not None:
            n = np.asarray(X).reshape(-1, self.X.shape[1]).shape[0]
        else:
            n = 1
        Ys = [None] * self.D
        for d, Y in sources.items():
            Ys[d - 1] = np.asarray(Y, dtype=float).reshape(self.modes[d - 1].M, -1)
        if all(Y is None for Y in Ys):
            c, h, H = np.zeros((S, n)), np.zeros((S, n, self.K)), np.zeros((S, n, self.K, self.K))
        else:
            c, h, H = self._gaussian_terms(Ys, lam, sig2, noise, n)
        mu = self._score_means(idx, X, n)
        B_T = self.modes[target - 1].basis
        lam_T, sig_T = lam[target - 1], sig2[target - 1]
        probs = [(1 - level) / 2, (1 + level) / 2]
        mean, lower, upper = (np.zeros((B_T.shape[0], n)) for _ in range(3))
        eta_mean = np.zeros((n, self.K))
        for i in range(n):
            r = integrate_scores(h[:, i], H[:, i], mu[:, i], cO, n_importance, rng=rng)
            m_T = np.einsum("spk,sk->sp", lam_T, r["mean"]) @ B_T.T
            coef = np.einsum("spk,sk->sp", lam_T, r["draw"]) + np.sqrt(sig_T) * rng.standard_normal(sig_T.shape)
            draw = coef @ B_T.T
            if not latent:
                if self.noise == "constant":
                    sd = np.sqrt(noise["psi2"][:, target - 1])[:, None]
                else:
                    sd = noise_sd(draw, *(noise[k][:, target - 1][:, None] for k in ("sigma0", "cv", "sharp")))
                draw += sd * rng.standard_normal(draw.shape)
            mean[:, i] = m_T.mean(axis=0)
            lower[:, i], upper[:, i] = np.quantile(draw, probs, axis=0)
            eta_mean[i] = r["mean"].mean(axis=0)
        return {"mean": mean, "lower": lower, "upper": upper, "scores": eta_mean, "n_draws": S}

    def score_posterior(self, sources, X=None, level=0.9, seed=None, max_draws=None, n_importance=64):
        """Scores of new samples from what they have (applying a fitted model to new samples).

        sources : dict {mode: array (M_d, n)} on the grid of the fit (NaN = not observed); every mode a sample has
            should be given (all its information enters).
        X : (n, L) covariates when the model has them.
        Returns a dict with ``mean`` (n, K) the posterior mean of eta (a mixture over the draws of the conditional
        means), ``lower`` / ``upper`` (n, K) quantiles of one conditional draw per posterior draw, ``log_density``
        (n,) log p(y_i | fit) averaged over the draws (theta and the scores integrated out), ``n_draws``.
        """
        if not sources:
            raise ValueError("give at least one mode of the samples")
        rng = np.random.default_rng(seed)
        idx = self._index(max_draws)
        lam, sig2, noise, cO = self._draw_parameters(idx)
        first = next(iter(sources))
        n = np.asarray(sources[first]).reshape(self.modes[first - 1].M, -1).shape[1]
        Ys = [None] * self.D
        for d, Y in sources.items():
            Ys[d - 1] = np.asarray(Y, dtype=float).reshape(self.modes[d - 1].M, -1)
        c, h, H = self._gaussian_terms(Ys, lam, sig2, noise, n)
        mu = self._score_means(idx, X, n)
        probs = [(1 - level) / 2, (1 + level) / 2]
        mean, lower, upper = (np.zeros((n, self.K)) for _ in range(3))
        logd = np.zeros(n)
        for i in range(n):
            r = integrate_scores(h[:, i], H[:, i], mu[:, i], cO, n_importance, rng=rng)
            mean[i] = r["mean"].mean(axis=0)
            lower[i], upper[i] = np.quantile(r["draw"], probs, axis=0)
            logd[i] = dg.log_mean_exp(c[:, i] + r["log_integral"])
        return {"mean": mean, "lower": lower, "upper": upper, "log_density": logd, "n_draws": len(idx) * self.draws["lp__"].shape[0]}

    # ---------------------------------------------------------------------------------------------- save/load
    def _settings(self):
        return {"n_components": self.K - self.n_dark, "n_dark": self.n_dark, **self.priors,
                "latent_n_basis": self.latent_n_basis, "centered_scores": self.centered_scores,
                "centered_alpha": self.centered_alpha, "noise": self.noise, "noise_priors": self.noise_priors,
                "theta_param": self.theta_param}

    def save(self, path):
        """Save the fit to ``path`` (a folder): draws (npz), settings and layout (json), the data with bases."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        arrays = {f"draws_{k}": v for k, v in self.draws.items()}
        arrays.update({f"stats_{k}": v for k, v in self.sample_stats.items()})
        for d, m in enumerate(self.modes, start=1):
            arrays.update({f"coords{d}": m.coords, f"data{d}": m.data, f"basis{d}": m.basis,
                           f"weights{d}": m.weights, f"latent{d}": self.latent[d - 1]})
        if getattr(self, "relabelling", None) is not None:
            arrays.update(relabel_permutations=self.relabelling["permutations"],
                          relabel_congruence=self.relabelling["congruence"])
        arrays.update(self._extra_arrays())
        np.savez_compressed(path / "fit.npz", X=self.X, **arrays)
        layout = {k: np.asarray(v).tolist() for k, v in self.data_layout.items()}
        meta = {"class": type(self).__name__, "D": self.D, "settings": self._settings(), "info": self.info,
                "layout": layout, "scales": [m.scale for m in self.modes]}
        (path / "fit.json").write_text(json.dumps(meta, indent=1, default=float))

    def _extra_arrays(self):
        return {}

    def _load_extra(self, z, meta):
        pass

    @classmethod
    def load(cls, path):
        """Load a fit saved by `save`."""
        path = Path(path)
        meta = json.loads((path / "fit.json").read_text())
        model = cls(**meta["settings"])
        z = np.load(path / "fit.npz")
        model.draws = {k[6:]: z[k] for k in z.files if k.startswith("draws_")}
        model.sample_stats = {k[6:]: z[k] for k in z.files if k.startswith("stats_")}
        model.modes = []
        for d in range(1, meta["D"] + 1):
            m = FunctionalData(z[f"coords{d}"], z[f"data{d}"], z[f"weights{d}"]).set_basis(z[f"basis{d}"])
            m.scale = meta["scales"][d - 1]
            model.modes.append(m)
        model.latent = [z[f"latent{d}"] for d in range(1, meta["D"] + 1)]
        model.X, model.info = z["X"], meta["info"]
        model.data_layout = meta["layout"]
        if "relabel_permutations" in z.files:
            model.relabelling = {"permutations": z["relabel_permutations"], "congruence": z["relabel_congruence"],
                                 "n_switched": int(np.sum(np.any(z["relabel_permutations"] != np.arange(model.K),
                                                                 axis=-1)))}
        model._load_extra(z, meta)
        return model


class MvtBLFPlus(NonNegativeFactorModel):
    """MvtBLF+: MvtBLF with non-negative class loadings of free shape and non-negative (log-normal) scores.

    Parameters
    ----------
    n_components : number of fluorescent classes (a cap: the class sizes are shrunk by the multiplicative gamma
        process); n_dark : classes with a score and loadings in modes 2..D only (absorbance that no fluorescence
        matches).
    a_psi, b_psi : prior Inv-Ga of psi2_d (noise="constant"), as in mblf (scalars or one per mode).
    a_tau, b_tau : prior Ga of the precisions tau_dj of the sample deviations (scalars or one per mode). The default
        b_tau = 0.02 makes the prior mean deviation variance b/(a-1) = 0.02 on data of unit root mean square (an SD of
        about a seventh of the signal). The Ga(2, 2) of mblf, made for centred data, lets the deviations absorb a whole
        class on the raw scale, and the sampler then finds a mode with that class switched off.
    a1, a2, nu, b_size : multiplicative gamma process on the class sizes, e^gamma_k ~ half-t_nu(0, sqrt(b_size/omega_k)).
    sigma_beta : prior SD of the covariate effects on the log-scores (a removal is 1 - e^beta).
    sigma_s, lkj_eta : half-normal prior of the log-score spreads, LKJ prior of their correlation.
    amp_median, amp_sd : log-normal prior of the amplitude a_d of the latent log-processes (prior SD of a
        log-surface: the dynamic range of the loadings), scalars or one per mode.
    kappa_sd : prior SD of log kappa_dk, the size of a class in a mode other than its reference.
    latent_n_basis : number of latent basis functions per mode (default: all those of the data basis).
    centered_scores, centered_alpha : centred (default) or non-centred parameterisation of the log-scores and of the
        latent coefficients (non-centred suits weakly informative data: few pixels, much noise, small classes).
    noise : "smooth_max" (default): sd_d(mu) = (sigma0_d^k + (c_d |mu|)^k)^(1/k), a floor below the knee
        sigma0/c and a proportional noise above it, the three parameters per mode learned with priors from the report
        on the spectral noise (`mblfplus.noise`); or "constant": psi2_d, prior Inv-Ga(a_psi, b_psi), as in mblf.
    noise_priors : one entry per mode, a preset name ("fluorescence", "absorbance") or a dict overriding some of its
        keys (floor_rel or floor_raw, floor_sd, cv, cv_sd, sharp, sharp_sd); default mode 1 fluorescence, others
        absorbance. floor_raw is in the units of the data before `FunctionalData.rescale`.
    theta_param : coordinates of the data coefficients theta in the sampler (noise="smooth_max" only): "whitened"
        (default; centred and decorrelated by fixed constants of the data, `whitening`), "centred" or
        "noncentred". The model is the same; only the speed of the sampler changes.
    """

    program = "mblfplus"

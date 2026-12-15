"""A fit without Stan, for the tests that need no engine: the package's model is built from the prepared data exactly as the engine job builds it (``engine_job.make_model``,
``stan_data``), and its draws are made up with the shapes and signs of the real ones.  The numbers mean nothing; the code paths after the fit (summaries, payload, routes,
exports) are those of a real fit.  The leave-one-out is made up too (``fake_loo``; ``loo_shift=None`` leaves it out).  ``empty`` makes the last fluorescent class tiny (its size share far below 1 %).
``consistent`` draws the scores from their distribution given the data and the made-up parameters (``consistent_scores``), so that a saved model reproduces them."""
from __future__ import annotations

import numpy as np

from fluoviz_addon_mblfplus.core import fitting as F
from fluoviz_addon_mblfplus import engine_job as J

POSITIVE = {"size", "delta", "omega", "s", "amp", "tau", "sigma0", "cv", "sharp", "psi2", "sigma_r", "sigma_h", "amp_uv"}


def fake_loo(N: int, seed: int = 0, shift: float = 0.0, n_bad: int = 1) -> dict:
    """A made-up leave-one-out with the fields of ``engine_job.leave_one_out`` (``shift`` moves every pointwise elpd; ``n_bad`` samples get a Pareto k above 0.7)."""
    rng = np.random.default_rng(seed)
    pw = rng.normal(-300.0 + shift, 5.0, N)
    k = rng.uniform(0.0, 0.5, N)
    k[:n_bad] = 0.9
    return {"elpd": float(pw.sum()), "se": float(np.sqrt(N * np.var(pw, ddof=1))), "p_loo": 12.0, "pointwise": pw.tolist(), "pareto_k": k.tolist(), "n_draws": 60,
            "n_importance": 32, "seconds": 0.5}


def consistent_scores(model, n_importance: int = 16, seed: int = 0) -> np.ndarray:
    """log eta (C, S, K, N) drawn from the conditional distribution of the scores given the data and the other (made-up) parameters of every draw, so that the posterior means of the
    scores are those the score integral gives (what a saved model reproduces)."""
    from mblfplus.scores import integrate_scores
    C, S = model.draws["lp__"].shape
    idx = np.arange(S)
    lam, sig2, noise, cO = model._draw_parameters(idx)
    N = model.modes[0].N
    c, h, H = model._gaussian_terms([m.data for m in model.modes], lam, sig2, noise, N)
    mu = model._score_means(idx, model.X if model.X.shape[1] else None, N)
    rng = np.random.default_rng(seed)
    out = np.zeros((C * S, model.K, N))
    for i in range(N):
        r = integrate_scores(h[:, i], H[:, i], mu[:, i], cO, n_importance, rng=rng)
        out[:, :, i] = np.log(np.maximum(r["draw"], 1e-300))
    return out.reshape(C, S, model.K, N)


def fake_fit(prepared, cfg, chains: int = 2, draws: int = 30, seed: int = 0, empty: bool = False, slack_small: bool = True, loo_shift: float | None = 0.0,
             consistent: bool = False):
    rng = np.random.default_rng(seed)
    inp, arrays = F.job_input(prepared, cfg)
    import mblfplus as mp
    modes = []
    for d in range(1, inp["D"] + 1):
        m = mp.FunctionalData(arrays[f"C{d}"], arrays[f"Y{d}"], arrays[f"W{d}"]).set_basis(arrays[f"B{d}"])
        m.scale = float(arrays[f"S{d}"])
        modes.append(m)
    X = arrays["X"] if inp["L"] else None
    model = J.make_model(inp)
    data = model.stan_data(modes, X)
    shapes = model._shapes(data)
    C, S = chains, draws
    out = {}
    for name, shape in shapes.items():
        full = (C, S) + tuple(shape)
        if name == "L_C":
            K = shape[0]
            A = rng.normal(0, 0.3, full) + np.eye(K)
            L = np.linalg.cholesky(A @ np.swapaxes(A, -1, -2) / K + 1e-6 * np.eye(K))
            L = L / np.sqrt((L ** 2).sum(axis=-1, keepdims=True))
            out["Corr"] = L @ np.swapaxes(L, -1, -2)
        elif name in POSITIVE:
            centre = np.log(0.05) if name == "sigma_r" and slack_small else 0.0
            out[name] = np.exp(centre + rng.normal(0, 0.2, tuple(shape)) + rng.normal(0, 0.05, full)) if int(np.prod(shape)) else np.zeros(full)
        else:                                                                   # one value per element and small noise around it: the classes keep their labels
            out[name] = rng.normal(0, 0.3, tuple(shape)) + rng.normal(0, 0.03, full)
    K = model.K
    nf = K - model.n_dark
    if empty:
        out["size"][..., nf - 1] *= 1e-4
    out["log_eta"] = np.log(out["size"])[..., :, None] + rng.normal(0, 0.3, (C, S, K, prepared.N))
    out["lp__"] = rng.normal(0, 1, (C, S))
    model.draws = out
    model.sample_stats = {"divergent": np.zeros((C, S)), "treedepth": np.full((C, S), 3), "energy": rng.normal(0, 1, (C, S)), "stepsize": np.full((C, S), 0.1),
                          "n_leapfrog": np.full((C, S), 7)}
    model.modes = modes
    model.X = np.zeros((prepared.N, 0)) if X is None else np.asarray(X, float)
    model.data_layout = {k: data[k] for k in ("p", "q", "M", "kind", "is_ref")}
    model.data_layout.update({k: np.asarray(data[k]).tolist() for k in model._extra_layout() if k in data})
    model.latent = [data["Bl"][d, : data["M"][d], : data["q"][d]] for d in range(data["D"])]
    if consistent:                                       # the scores of every draw from their conditional distribution: a saved model reproduces them
        model.draws["Lambda"] = np.abs(model.draws["Lambda"])
        model.draws["log_eta"] = consistent_scores(model, seed=seed)
    model.info = {"chains": C, "iter_warmup": 10, "iter_sampling": S, "max_treedepth": 10, "seconds_sampling": 1.0, "seconds_total": 1.5}
    model.relabel()
    diag = model.diagnostics()
    meta = {"diagnostics": diag, "info": {"seconds_sampling": 1.0}, "versions": {"mblfplus": mp.__version__, "bfp": "0.2.0", "cmdstan": "2.36.0", "numpy": np.__version__},
            "loo": fake_loo(prepared.N, seed, loo_shift) if (loo_shift is not None and getattr(cfg, "loo", True)) else None}
    packed = F.pack(model)
    return F.unpack(packed), meta, packed

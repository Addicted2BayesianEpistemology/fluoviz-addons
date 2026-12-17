"""The fit, run INSIDE the private Stan engine (``core/engine.py``): ``python engine_job.py <job folder>``.

Standalone on purpose: it imports nothing of FluoViz or of the add-on, only the vendored ``mblfplus`` and ``bfp`` (``vendor/``), numpy, scipy and, through them, cmdstanpy.

Input (written by the server): ``input.json`` (``kind``: ``mvtblf_plus`` | ``bfp``, the model settings, the priors, the sampler) and ``input.npz`` (per mode ``C<d>`` coordinates,
``Y<d>`` ``(M, N)`` data already rescaled, ``W<d>`` quadrature weights, ``B<d>`` basis, ``S<d>`` the scale; ``X`` ``(N, L)`` covariates).  Output: the fit saved by the package
(``fit/fit.json`` + ``fit/fit.npz``, the draws thinned per chain so that at most ``keep`` remain) and ``output.json`` (the diagnostics on ALL the draws, timings, and with
``loo`` in the input the leave-one-out over the samples: elpd, its SE, p_loo, the pointwise elpd and Pareto k of every sample), written before the
last progress line ``@@ 1.0 done``; a failure writes ``error.json`` (``message`` in plain English, ``detail``).
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))


def say(frac: float, text: str) -> None:
    print(f"@@ {frac:.4f} {text}", flush=True)


def thin_per_chain(n_draws: int, n_chains: int, keep: int):
    import numpy as np
    per = max(1, int(keep) // max(n_chains, 1))
    if n_draws <= per:
        return np.arange(n_draws)
    return np.unique(np.round(np.linspace(0, n_draws - 1, per)).astype(int))


def make_model(inp: dict):
    """The package's model from the settings of ``input.json`` (keys added in 1.1.0 are optional: an older request gets the package's defaults)."""
    import mblfplus as mp
    pri = dict(inp["priors"])
    D = int(inp["D"])
    common = dict(n_components=int(inp["K"]), n_dark=int(inp["n_dark"]), noise=inp["noise"], a_tau=pri["a_tau"], b_tau=pri["b_tau"], sigma_beta=pri["sigma_beta"],
                  amp_median=pri["amp_median"])
    common.update({k: float(pri[k]) for k in ("lkj_eta", "b_size", "nu") if k in pri})
    np_ = inp.get("noise_priors")
    if np_ and inp["noise"] != "constant":
        common["noise_priors"] = [dict(np_["fluorescence"])] + [dict(np_["absorbance"]) for _ in range(D - 1)]
    if inp["kind"] == "bfp":
        import bfp
        b = dict(inp.get("bfp") or {})
        extra = {k: b[k] for k in ("slack_scale", "slack_n_basis", "h_scale", "h_n_basis", "emission_lengthscale", "excitation_lengthscale") if k in b}
        return bfp.BFP(absorbance=2 if D > 1 else None, link=inp["link"] if D > 1 else "free", slack=bool(inp["slack"]),
                       deviation=bool(inp.get("deviation")) and D > 1, **extra, **common)
    return mp.MvtBLFPlus(**common)


def versions() -> dict:
    """The versions that made the fit (the reproducibility record): the packages, CmdStan, cmdstanpy, numpy, Python."""
    import platform
    import numpy as np
    import bfp
    import mblfplus as mp
    out = {"mblfplus": getattr(mp, "__version__", ""), "bfp": getattr(bfp, "__version__", ""), "numpy": np.__version__, "python": platform.python_version()}
    try:
        import cmdstanpy
        out["cmdstanpy"] = cmdstanpy.__version__
        v = cmdstanpy.cmdstan_version()
        out["cmdstan"] = ".".join(str(x) for x in v) if v else ""
    except Exception:                                                    # noqa: BLE001 - the record must never stop a fit
        out.setdefault("cmdstan", "")
    return out


def run(inp: dict, arrays, job: Path) -> dict:
    import numpy as np
    import mblfplus as mp
    D = int(inp["D"])
    modes = []
    for d in range(1, D + 1):
        m = mp.FunctionalData(arrays[f"C{d}"], arrays[f"Y{d}"], arrays[f"W{d}"]).set_basis(arrays[f"B{d}"])
        m.scale = float(arrays[f"S{d}"])
        modes.append(m)
    X = arrays["X"] if int(inp["L"]) > 0 else None
    model = make_model(inp)
    say(0.02, "Compiling the Stan program (the first time only: about a minute)")
    mp.stan_model(model.program, model.stan_dir)
    say(0.06, "Starting the chains")
    model.fit(modes, X=X, chains=int(inp["chains"]), iter_warmup=int(inp["warmup"]), iter_sampling=int(inp["draws"]), max_treedepth=int(inp["max_treedepth"]),
              adapt_delta=float(inp["adapt_delta"]), seed=int(inp["seed"]), output_dir=str(job / "stan"), show_console=True)
    say(0.9, "Checking the convergence of the chains")
    diag = model.diagnostics()
    diag["divergent_per_chain"] = [int(x) for x in model.sample_stats["divergent"].sum(axis=1)]
    diag["stepsize"] = [float(x) for x in model.sample_stats["stepsize"][:, -1]]
    diag["mean_leapfrog"] = float(model.sample_stats["n_leapfrog"].mean())
    diag["ebfmi"] = [float(x) for x in mp.diagnostics.ebfmi(model.sample_stats["energy"])] if hasattr(mp.diagnostics, "ebfmi") else []
    loo = leave_one_out(model, inp.get("loo"), int(inp["seed"])) if inp.get("loo") else None
    say(0.95, "Keeping the draws")
    C, S = model.draws["lp__"].shape
    idx = thin_per_chain(S, C, int(inp["keep"]))
    model.draws = {k: np.asarray(v)[:, idx] for k, v in model.draws.items()}
    model.sample_stats = {k: np.asarray(v)[:, idx] for k, v in model.sample_stats.items()}
    if getattr(model, "relabelling", None) is not None:
        model.relabelling["permutations"] = model.relabelling["permutations"][:, idx]
        model.relabelling["congruence"] = model.relabelling["congruence"][:, idx]
    model.save(job / "fit")
    info = {k: float(v) for k, v in model.info.items() if k.startswith("seconds")}
    info.update(kept_per_chain=int(idx.size), thin=int(S // max(idx.size, 1)), chains=int(C), draws_per_chain=int(S))
    return {"diagnostics": diag, "info": info, "versions": versions(), "loo": loo}


MIN_IS_ESS = 10           # importance draws per held-out sample are doubled until the median effective size over the posterior draws reaches this (1.4.0, audit item 8)
MAX_IMPORTANCE = 512


def adaptive_log_likelihood(model, max_draws: int, n_importance: int, seed: int, min_ess: float = MIN_IS_ESS, max_importance: int = MAX_IMPORTANCE):
    """``model.marginal_log_likelihood`` (training data, theta integrated exactly, the scores by importance sampling) with the effective size of the importance weights
    of every sample: the log of a mean of importance weights is biased low (Jensen), by about var(w) / (2 n mean(w)^2), more so for more classes, which would push the
    one-standard-error choice toward fewer classes.  A sample whose median effective size over the posterior draws is below ``min_ess`` is integrated again with twice
    the importance draws, up to ``max_importance``.  Returns ``(ll (draws, N), ess_median (N,), ess_min (N,), n_used (N,))``."""
    import numpy as np
    from mblfplus.scores import integrate_scores
    idx = model._index(max_draws)
    lam, sig2, noise, cO = model._draw_parameters(idx)
    n = model.modes[0].N
    mu = model._score_means(idx, model.X, n)
    c, h, H = model._gaussian_terms([m.data for m in model.modes], lam, sig2, noise, n)
    rng = np.random.default_rng(seed)
    out = np.zeros(c.shape)
    ess_med, ess_min, used = np.zeros(n), np.zeros(n), np.zeros(n, int)
    for i in range(n):
        m = int(n_importance)
        while True:
            r = integrate_scores(h[:, i], H[:, i], mu[:, i], cO, m, rng=rng)
            ess = np.asarray(r["ess"], float)
            if np.median(ess) >= min_ess or 2 * m > max_importance:
                break
            m *= 2
        out[:, i] = c[:, i] + r["log_integral"]
        ess_med[i], ess_min[i], used[i] = float(np.median(ess)), float(np.min(ess)), m
    return out, ess_med, ess_min, used


def leave_one_out(model, opts: dict, seed: int) -> dict:
    """PSIS-LOO over the samples (the package's ``loo``: every sample held out whole, its scores integrated by importance sampling) on at most ``max_draws`` posterior
    draws, before the draws are thinned for keeping.  A failure here never fails the fit: ``{"error": ...}`` is returned instead."""
    import numpy as np
    import mblfplus as mp
    C, S = model.draws["lp__"].shape
    idx = mp.thin_index(C, S, int(opts["max_draws"]))
    say(0.9, f"Leave-one-out over the {model.X.shape[0]} samples ({C * idx.size} draws, {int(opts['n_importance'])} importance draws each)")
    t0 = time.time()
    try:
        from mblfplus import diagnostics as dg
        ll, ess_med, ess_min, used = adaptive_log_likelihood(model, int(opts["max_draws"]), int(opts["n_importance"]), seed)
        L = dg.loo(ll.reshape(C, -1, ll.shape[1]))
    except Exception as exc:                                             # noqa: BLE001 - the fit itself is kept
        return {"error": f"The leave-one-out could not be computed: {exc}", "seconds": time.time() - t0}
    k = np.asarray(L["pareto_k"], float)
    return {"elpd": float(L["elpd"]), "se": float(L["se"]), "p_loo": float(L["p_loo"]), "pointwise": [float(x) for x in np.asarray(L["pointwise"], float)],
            "pareto_k": [float(x) for x in k], "n_draws": int(C * idx.size), "n_importance": int(opts["n_importance"]), "seconds": time.time() - t0,
            "is_ess_median": [float(x) for x in ess_med], "is_ess_min": [float(x) for x in ess_min], "importance_used": [int(x) for x in used],
            "min_is_ess": MIN_IS_ESS}


def main(job: Path) -> int:
    import numpy as np
    try:
        inp = json.loads((job / "input.json").read_text(encoding="utf-8"))
        arrays = dict(np.load(job / "input.npz"))
        t0 = time.time()
        meta = run(inp, arrays, job)
        meta["seconds"] = time.time() - t0
        (job / "output.json").write_text(json.dumps(meta, default=float), encoding="utf-8")
        say(1.0, "done")
        return 0
    except Exception as exc:                                             # noqa: BLE001 - every failure must reach the person as a sentence
        text = traceback.format_exc()
        msg = str(exc)
        if "compil" in text.lower() and ("make" in text.lower() or "error" in text.lower()):
            msg = "The Stan program could not be compiled in the engine. Remove the engine and prepare it again; if that does not help, report it."
        elif "RuntimeError" in text and "sampl" in text.lower():
            msg = f"The sampler stopped with an error: {exc}"
        else:
            msg = f"The fit failed: {exc}"
        (job / "error.json").write_text(json.dumps({"message": msg, "detail": text[-6000:]}), encoding="utf-8")
        print(text, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))

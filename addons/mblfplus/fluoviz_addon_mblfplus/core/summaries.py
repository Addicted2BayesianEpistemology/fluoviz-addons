"""What a fit says, as numbers the page draws (SPEC section 5).  numpy only: the package's fit object (``MvtBLFPlus`` / ``BFP``, loaded from the result) and the prepared data.

Every quantity is given with its posterior median and a 90 % credible interval (``q05``, ``q95``) over at most ``VIEW_DRAWS`` draws.  Intensities are in the units of the data
(the rescaling of the modes is undone).
"""
from __future__ import annotations

import numpy as np

from .. import vendor  # noqa: F401
import mblfplus as mp

VIEW_DRAWS = 200
LEVEL = (0.05, 0.5, 0.95)


def band(a: np.ndarray, axis=0) -> dict:
    """Median and 90 % interval of draws along ``axis``."""
    q = np.nanquantile(np.asarray(a, float), LEVEL, axis=axis)
    return {"q05": q[0], "median": q[1], "q95": q[2]}


def scalar(a) -> dict:
    a = np.asarray(a, float).reshape(-1)
    q = np.nanquantile(a, LEVEL)
    return {"q05": float(q[0]), "median": float(q[1]), "q95": float(q[2]), "mean": float(np.nanmean(a))}


def flat(a: np.ndarray) -> np.ndarray:
    """(chain, draw, ...) -> (chain * draw, ...)."""
    return a.reshape((-1,) + a.shape[2:])


def class_names(fit) -> list[str]:
    nf = fit.K - fit.n_dark
    return [f"Class {k + 1}" for k in range(nf)] + [f"Dark class {k + 1}" for k in range(fit.n_dark)]


def is_bfp(fit) -> bool:
    return type(fit).__name__ == "BFP"


def score_draws(fit, idx) -> np.ndarray:
    """eta in the units of the data of each class's reference mode, (draws, N, K)."""
    eta = flat(fit.scores()[:, idx])
    ref = np.asarray(fit.data_layout["is_ref"])              # (D, K): 1 where the mode is the reference of the class
    scale = np.array([float(m.scale) for m in fit.modes])
    per_class = np.array([scale[np.flatnonzero(ref[:, k])[0]] if ref[:, k].any() else scale[0] for k in range(fit.K)])
    return eta * per_class[None, None, :]


def classes(fit, infos) -> list[dict]:
    """Per class: its mean contribution to every mode (the mean over the samples of score x shape, in data units) with bands, its share of the fluorescence, and for BFP its
    spectra, yield and slack."""
    idx = fit._index(VIEW_DRAWS)
    eta = flat(fit.scores()[:, idx])                                             # (S, N, K) rescaled units
    ebar = eta.mean(axis=1)                                                      # (S, K)
    nf = fit.K - fit.n_dark
    share = ebar[:, :nf] / np.maximum(ebar[:, :nf].sum(axis=1, keepdims=True), 1e-300)
    names = class_names(fit)
    out = [{"k": k, "name": names[k], "dark": k >= nf, "modes": [], "share": scalar(share[:, k]) if k < nf else None,
            "mean_score": scalar(ebar[:, k] * float(fit.modes[0 if k < nf else 1].scale))} for k in range(fit.K)]
    for d, (m, info) in enumerate(zip(fit.modes, infos), start=1):
        f = flat(fit.surfaces(d, max_draws=VIEW_DRAWS))                           # (S, M, K), unit volume in the reference mode
        contrib = f * ebar[:, None, :] * float(m.scale)
        b = band(contrib, axis=0)                                                # each (M, K)
        for k in range(fit.K):
            present = bool(np.nanmax(np.abs(f[..., k])) > 0)
            out[k]["modes"].append({"name": info.name, "present": present,
                                    **({key: info.embed(b[key][:, k]) for key in b} if present else {})})
    if is_bfp(fit):
        sp = fit.spectra(max_draws=VIEW_DRAWS)
        u, v = flat(sp["u"]), flat(sp["v"])
        slack = flat(fit.slack_share(max_draws=VIEW_DRAWS)) if getattr(fit, "slack", False) else None
        yields = flat(fit.yields()) if "log_phi" in fit.draws and fit.draws["log_phi"].size else None
        for k in range(nf):
            out[k]["emission"] = {"x": np.asarray(sp["emission"], float), **band(u[..., k])}
            out[k]["excitation"] = {"x": np.asarray(sp["mu"], float), **band(v[..., k])}
            if slack is not None:
                out[k]["slack_share"] = scalar(slack[:, k])
            if yields is not None:
                out[k]["yield"] = scalar(yields[:, k])
    return out


def scores(fit) -> dict:
    idx = fit._index(VIEW_DRAWS)
    e = score_draws(fit, idx)
    b = band(e)
    return {"names": class_names(fit), "median": b["median"], "q05": b["q05"], "q95": b["q95"], "mean": e.mean(axis=0), "sd": e.std(axis=0)}


def covariates(fit, cov) -> list[dict]:
    """Per covariate: how much every class changes between its 10th and 90th percentile (the others at their mean), as a ratio of the scores, with the range of that ratio over the
    solutions the data cannot tell apart (the feasible set): a credible interval narrower than that range owes its narrowness to the prior."""
    if cov is None or not cov.keys:
        return []
    pub = cov.public()
    names = class_names(fit)
    out = []
    L = len(cov.keys)
    for j in range(L):
        lo, hi = float(pub["p10"][j]), float(pub["p90"][j])
        x_in, x_out = np.zeros(L), np.zeros(L)
        x_in[j], x_out[j] = (lo - cov.mean[j]) / cov.sd[j], (hi - cov.mean[j]) / cov.sd[j]
        R = flat(fit.removals(x_out, x_in))                                      # (S, K)
        fs = fit.feasible_set(max_draws=100, x_out=x_out, x_in=x_in)
        ratio = 1.0 - R
        rows = []
        for k in range(fit.K):
            rows.append({"k": k, "name": names[k], "ratio": scalar(ratio[:, k]), "prob_up": float(np.mean(ratio[:, k] > 1.0)),
                         "feasible_low": float(np.nanmedian(1.0 - fs["removal_high"][:, k])), "feasible_high": float(np.nanmedian(1.0 - fs["removal_low"][:, k]))})
        beta = flat(fit.draws["beta"])[:, :, j] / cov.sd[j]                      # per unit of the covariate, on the log scale
        out.append({"key": cov.keys[j], "label": cov.labels[j], "from": lo, "to": hi, "classes": rows,
                    "per_unit": [scalar(np.expm1(beta[:, k])) for k in range(fit.K)]})
    return out


def noise(fit, infos) -> list[dict]:
    """Per mode: the posterior of the measurement error against its prior, and its SD as a function of the signal (data units)."""
    idx = fit._index(VIEW_DRAWS)
    out = []
    pri = mp.resolve_noise_priors(fit.modes, fit.noise_priors) if fit.noise != "constant" else None
    for d, (m, info) in enumerate(zip(fit.modes, infos), start=1):
        sc = float(m.scale)
        top = float(np.nanquantile(np.abs(m.data), 0.995)) if np.isfinite(m.data).any() else 1.0
        mu = np.linspace(0.0, top, 60)
        sd = flat(fit.noise_sd(d, mu, max_draws=VIEW_DRAWS)) * sc
        row = {"mode": d, "name": info.name, "model": fit.noise, "curve": {"signal": mu * sc, **band(sd)}}
        if fit.noise == "constant":
            row["sd"] = scalar(np.sqrt(flat(fit.draws["psi2"][:, idx])[:, d - 1]) * sc)
        else:
            row["floor"] = {**scalar(flat(fit.draws["sigma0"][:, idx])[:, d - 1] * sc), "prior_median": float(np.exp(pri["floor_loc"][d - 1]) * sc),
                            "prior_sd_log": float(pri["floor_sd"][d - 1])}
            row["cv"] = {**scalar(flat(fit.draws["cv"][:, idx])[:, d - 1]), "prior_median": float(np.exp(pri["cv_loc"][d - 1])), "prior_sd_log": float(pri["cv_sd"][d - 1])}
            row["sharpness"] = {**scalar(flat(fit.draws["sharp"][:, idx])[:, d - 1]), "prior_median": float(np.exp(pri["sharp_loc"][d - 1])), "prior_sd_log": float(pri["sharp_sd"][d - 1])}
            c = row["cv"]["median"]
            row["knee"] = row["floor"]["median"] / c if c > 0 else None
        out.append(row)
    return out


def fitted(fit, d: int, idx=None) -> np.ndarray:
    """Posterior mean of the class part of mode d of every sample, sum_k eta_ik B_d lambda_dk, (M, N) in data units."""
    idx = fit._index(VIEW_DRAWS) if idx is None else idx
    S = flat(fit.surfaces(d, max_draws=None, projected=True)[:, idx])            # (S, M, K)
    eta = flat(fit.scores()[:, idx])                                             # (S, N, K)
    return np.einsum("smk,snk->mn", S, eta) / S.shape[0] * float(fit.modes[d - 1].scale)


def misfit(fit) -> dict:
    """Per mode and sample: the weighted root mean square of data minus the class part, relative to that of the data (0 = the classes describe the sample exactly)."""
    idx = fit._index(100)
    out = {}
    for d, m in enumerate(fit.modes, start=1):
        Y = m.data * float(m.scale)
        F = fitted(fit, d, idx)
        ok = np.isfinite(Y)
        w = m.weights[:, None] * ok
        r = np.sqrt(np.sum(w * np.where(ok, Y - F, 0) ** 2, axis=0) / np.maximum(np.sum(w * np.where(ok, Y, 0) ** 2, axis=0), 1e-300))
        out[d] = r
    return out


def verdict(diag: dict) -> dict:
    """ok | warn | bad, with the sentences that say why (the checks of the report's appendix)."""
    items, level = [], "ok"
    rh, eb, et = diag.get("max_rhat"), diag.get("min_ess_bulk"), diag.get("min_ess_tail")
    nd, ntd, eb_fmi = int(diag.get("n_divergent") or 0), int(diag.get("n_max_treedepth") or 0), diag.get("min_ebfmi")
    n = max(1, int(diag.get("n_chains") or 1) * int(diag.get("n_retained") or 1))

    def worse(new):
        nonlocal level
        order = {"ok": 0, "warn": 1, "bad": 2}
        level = new if order[new] > order[level] else level

    if rh is not None and np.isfinite(rh):
        if rh > 1.05:
            worse("bad")
            items.append(f"The chains disagree (largest R-hat {rh:.3f}, above 1.05): they have not found the same posterior.")
        elif rh > 1.01:
            worse("warn")
            items.append(f"The chains agree only roughly (largest R-hat {rh:.3f}, above 1.01).")
    ess = min([x for x in (eb, et) if x is not None and np.isfinite(x)], default=None)
    if ess is not None and ess < 100:
        worse("bad" if ess < 20 else "warn")
        items.append(f"Few independent draws (smallest effective sample size {ess:.0f}): intervals are rough. Sample longer.")
    if nd:
        worse("bad" if nd > 0.01 * n else "warn")
        items.append(f"{nd} divergent transition{'s' if nd != 1 else ''}: the sampler met a region it could not explore; raise the target acceptance rate.")
    if ntd > 0.1 * n:
        worse("warn")
        items.append(f"{ntd} of {n} iterations hit the largest tree depth: the sampler is slow here (the classes trade off along the feasible set).")
    if eb_fmi is not None and np.isfinite(eb_fmi) and eb_fmi < 0.3:
        worse("warn")
        items.append(f"Low E-BFMI ({eb_fmi:.2f}): the sampler explores the scale of the posterior poorly.")
    text = {"ok": "The sampler passed its checks.", "warn": "The sampler passed with warnings: read the intervals as approximate.",
            "bad": "The sampler did NOT pass its checks: do not interpret the classes before fitting again (longer, or with other settings)."}[level]
    return {"level": level, "text": text, "items": items}

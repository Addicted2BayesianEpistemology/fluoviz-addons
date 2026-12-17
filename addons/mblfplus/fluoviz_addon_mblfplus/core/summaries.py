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
# a class "may be empty" when the 5 % quantile of its share of the sizes of its group (fluorescent or dark classes) is below EMPTY_SHARE: its interval reaches zero
EMPTY_SHARE = 0.01
# BFP slack: a class "behaves as one fluorophore" when the 95 % quantile of its slack share is below SLACK_SHARE and the median of sigma_r below SLACK_ONE x slack_scale;
# it is "a group of fluorophores" when the median slack share is at least SLACK_SHARE and the 5 % quantile of sigma_r at least SLACK_GROUP x slack_scale; otherwise undecided.
# Since 1.4.0 (audit item 7) the share is the share of the class's light the slack moves (``slack_light_share``, the total-variation distance between the class and the
# product of its two spectra, both with unit volume), not the share of the variance of the log-surface over the whole domain, which the dark tails dominate (a 35 %
# departure gave 0.019 there).  5 % of the light moved is a light-weighted RMS departure of about 13 % in the log (TV ~ 0.4 x RMS), above the cv of a fluorimeter.
SLACK_SHARE = 0.05
SLACK_ONE = 0.5
SLACK_GROUP = 0.25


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


def ref_scales(fit) -> np.ndarray:
    """The scale of the reference mode of every class (the fluorescence for the fluorescent classes, the absorbance for the dark ones), (K,)."""
    ref = np.asarray(fit.data_layout["is_ref"])
    scale = np.array([float(m.scale) for m in fit.modes])
    return np.array([scale[np.flatnonzero(ref[:, k])[0]] if ref[:, k].any() else scale[0] for k in range(fit.K)])


def sizes(fit) -> list[dict]:
    """Per class: the posterior of its size (e^gamma, the median level of its scores, in the units of its reference mode) and of its share of the sizes of its group, and
    whether it may be empty (the 5 % quantile of that share below ``EMPTY_SHARE``: the prior shrinks sizes, and K is only a cap)."""
    idx = fit._index(VIEW_DRAWS)
    size = flat(fit.draws["size"][:, idx]).astype(float)                         # (S, K), relabelled
    g = np.asarray(fit.groups)
    sc = ref_scales(fit)
    out = []
    for k in range(fit.K):
        same = g == g[k]
        share = size[:, k] / np.maximum(size[:, same].sum(axis=1), 1e-300)
        sh = scalar(share)
        out.append({"k": k, "size": scalar(size[:, k] * sc[k]), "size_share": sh, "empty": bool(same.sum() > 1 and sh["q05"] < EMPTY_SHARE)})
    return out


def use_words(fit, sz: list[dict]) -> dict:
    """How many classes the data use: ``{"used", "K", "dark_used", "n_dark", "empty": [names], "text"}``."""
    names = class_names(fit)
    nf = fit.K - fit.n_dark
    used = sum(1 for z in sz[:nf] if not z["empty"])
    dark_used = sum(1 for z in sz[nf:] if not z["empty"])
    empty = [names[z["k"]] for z in sz if z["empty"]]
    text = f"The data use {used} of the {nf} fluorescent class{'es' if nf != 1 else ''}"
    if fit.n_dark:
        text += f" and {dark_used} of the {fit.n_dark} dark class{'es' if fit.n_dark != 1 else ''}"
    if empty:
        one = len(empty) == 1
        names_ = empty[0] if one else ", ".join(empty[:-1]) + " and " + empty[-1]
        text += (f": the size of {names_} may be zero ({'its interval reaches' if one else 'their intervals reach'} zero), so {'its picture is' if one else 'their pictures are'} "
                 "drawn from the prior and say" + ("s" if one else "") + " nothing about the samples.")
    else:
        text += "."
    return {"used": used, "K": nf, "dark_used": dark_used, "n_dark": fit.n_dark, "empty": empty, "text": text}


def correlation(fit) -> dict:
    """The correlation between the log-scores of the classes beyond the covariates (``Corr``, relabelled): its posterior mean, 90 % interval and the probability that it is
    above zero, K x K."""
    idx = fit._index(VIEW_DRAWS)
    C = flat(fit.draws["Corr"][:, idx]).astype(float)                            # (S, K, K)
    q = np.quantile(C, (0.05, 0.95), axis=0)
    return {"names": class_names(fit), "mean": C.mean(axis=0), "q05": q[0], "q95": q[1], "prob_positive": (C > 0).mean(axis=0)}


def raw_yields(fit) -> np.ndarray | None:
    """BFP's apparent quantum yields in the units of the data, (draws, K), or None without them.  The fit's phi' is on the data rescaled per mode (fluorescence / s1,
    absorbance / s2); with eps = v e^-h / phi the yield in the units of the data is phi' s1 / s2, fluorescence units per absorbance unit (1.4.0, audit item 2: before, the
    rescaled phi' was reported, so two fits of the same instrument gave yields that could not be compared)."""
    if "log_phi" not in fit.draws or not fit.draws["log_phi"].size:
        return None
    y = flat(fit.yields())
    return y * float(fit.modes[0].scale) / float(fit.modes[1].scale) if len(fit.modes) > 1 else y


def slack_light_share(fit, max_draws: int | None = None) -> np.ndarray:
    """The share of the light of every BFP class that its slack moves, (chain, draw, K): half the weighted L1 distance between the class ``u v e^r / Z`` and the product of its
    spectra ``u v / Z'``, both with unit volume (a total-variation distance, 0 to 1).  Light-weighted, so the far tails, where a class has almost no light, count as little as
    their light (audit item 7)."""
    from mblfplus.model import unit_volume
    idx = fit._index(max_draws)
    lay = fit.data_layout
    em, ex = np.asarray(lay["em_idx"]) - 1, np.asarray(lay["ex_idx"]) - 1
    x = fit.draws["log_u"][:, idx][:, :, em, :] + fit.draws["log_v"][:, idx][:, :, ex, :]
    r = fit._slack_draws(idx)
    w = np.asarray(fit.modes[0].weights, float)
    S, P = unit_volume(x + r, w), unit_volume(x, w)
    return 0.5 * np.einsum("m,csmk->csk", w, np.abs(S - P))


def slack_verdict(share: dict, sigma: dict, scale: float) -> dict:
    """The reading of a BFP class with slack (report, chapter 5): one fluorophore, a group, or undecided (rule: ``SLACK_SHARE``, ``SLACK_ONE``, ``SLACK_GROUP``)."""
    if share["q95"] < SLACK_SHARE and sigma["median"] < SLACK_ONE * scale:
        return {"level": "one", "text": "Behaves as one fluorophore: the slack is near zero, so the class is one emission spectrum times one excitation spectrum and its "
                                        "spectra can be read as those of one fluorophore (or of fluorophores that always vary together)."}
    if share["median"] >= SLACK_SHARE and sigma["q05"] >= SLACK_GROUP * scale:
        return {"level": "group", "text": "A group of fluorophores: the class needs a clear departure from a product of two spectra. Its spectra are an average; fit "
                                          "MvtBLF+, whose classes have a free shape, to see it as it is."}
    return {"level": "undecided", "text": "Undecided: the slack is neither clearly zero nor clearly needed. Sample longer, or compare with MvtBLF+."}


def deviation(fit, abs_axis) -> dict | None:
    """BFP with the deviation h: sigma_h (one for all classes) and h_k on the absorbance wavelengths with its band (the model has eps_k = v_k e^{-h_k} / phi_k, so h is
    minus the log of the ratio by which the class's absorbance departs from its excitation spectrum: h > 0 = less absorbance; 0 = Kasha's rule holds), with the root mean square of h per class."""
    if not getattr(fit, "deviation", False) or "sigma_h" not in fit.draws or not fit.draws["sigma_h"].size:
        return None
    idx = fit._index(VIEW_DRAWS)
    sig = flat(fit.draws["sigma_h"][:, idx])[:, 0].astype(float)
    Z = flat(fit.draws["z_h"][:, idx]).astype(float)                              # (S, q_h, K)
    h = np.einsum("mq,sqk->smk", np.asarray(fit.bases_["Phi_h"], float), Z) * sig[:, None, None]
    w = np.asarray(fit.modes[int(fit.data_layout.get("abs_mode", 2)) - 1].weights, float)
    w = w / w.sum()
    rms = np.sqrt(np.einsum("m,smk->sk", w, h * h))
    nf = fit.K - fit.n_dark
    return {"sigma_h": scalar(sig), "scale": float(fit.h_scale), "x": np.asarray(abs_axis, float),
            "classes": [{"k": k, **band(h[:, :, k]), "rms": scalar(rms[:, k])} for k in range(nf)]}


def classes(fit, infos) -> list[dict]:
    """Per class: its mean contribution to every mode (the mean over the samples of score x shape, in data units) with bands, its share of the fluorescence, its size and
    whether it may be empty, and for BFP its spectra, yield, slack (with its verdict) and deviation h."""
    idx = fit._index(VIEW_DRAWS)
    eta = flat(fit.scores()[:, idx])                                             # (S, N, K) rescaled units
    ebar = eta.mean(axis=1)                                                      # (S, K)
    nf = fit.K - fit.n_dark
    share = ebar[:, :nf] / np.maximum(ebar[:, :nf].sum(axis=1, keepdims=True), 1e-300)
    names = class_names(fit)
    sz = sizes(fit)
    units = [infos[0].units or "data units", "absorbance"]
    out = [{"k": k, "name": names[k], "dark": k >= nf, "modes": [], "share": scalar(share[:, k]) if k < nf else None,
            "mean_score": {**scalar(ebar[:, k] * float(fit.modes[0 if k < nf else 1].scale)), "units": units[0 if k < nf else 1]},
            "size": sz[k]["size"], "size_share": sz[k]["size_share"], "empty": sz[k]["empty"]} for k in range(fit.K)]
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
        slack = flat(slack_light_share(fit, VIEW_DRAWS)) if getattr(fit, "slack", False) else None
        slack_logvar = flat(fit.slack_share(max_draws=VIEW_DRAWS)) if slack is not None else None          # the package's share of the log-variance, kept as a second number
        sigma_r = flat(fit.draws["sigma_r"][:, fit._index(VIEW_DRAWS)]).astype(float) if slack is not None else None
        yields = raw_yields(fit)
        dev = deviation(fit, infos[1].axes[0] if len(infos) > 1 else [])
        for k in range(nf):
            out[k]["emission"] = {"x": np.asarray(sp["emission"], float), **band(u[..., k])}
            out[k]["excitation"] = {"x": np.asarray(sp["mu"], float), **band(v[..., k])}
            if slack is not None:
                out[k]["slack_share"] = scalar(slack[:, k])
                out[k]["slack_logvar_share"] = scalar(slack_logvar[:, k])
                out[k]["sigma_r"] = {**scalar(sigma_r[:, k]), "prior_scale": float(fit.slack_scale)}
                out[k]["slack_verdict"] = slack_verdict(out[k]["slack_share"], out[k]["sigma_r"], float(fit.slack_scale))
            if yields is not None:
                out[k]["yield"] = {**scalar(yields[:, k]), "units": f"{units[0]} per absorbance unit (unit-volume spectra)"}
            if dev is not None:
                c = dev["classes"][k]
                out[k]["deviation"] = {"x": dev["x"], "q05": c["q05"], "median": c["median"], "q95": c["q95"], "rms": c["rms"]}
    return out


def scores(fit) -> dict:
    idx = fit._index(VIEW_DRAWS)
    e = score_draws(fit, idx)
    b = band(e)
    with np.errstate(divide="ignore"):
        le = np.log(e)
    # 1.4.0 (audit item 5): the scores are log-normal in the model (log eta = gamma + beta'x + zeta), so their posterior on the log scale is what clustering and LDA need
    return {"names": class_names(fit), "median": b["median"], "q05": b["q05"], "q95": b["q95"], "mean": e.mean(axis=0), "sd": e.std(axis=0),
            "log_mean": le.mean(axis=0), "log_sd": le.std(axis=0)}


def ratio_rows(fit, x_out: np.ndarray, x_in: np.ndarray) -> list[dict]:
    """Per class: the ratio of the scores between the standardised designs ``x_out`` and ``x_in`` (``1 - removal``), with its 90 % interval, P(increase), and the feasible range
    of that ratio per draw (the extremes over the shears with the other classes of its kind: ``feasible_set`` with ``x_out`` / ``x_in``) and what sets the interval."""
    names = class_names(fit)
    R = flat(fit.removals(x_out, x_in))                                          # (S, K)
    from .feasible import feasible_set
    fs = feasible_set(fit, max_draws=100, x_out=x_out, x_in=x_in)                 # 1.4.0: within the noise (audit item 1); the strict bound kept next to it
    ratio = 1.0 - R
    rows = []
    for k in range(fit.K):
        low, high = scalar(1.0 - fs["removal_high"][:, k]), scalar(1.0 - fs["removal_low"][:, k])              # per draw: the extremes of the ratio over the shears
        slow, shigh = scalar(1.0 - fs["strict_removal_high"][:, k]), scalar(1.0 - fs["strict_removal_low"][:, k])
        r = scalar(ratio[:, k])
        rows.append({"k": k, "name": names[k], "ratio": r, "prob_up": float(np.mean(ratio[:, k] > 1.0)),
                     "feasible_low": low["median"], "feasible_high": high["median"], "feasible_low_band": low, "feasible_high_band": high,
                     "strict_low": slow["median"], "strict_high": shigh["median"],
                     "sets": what_sets(r, low, high)})
    return rows


def covariates(fit, cov) -> list[dict]:
    """Per covariate: how much every class changes, as a ratio of the scores, with the range of that ratio over the solutions the data cannot tell apart (the feasible set): a
    credible interval narrower than that range owes its narrowness to the prior.

    * a number (``kind: numeric``): between its 10th and 90th percentile (the others at their mean), and the relative change per unit;
    * a category (``kind: category``): every level against the reference level (reference coding) or against the average of the levels (sum coding), the others at their mean
      (``contrasts``); any two levels with ``contrast``."""
    if cov is None or not cov.keys:
        return []
    from .data import level_design
    pub = cov.public()
    out = []
    L = cov.L
    for key, label in zip(cov.keys, cov.labels):
        if key in cov.cats:
            c = cov.cats[key]
            base = None if c["coding"] == "sum" else c["reference"]
            against = "the average of the levels" if base is None else base
            x_in = level_design(pub, key, base)
            contrasts = []
            for lev in c["levels"]:
                if lev == base:
                    continue
                contrasts.append({"level": lev, "against": base, "against_words": against, "classes": ratio_rows(fit, level_design(pub, key, lev), x_in)})
            out.append({"key": key, "label": label, "kind": "category", "coding": c["coding"], "reference": c["reference"], "omitted": c.get("omitted"),
                        "levels": [{"level": lev, "n": int(m)} for lev, m in zip(c["levels"], c.get("counts") or [0] * len(c["levels"]))],
                        "against": against, "contrasts": contrasts, "classes": contrasts[0]["classes"] if contrasts else [], "per_unit": None})
            continue
        j = cov.numeric_index(key)
        lo, hi = float(pub["p10"][j]), float(pub["p90"][j])
        x_in, x_out = np.zeros(L), np.zeros(L)
        x_in[j], x_out[j] = (lo - cov.mean[j]) / cov.sd[j], (hi - cov.mean[j]) / cov.sd[j]
        beta = flat(fit.draws["beta"])[:, :, j] / cov.sd[j]                      # per unit of the covariate, on the log scale
        out.append({"key": key, "label": label, "kind": "numeric", "from": lo, "to": hi, "classes": ratio_rows(fit, x_out, x_in),
                    "per_unit": [scalar(np.expm1(beta[:, k])) for k in range(fit.K)]})
    return out


def contrast(fit, cov: dict, key: str, a: str, b: str | None) -> dict:
    """Level ``a`` of the category ``key`` against level ``b`` (None = the average of the levels), everything else at its mean: ``ratio_rows`` (``cov`` the public covariates
    of the fit)."""
    from .data import level_design
    return {"key": key, "a": a, "b": b, "classes": ratio_rows(fit, level_design(cov, key, a), level_design(cov, key, b))}


def what_sets(r: dict, low: dict, high: dict) -> str:
    """What sets the credible interval [r.q05, r.q95] of a ratio, compared with the feasible range [low, high] of that ratio, each bound with its interval over the draws:

    * ``data``: the interval reaches beyond the whole feasible range on both sides (r.q05 <= low.q05 and r.q95 >= high.q95): the data's own uncertainty is larger than
      what they cannot decide;
    * ``prior``: the feasible range reaches clearly beyond the interval on at least one side (low.q95 < r.q05 or high.q05 > r.q95) and the interval does not reach beyond the
      range on either side: inside the range the prior decides;
    * ``both``: anything else (the interval sticks out of the range on one side, the range out of the interval on the other, or the two are not clearly apart).
    ``unknown`` when a number is missing."""
    vals = [r["q05"], r["q95"], low["q05"], low["q95"], high["q05"], high["q95"]]
    if not all(np.isfinite(v) for v in vals):
        return "unknown"
    data_lo, data_hi = r["q05"] <= low["q05"], r["q95"] >= high["q95"]
    if data_lo and data_hi:
        return "data"
    prior_lo, prior_hi = low["q95"] < r["q05"], high["q05"] > r["q95"]
    if (prior_lo or prior_hi) and not (data_lo or data_hi):
        return "prior"
    return "both"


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


def component_images(fit, infos) -> np.ndarray:
    """The posterior mean of the shape of every fluorescent class on the EEM grid of the model, ``(K_fluorescent, n_em, n_ex)`` (NaN where there is no point), in the
    units that make ``EEM ~ sum_k score_k x image_k`` with the published scores (``score_draws``: eta in data units)."""
    nf = fit.K - fit.n_dark
    f = flat(fit.surfaces(1, max_draws=VIEW_DRAWS)).mean(axis=0)                  # (M, K), unit volume
    return np.stack([infos[0].embed(f[:, k]) for k in range(nf)])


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
        out[d] = np.where(ok.any(axis=0), r, np.nan)                            # a sample without this measurement (a partial fit) has no misfit there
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

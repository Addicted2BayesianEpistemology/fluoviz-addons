"""The payload of a result ``mblfplus-N``: what the page draws, the variables it publishes, and what they cannot say (FluoViz's caveats).

The fit itself is kept in ``payload["fitted"]`` (``core.fitting.pack``): a result read back after the project was closed and opened again is the same fit.  EEM images go to the
browser as float32 ``(n_ex, n_em)`` (FluoViz's orientation: rows = excitation)."""
from __future__ import annotations

import numpy as np

from .. import __version__
from ..core import choice as CH
from ..core import frozen as FZ
from ..core import summaries as SM
from ..core.data import ModeInfo
from ..core.spec import KIND_WORDS

FEASIBLE = ("A non-negative factorisation is not unique: a range of class shapes and scores (the feasible set) describes the data equally well, and inside it the prior "
            "decides. Where the page shows the feasible range, a credible interval narrower than it owes its narrowness to the prior.")
NOT_ID = "A class that passes its checks is stable and reproducible; that does not say that it is one substance."
SIZE = "The share of a class is its share of the fluorescence signal, not of the organic matter: classes differ in fluorescence efficiency."
LOO_PLUG_IN = ("The held-out density takes the noise of every value at the basis fit of the sample's own data (a plug-in), and the data divided by the root mean square of "
               "each measurement: compare samples of one model, not numbers across data sets.")
UNUSUAL = "A surprising sample is unusual among these samples, not wrong: check it before excluding it."
ABS_SURPRISE = ("The prediction of the absorbance from the EEM uses the classes the fit found, so it can only say whether the spectrum matches the fluorescence as the training samples "
                "showed it. It is in-sample (the fit saw the sample's absorbance, so the number is a little too good), and the wavelengths are not independent (one shift moves "
                "them all): compare samples, do not read it as a test.")


def infos_from(payload: dict) -> list[ModeInfo]:
    return [ModeInfo(g["name"], [np.asarray(a, float) for a in g["axes"]], np.asarray(g["index"], int), g["units"], g["lengthscales"], int(g["n_basis"]), float(g["captured"]),
                     bool(g["at_cap"]), int(g.get("needed") or g["n_basis"]), str(g.get("basis") or "gp"), dict(g.get("choice") or {}),
                     None, dict(g.get("points") or {})) for g in payload["grid"]]


def _browser(a: np.ndarray, two_d: bool) -> np.ndarray:
    a = np.asarray(a, float)
    return np.ascontiguousarray(a.T if two_d else a).astype(np.float32)


def classes_view(fit, infos) -> list[dict]:
    out = SM.classes(fit, infos)
    for c in out:
        for m, info in zip(c["modes"], infos):
            for key in ("q05", "median", "q95"):
                if key in m:
                    m[key] = _browser(m[key], len(info.axes) == 2)
        for key in ("emission", "excitation"):
            if key in c:
                c[key] = {k: np.asarray(v, float).tolist() for k, v in c[key].items()}
    return out


def caveats(payload: dict) -> list[dict]:
    """The caveats of the whole result (FluoViz's registry ids; an older FluoViz shows an unknown id as a plain note)."""
    out = [{"id": "feasible-range", "text": FEASIBLE}, {"id": "not-identification", "text": NOT_ID}, {"id": "component-size", "text": SIZE}]
    v = (payload.get("diagnostics") or {}).get("verdict") or {}
    if v.get("level") in ("warn", "bad"):
        out.insert(0, {"id": "failed-checks", "text": v.get("text") + (" " + " ".join(v.get("items") or []) if v.get("items") else "")})
    bad = [a for a in payload.get("adequacy") or [] if a.get("informative") and not a.get("adequate")]
    if bad:
        out.append({"id": "basis-truncation", "text": "The basis of the " + " and the ".join(a["name"] for a in bad) + " does not resolve the data down to the noise: part of the "
                    "signal is read as proportional noise. Shorten the length-scales or allow more basis functions."})
    use = payload.get("use") or {}
    if use.get("empty"):
        out.append({"id": "empty-class", "text": use["text"] + " Report only the classes whose size is clearly above zero."})
    return out


def versions(meta: dict, seed: int) -> dict:
    """The reproducibility record: the add-on, FluoViz, the packages and CmdStan that made the fit (the engine reports its own), and the seed."""
    out = {"addon": __version__, "fluoviz": "", "mblfplus": "", "bfp": "", "cmdstan": "", "seed": int(seed)}
    try:
        import fluoviz
        out["fluoviz"] = str(fluoviz.__version__)
    except Exception:                                                           # noqa: BLE001
        pass
    eng = dict(meta.get("versions") or {})
    if not eng.get("mblfplus"):
        import bfp
        import mblfplus as mp
        eng.setdefault("mblfplus", mp.__version__)
        eng.setdefault("bfp", bfp.__version__)
    out.update({k: str(v) for k, v in eng.items() if v is not None})
    return out


def log_tag(tag: str) -> str:
    """The name of the log-score variable of a score variable: ``mblfplus_c1`` -> ``mblfplus_logc1`` (1.4.0)."""
    return tag.replace("mblfplus_", "mblfplus_log", 1)


def var_tags(fit) -> list[str]:
    """The names of the score variables, class by class (``mblfplus_c<k>``, then ``mblfplus_d<k>`` for the dark classes)."""
    nf = fit.K - fit.n_dark
    return [f"mblfplus_c{k + 1}" for k in range(nf)] + [f"mblfplus_d{k + 1}" for k in range(fit.n_dark)]


def component_images(fit, infos, tags: list[str]) -> dict | None:
    """The contract with Clustering & LDA (``fluoviz.server.analysis.component_images_payload``): every fluorescent class as an EEM, so that a direction in the space of the
    scores can be drawn as an EEM, and the scores are marked as scores."""
    try:
        from fluoviz.server.analysis import component_images_payload
    except ImportError:
        return None
    nf = fit.K - fit.n_dark
    imgs = SM.component_images(fit, infos)
    names = SM.class_names(fit)[:nf]
    return component_images_payload(imgs, score_vars=tags[:nf], names=names, mean_image=None, kind="nonnegative", ex=np.asarray(infos[0].axes[1], float),
                                    em=np.asarray(infos[0].axes[0], float),
                                    description="The shape of every class (its posterior mean, on the grid of the model), in the units that make an EEM the sum of the "
                                                "classes times their scores.")


def assemble(prepared, cfg, fit, meta: dict, packed: dict, seconds: float) -> tuple[dict, dict, dict, dict]:
    """``(payload, variables, var_info, summary)`` of a fit."""
    infos = prepared.info
    diag = dict(meta.get("diagnostics") or {})
    diag["verdict"] = SM.verdict(diag)
    sc = SM.scores(fit)
    mis = SM.misfit(fit)
    cls = classes_view(fit, infos)
    sz = [{"k": c["k"], "empty": c["empty"]} for c in cls]
    tags = var_tags(fit)
    payload = {
        "version": 1,
        "model": {"kind": cfg.kind, "words": KIND_WORDS[cfg.kind], "K": cfg.K, "n_dark": cfg.n_dark, "noise": cfg.noise, "link": cfg.link if cfg.kind == "bfp" else None,
                  "slack": cfg.slack, "deviation": cfg.deviation, "bfp": dict(cfg.bfp) if cfg.kind == "bfp" else None, "priors": dict(cfg.priors),
                  "noise_priors": {m: dict(v) for m, v in cfg.noise_priors.items()} if cfg.noise != "constant" else None},
        "data": prepared.public(),
        "grid": [{**i.public(), "index": np.asarray(i.index, int).tolist()} for i in infos],
        "adequacy": prepared.adequacy,
        "classes": cls,
        "use": SM.use_words(fit, sz),
        "correlation": SM.correlation(fit),
        "scores": {"ids": list(prepared.ids), **{k: (np.asarray(v, float) if k != "names" else v) for k, v in sc.items()}},
        "covariates": SM.covariates(fit, prepared.cov),
        "noise": SM.noise(fit, infos),
        "misfit": {infos[d - 1].name: np.asarray(v, float) for d, v in mis.items()},
        "diagnostics": diag,
        "timing": meta.get("info", {}),
        "seconds": seconds,
        "notes": list(prepared.notes),
        "sampler": {"chains": cfg.chains, "warmup": cfg.warmup, "draws": cfg.draws, "adapt_delta": cfg.adapt_delta, "max_treedepth": cfg.max_treedepth, "keep": cfg.keep},
        "versions": versions(meta, cfg.seed),
        "fitted": packed,
    }
    payload["deviation"] = SM.deviation(fit, infos[1].axes[0]) if len(infos) > 1 else None
    payload["loo"] = CH.loo_summary(meta.get("loo"), CH.n_values(fit))
    payload["chains"] = CH.chain_agreement(fit)
    if not payload["chains"]["agree"]:                                         # chains on different solutions: at least a warning, said in the verdict
        v = diag["verdict"]
        v["items"] = list(v["items"]) + [payload["chains"]["text"]]
        if v["level"] == "ok":
            v.update(level="warn", text="The sampler passed with warnings: read the intervals as approximate.")
    ac = FZ.abs_check(fit, infos, prepared.cov)
    payload["abs_check"] = None if ac is None else {"z": np.asarray(ac["z"], float), "outside": np.asarray(ac["outside"], float)}
    ci = component_images(fit, infos, tags)
    if ci is not None:
        payload["component_images"] = ci
    payload["caveats"] = caveats(payload)
    variables, var_info = {}, {}
    units = infos[0].units or "data units"
    shared = [c for c in payload["caveats"] if c["id"] in ("failed-checks", "feasible-range")]
    lacking = prepared.lacking()
    if lacking:
        shared = shared + [{"id": "partial-samples", "text": f"{len(lacking)} sample{'s' if len(lacking) != 1 else ''} lack the absorbance: "
                            f"{'their' if len(lacking) != 1 else 'its'} scores come from the EEM alone (the scores of dark classes from the prior and the correlation between "
                            "the classes), with wider intervals."}]
    for k, name in enumerate(sc["names"]):
        dark = name.startswith("Dark")
        tag = tags[k]
        u = "absorbance" if dark else units
        variables[tag] = np.asarray(sc["mean"][:, k], float)
        variables[tag + "_sd"] = np.asarray(sc["sd"][:, k], float)
        cav = list(shared)
        if cls[k]["empty"]:
            cav.append({"id": "empty-class", "text": f"The size of {name.lower()} may be zero (its interval reaches zero): its scores say little about the samples."})
        var_info[tag] = {"kind": "numeric", "label": f"{name}: score ({u})", "units": u,
                         "description": f"The posterior mean of the score of {name.lower()}: its mean intensity over the {'absorbance spectrum' if dark else 'EEM'} in the sample.",
                         "caveats": cav}
        var_info[tag + "_sd"] = {"kind": "numeric", "label": f"{name}: uncertainty of the score", "units": u,
                                 "description": f"The posterior standard deviation of the score of {name.lower()}."}
        lt = log_tag(tag)                                                       # 1.4.0 (audit item 5): the scores on the scale the model has them on
        variables[lt] = np.asarray(sc["log_mean"][:, k], float)
        variables[lt + "_sd"] = np.asarray(sc["log_sd"][:, k], float)
        var_info[lt] = {"kind": "numeric", "label": f"{name}: log-score (natural log of {u})", "units": f"log({u})",
                        "description": f"The posterior mean of the natural logarithm of the score of {name.lower()}. The model has the scores log-normal (their logarithm is "
                                       "a linear function of the covariates plus a Gaussian deviation), so the log-scores are the scale for clustering, LDA and distances: "
                                       "on the scores themselves a few samples with large scores dominate. A difference of 1 is a factor of e (2.7).", "caveats": cav}
        var_info[lt + "_sd"] = {"kind": "numeric", "label": f"{name}: uncertainty of the log-score", "units": f"log({u})",
                                "description": f"The posterior standard deviation of the natural logarithm of the score of {name.lower()} (a symmetric error bar on that scale)."}
    for d, v in mis.items():
        nm = infos[d - 1].name
        key = "mblfplus_misfit" if d == 1 else f"mblfplus_misfit_{nm[:3]}"
        variables[key] = np.asarray(v, float)
        var_info[key] = {"kind": "numeric", "label": f"Non-negative classes: misfit of the {nm} (relative)", "units": "ratio (0 = described exactly)",
                         "description": f"The root mean square of the {nm} minus the classes, relative to that of the {nm} (0 = described exactly). In-sample: the sample was fitted.",
                         "caveats": [{"id": "in-sample", "text": "Computed on the samples the model was fitted to: optimistic for new samples."}]}
    if payload["abs_check"] is not None:
        variables["mblfplus_abs_surprise"] = payload["abs_check"]["z"]
        var_info["mblfplus_abs_surprise"] = {"kind": "numeric", "label": "Non-negative classes: absorbance against its prediction from the EEM",
                                             "units": "root mean square of z (about 1 = as expected)",
                                             "description": "How far the measured absorbance spectrum is from the spectrum the model predicts from the sample's EEM (and covariates) "
                                                            "alone: the root mean square over the wavelengths of (measured - predicted) / predictive SD. About 1 when the absorbance "
                                                            "matches the fluorescence; a much larger value can point to an inner-filter problem or to something that absorbs "
                                                            "without fluorescing.",
                                             "caveats": [{"id": "in-sample", "text": ABS_SURPRISE}, {"id": "relative-outlier", "text": UNUSUAL}]}
    lo = payload["loo"]
    if lo and not lo.get("error"):
        variables["mblfplus_loo"] = np.asarray(lo["per_value"], float)
        var_info["mblfplus_loo"] = {"kind": "numeric", "label": "Non-negative classes: how typical (held-out log density per value)",
                                    "units": "log density per measured value (nats; rescaled data)",
                                    "description": "The leave-one-out log predictive density of the sample's measurements (the sample held out whole, PSIS-LOO), divided by its "
                                                   "number of measured values: low = the model finds the sample surprising. Differences between samples matter, not the level.",
                                    "caveats": [{"id": "relative-outlier", "text": UNUSUAL}, {"id": "loo-plug-in", "text": LOO_PLUG_IN}]}
        variables["mblfplus_pareto_k"] = np.asarray(lo["pareto_k"], float)
        var_info["mblfplus_pareto_k"] = {"kind": "numeric", "label": "Non-negative classes: influence of the sample (Pareto k)", "units": "none (shape of a Pareto tail)",
                                         "description": f"The Pareto k of the sample's leave-one-out: above {CH.K_OK} the model changes noticeably without the sample (influential or "
                                                        "unusual), and its held-out density is rough.",
                                         "caveats": [{"id": "relative-outlier", "text": UNUSUAL}]}
    summary = {"kind": cfg.kind, "K": cfg.K, "n_dark": cfg.n_dark, "modes": [i.name for i in infos], "n_samples": prepared.N, "verdict": diag["verdict"]["level"],
               "converged": diag["verdict"]["level"] != "bad", "covariates": [] if prepared.cov is None else list(prepared.cov.labels), "caveats": payload["caveats"],
               "classes_used": payload["use"]["used"], "versions": payload["versions"], "seed": cfg.seed,
               "elpd_loo": lo["elpd"] if lo and not lo.get("error") else None, "loo_se": lo["se"] if lo and not lo.get("error") else None}
    return payload, variables, var_info, summary


def for_browser(payload: dict) -> dict:
    return {k: v for k, v in payload.items() if k not in ("fitted", "component_images")}

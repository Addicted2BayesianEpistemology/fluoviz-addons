"""The payload of a result ``mblfplus-N``: what the page draws, the variables it publishes, and what they cannot say (FluoViz's caveats).

The fit itself is kept in ``payload["fitted"]`` (``core.fitting.pack``): a result read back after the project was closed and opened again is the same fit.  EEM images go to the
browser as float32 ``(n_ex, n_em)`` (FluoViz's orientation: rows = excitation)."""
from __future__ import annotations

import numpy as np

from ..core import summaries as SM
from ..core.data import ModeInfo
from ..core.spec import KIND_WORDS

FEASIBLE = ("A non-negative factorisation is not unique: a range of class shapes and scores (the feasible set) describes the data equally well, and inside it the prior "
            "decides. Where the page shows the feasible range, a credible interval narrower than it owes its narrowness to the prior.")
NOT_ID = "A class that passes its checks is stable and reproducible; that does not say that it is one substance."
SIZE = "The share of a class is its share of the fluorescence signal, not of the organic matter: classes differ in fluorescence efficiency."


def infos_from(payload: dict) -> list[ModeInfo]:
    return [ModeInfo(g["name"], [np.asarray(a, float) for a in g["axes"]], np.asarray(g["index"], int), g["units"], g["lengthscales"], int(g["n_basis"]), float(g["captured"]),
                     bool(g["at_cap"])) for g in payload["grid"]]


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
    return out


def assemble(prepared, cfg, fit, meta: dict, packed: dict, seconds: float) -> tuple[dict, dict, dict, dict]:
    """``(payload, variables, var_info, summary)`` of a fit."""
    infos = prepared.info
    diag = dict(meta.get("diagnostics") or {})
    diag["verdict"] = SM.verdict(diag)
    sc = SM.scores(fit)
    mis = SM.misfit(fit)
    payload = {
        "version": 1,
        "model": {"kind": cfg.kind, "words": KIND_WORDS[cfg.kind], "K": cfg.K, "n_dark": cfg.n_dark, "noise": cfg.noise, "link": cfg.link if cfg.kind == "bfp" else None,
                  "slack": cfg.slack, "priors": dict(cfg.priors)},
        "data": prepared.public(),
        "grid": [{**i.public(), "index": np.asarray(i.index, int).tolist()} for i in infos],
        "adequacy": prepared.adequacy,
        "classes": classes_view(fit, infos),
        "scores": {"ids": list(prepared.ids), **{k: (np.asarray(v, float) if k != "names" else v) for k, v in sc.items()}},
        "covariates": SM.covariates(fit, prepared.cov),
        "noise": SM.noise(fit, infos),
        "misfit": {infos[d - 1].name: np.asarray(v, float) for d, v in mis.items()},
        "diagnostics": diag,
        "timing": meta.get("info", {}),
        "seconds": seconds,
        "notes": list(prepared.notes),
        "sampler": {"chains": cfg.chains, "warmup": cfg.warmup, "draws": cfg.draws, "adapt_delta": cfg.adapt_delta, "max_treedepth": cfg.max_treedepth},
        "fitted": packed,
    }
    payload["caveats"] = caveats(payload)
    variables, var_info = {}, {}
    units = infos[0].units or "data units"
    shared = [c for c in payload["caveats"] if c["id"] in ("failed-checks", "feasible-range")]
    for k, name in enumerate(sc["names"]):
        dark = name.startswith("Dark")
        tag = f"mblfplus_{'d' if dark else 'c'}{(k - (fit.K - fit.n_dark)) + 1 if dark else k + 1}"
        u = "absorbance" if dark else units
        variables[tag] = np.asarray(sc["mean"][:, k], float)
        variables[tag + "_sd"] = np.asarray(sc["sd"][:, k], float)
        var_info[tag] = {"kind": "numeric", "label": f"{name}: score ({u})",
                         "description": f"The posterior mean of the score of {name.lower()}: its mean intensity over the {'absorbance spectrum' if dark else 'EEM'} in the sample.",
                         "caveats": shared}
        var_info[tag + "_sd"] = {"kind": "numeric", "label": f"{name}: uncertainty of the score", "description": f"The posterior standard deviation of the score of {name.lower()}."}
    for d, v in mis.items():
        nm = infos[d - 1].name
        key = "mblfplus_misfit" if d == 1 else f"mblfplus_misfit_{nm[:3]}"
        variables[key] = np.asarray(v, float)
        var_info[key] = {"kind": "numeric", "label": f"Non-negative classes: misfit of the {nm} (relative)",
                         "description": f"The root mean square of the {nm} minus the classes, relative to that of the {nm} (0 = described exactly). In-sample: the sample was fitted.",
                         "caveats": [{"id": "in-sample", "text": "Computed on the samples the model was fitted to: optimistic for new samples."}]}
    summary = {"kind": cfg.kind, "K": cfg.K, "n_dark": cfg.n_dark, "modes": [i.name for i in infos], "n_samples": prepared.N, "verdict": diag["verdict"]["level"],
               "converged": diag["verdict"]["level"] != "bad", "covariates": [] if prepared.cov is None else list(prepared.cov.labels), "caveats": payload["caveats"]}
    return payload, variables, var_info, summary


def for_browser(payload: dict) -> dict:
    return {k: v for k, v in payload.items() if k != "fitted"}

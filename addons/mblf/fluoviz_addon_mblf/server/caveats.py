"""What the outputs of a fit cannot say (review warnings H7, H8, M39, L09), computed from the payload of the result so that old results get them too.

The identifiers are those of FluoViz's registry (``fluoviz.core.caveats``): ``rotation-convention``, ``in-sample``, ``failed-checks``.  A caveat travels as ``{"id", "text"}`` in
``var_info[name]["caveats"]`` and ``summary["caveats"]``; the notes beside a CSV are rows ``{"subject", "text", "anchor"}``.  An older FluoViz ignores both.  No text cites unpublished
work."""
from __future__ import annotations

import numpy as np

ROTATION = ("Factor scores and each factor's share follow one convention (Varimax rotation, order by strength, sign of the largest loading); another convention gives other numbers "
            "for the same fit. Predictions, total shared variation and covariate effects do not depend on it.")
ML_HELD_OUT = ("This fit is maximum likelihood: the samples were not left out, so these coverages and gains are in-sample and optimistic. Use the full posterior (MCMC) for held-out "
               "checks.")
ML_DENSITY = ("This fit is maximum likelihood: the samples were not left out, so this log density is in-sample and optimistic. Use the full posterior (MCMC) for held-out checks.")
R2_IN_SAMPLE = "R squared under the fitted model, not held out; see the held-out comparison for validation."

ANCHOR = {"rotation-convention": "shares", "in-sample": "outliers", "failed-checks": "fit"}


def is_ml(pl: dict) -> bool:
    """A maximum-likelihood fit: its leave-one-out numbers are in-sample (one point, no importance weights)."""
    return pl.get("estimation") == "ml"


def convergence_text(pl: dict) -> str | None:
    """The sentence of review M39 when the fit did not converge (verdict warn or bad), with the numbers of this fit; None when it converged."""
    diag = pl.get("diagnostics") or {}
    v = diag.get("verdict") or {}
    lvl = v.get("level")
    if lvl not in ("warn", "bad"):
        return None
    if is_ml(pl):
        facts = []
        if not diag.get("converged", True):
            facts.append("the optimiser did not report convergence")
        k, n = diag.get("n_starts_at_optimum"), diag.get("n_starts")
        if n and k is not None and k < 2:
            facts.append(f"only {int(k)} of {int(n)} starting points reached the best likelihood")
        return ("The maximum-likelihood fit may not have found its best point" + (f" ({'; '.join(facts)})" if facts else "") +
                ": the scores and intervals are provisional.")
    facts = []
    rh = diag.get("max_rhat")
    if rh is not None and np.isfinite(rh):
        facts.append(f"largest R-hat {float(rh):.3f}")
    nd = int(diag.get("n_divergent") or 0)
    if nd:
        facts.append(f"{nd} divergent transition{'s' if nd != 1 else ''}")
    eb, et = diag.get("min_ess_bulk"), diag.get("min_ess_tail")
    ess = min([float(x) for x in (eb, et) if x is not None and np.isfinite(x)], default=None)
    if ess is not None and ess < 400:
        facts.append(f"smallest effective sample size {ess:.0f}")
    head = "The sampler did not converge for this fit" if lvl == "bad" else "The sampler converged only with warnings for this fit"
    return head + (f" ({', '.join(facts)})" if facts else "") + ": the scores and intervals are provisional."


def _c(cid: str, text: str) -> dict:
    return {"id": cid, "text": text}


def variable_caveats(pl: dict, names) -> dict[str, list[dict]]:
    """``{variable: [caveat, ...]}`` for the variables a fit publishes (``mblf_f<k>``, ``mblf_f<k>_sd``, ``mblf_loo``, ``mblf_pareto_k``)."""
    K = int(pl.get("K") or 0)
    conv = convergence_text(pl)
    out: dict[str, list[dict]] = {}
    for nm in names:
        cs = []
        if conv:
            cs.append(_c("failed-checks", conv))
        if nm.startswith("mblf_f") and K > 1:
            cs.append(_c("rotation-convention", ROTATION))
        if nm == "mblf_loo" and is_ml(pl):
            cs.append(_c("in-sample", ML_DENSITY))
        if cs:
            out[nm] = cs
    return out


def result_caveats(pl: dict) -> list[dict]:
    """The caveats of the result as a whole (``summary["caveats"]``)."""
    out = []
    conv = convergence_text(pl)
    if conv:
        out.append(_c("failed-checks", conv))
    if int(pl.get("K") or 0) > 1:
        out.append(_c("rotation-convention", ROTATION))
    if is_ml(pl):
        out.append(_c("in-sample", ML_HELD_OUT))
    return out


def _row(subject: str, cid: str, text: str) -> dict:
    return {"subject": subject, "text": text, "anchor": ANCHOR.get(cid)}


def export_notes(pl: dict, what: str) -> list[dict]:
    """The notes saved beside a CSV of the result (``what``: scores, matrix, compare, loadings)."""
    K = int(pl.get("K") or 0)
    conv = convergence_text(pl)
    rows = []
    if what in ("scores", "loadings"):
        if conv:
            rows.append(_row("", "failed-checks", conv))
        if K > 1:
            cols = ([f"factor{k + 1}" for k in range(K)] + [f"factor{k + 1}_sd" for k in range(K)]) if what == "scores" else ["factor", "mean", "lower95", "upper95"]
            rows.append(_row(", ".join(cols), "rotation-convention", ROTATION))
        if what == "scores" and is_ml(pl):
            rows.append(_row("loo_per_value, pareto_k", "in-sample", ML_DENSITY))
    elif what == "matrix":
        rows.append(_row("R2_latent_mean, R2_latent_lower90, R2_latent_upper90, R2_measured_mean", "in-sample", R2_IN_SAMPLE))
        if conv:
            rows.append(_row("", "failed-checks", conv))
    elif what == "compare":
        if is_ml(pl):
            rows.append(_row("", "in-sample", ML_HELD_OUT))
        if conv:
            rows.append(_row("", "failed-checks", conv))
    return rows


def attach(pl: dict, var_info: dict, summary: dict) -> None:
    """Add the caveats of a fit to its published variables and to its summary (in place)."""
    for nm, cs in variable_caveats(pl, list(var_info)).items():
        var_info[nm]["caveats"] = list(var_info[nm].get("caveats") or []) + cs
    rc = result_caveats(pl)
    if rc:
        summary["caveats"] = list(summary.get("caveats") or []) + rc

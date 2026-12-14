"""What the outputs of a fit cannot say (review warnings H7, H8), computed from the payload of the result so that old results get them too.

The identifiers are those of FluoViz's registry (``fluoviz.core.caveats``): ``rotation-convention``, ``in-sample``.  A caveat travels as ``{"id", "text"}`` in
``var_info[name]["caveats"]`` and ``summary["caveats"]``; the notes beside a CSV are rows ``{"subject", "text", "anchor"}``.  An older FluoViz ignores both.  No text cites unpublished
work."""
from __future__ import annotations

ROTATION = ("Factor scores and each factor's share follow one convention (Varimax rotation, order by strength, sign of the largest loading); another convention gives other numbers "
            "for the same fit. Predictions, total shared variation and covariate effects do not depend on it.")
ML_HELD_OUT = ("This fit is maximum likelihood: the samples were not left out, so these coverages and gains are in-sample and optimistic. Use the full posterior (MCMC) for held-out "
               "checks.")
ML_DENSITY = ("This fit is maximum likelihood: the samples were not left out, so this log density is in-sample and optimistic. Use the full posterior (MCMC) for held-out checks.")

ANCHOR = {"rotation-convention": "shares", "in-sample": "outliers"}


def is_ml(pl: dict) -> bool:
    """A maximum-likelihood fit: its leave-one-out numbers are in-sample (one point, no importance weights)."""
    return pl.get("estimation") == "ml"


def _c(cid: str, text: str) -> dict:
    return {"id": cid, "text": text}


def variable_caveats(pl: dict, names) -> dict[str, list[dict]]:
    """``{variable: [caveat, ...]}`` for the variables a fit publishes (``mblf_f<k>``, ``mblf_f<k>_sd``, ``mblf_loo``, ``mblf_pareto_k``)."""
    K = int(pl.get("K") or 0)
    out: dict[str, list[dict]] = {}
    for nm in names:
        cs = []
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
    if int(pl.get("K") or 0) > 1:
        out.append(_c("rotation-convention", ROTATION))
    if is_ml(pl):
        out.append(_c("in-sample", ML_HELD_OUT))
    return out


def _row(subject: str, cid: str, text: str) -> dict:
    return {"subject": subject, "text": text, "anchor": ANCHOR.get(cid)}


def export_notes(pl: dict, what: str) -> list[dict]:
    """The notes saved beside a CSV of the result (``what``: scores, compare, loadings)."""
    K = int(pl.get("K") or 0)
    rows = []
    if what in ("scores", "loadings"):
        if K > 1:
            cols = ([f"factor{k + 1}" for k in range(K)] + [f"factor{k + 1}_sd" for k in range(K)]) if what == "scores" else ["factor", "mean", "lower95", "upper95"]
            rows.append(_row(", ".join(cols), "rotation-convention", ROTATION))
        if what == "scores" and is_ml(pl):
            rows.append(_row("loo_per_value, pareto_k", "in-sample", ML_DENSITY))
    elif what == "compare":
        if is_ml(pl):
            rows.append(_row("", "in-sample", ML_HELD_OUT))
    return rows


def attach(pl: dict, var_info: dict, summary: dict) -> None:
    """Add the caveats of a fit to its published variables and to its summary (in place)."""
    for nm, cs in variable_caveats(pl, list(var_info)).items():
        var_info[nm]["caveats"] = list(var_info[nm].get("caveats") or []) + cs
    rc = result_caveats(pl)
    if rc:
        summary["caveats"] = list(summary.get("caveats") or []) + rc

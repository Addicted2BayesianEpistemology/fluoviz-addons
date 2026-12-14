"""What the outputs of a network cannot say (review warnings M14, M36, M38), with the numbers of the result.

The identifiers are those of FluoViz's registry (``fluoviz.core.caveats``): ``in-sample`` (the anomaly limits), ``arbitrary-codes`` (the codes), ``not-identification`` (the trilinear
share).  A caveat travels as ``{"id", "text"}`` in ``var_info[name]["caveats"]``; the notes beside a CSV are rows ``{"subject", "text", "anchor"}``.  An older FluoViz ignores both.
No text cites unpublished work."""
from __future__ import annotations

ANCHOR = {"in-sample": "outliers", "arbitrary-codes": "shares", "not-identification": "fit"}
RATE = {"99": "1-in-100", "95": "1-in-20"}
FEW = 30                     # fewer held-out samples than this: the limit itself is rough

CODES = ("A code is one coordinate of this network's description; its sign, order and meaning can change when the network is trained again. Distances and neighbours in code space "
         "are what carry over.")
TRILINEAR = ("A high index says the image is close to one emission profile times one excitation profile. Two overlapping fluorophores, or two with the same excitation spectrum, also "
             "score high (two peaks 20 nm apart: 0.97; same excitation: 1.00), so it does not show that a component is one compound.")


def limit_text(limits: dict, level: str = "99", mode: str = "holdout") -> str:
    """The sentence of review M36 for the anomaly flags of the training samples: ``limits`` as ``kinds.stats.error_limits`` gives them (``n``, ``source``), ``level`` 95 / 99,
    ``mode`` the validation of the network (holdout | kfold)."""
    rate = RATE.get(str(level), f"{100 - int(level)}-in-100" if str(level).isdigit() else "nominal")
    n, source = int(limits.get("n") or 0), limits.get("source", "held-out")
    if source == "held-out":
        where = f"the limit comes from {n} held-out sample{'s' if n != 1 else ''}, so its {rate} rate is approximate"
    elif source == "training":
        where = f"the limit comes from the errors of the {n} training samples, doubled (too few were held out), so its {rate} rate is only a rough guide"
    else:
        where = "no limit could be set (too few samples)"
    text = (f"Training samples are judged with errors the network was fitted to, so they are flagged less often than new samples; {where}. "
            "A flag is a reason to look, not a contamination test.")
    extra = []
    if mode == "kfold":
        extra.append("With k-fold validation the final network was trained on every sample, so every sample here is judged with its own training error.")
    if source == "held-out" and 0 < n < FEW:
        extra.append(f"With only {n} held-out samples the limit itself is rough.")
    return " ".join([text] + extra)


def stability_words(scans: dict | None) -> str:
    """The verdict of a saved stability scan when it says that the codes are not (fully) reproducible, else ''."""
    v = str(((scans or {}).get("stability") or {}).get("verdict") or "")
    return v if v.startswith("The codes are NOT reproducible") or v.startswith("The codes are only partly reproducible") else ""


def code_text(scans: dict | None = None) -> str:
    w = stability_words(scans)
    return CODES + (f" {w}" if w else "")


def _c(cid: str, text: str) -> dict:
    return {"id": cid, "text": text}


def is_code(name: str, code_names) -> bool:
    return name in code_names or (name.endswith("_sd") and name[:-3] in code_names)


def variable_caveats(var_names, code_names, limits: dict, level: str, mode: str, scans: dict | None = None) -> dict[str, list[dict]]:
    """``{variable: [caveat]}``: the codes (and their SDs) are arbitrary coordinates; ``flag`` and ``status`` are judged against limits partly in-sample."""
    out: dict[str, list[dict]] = {}
    lt, ct = limit_text(limits, level, mode), code_text(scans)
    for nm in var_names:
        if is_code(nm, code_names):
            out[nm] = [_c("arbitrary-codes", ct)]
        elif nm in ("flag", "status"):
            out[nm] = [_c("in-sample", lt)]
    return out


def attach(var_info: dict, code_names, limits: dict, level: str, mode: str, scans: dict | None = None) -> None:
    """Set the caveats of the variables of a result (in place; called again when a stability scan is kept in the result)."""
    for nm, cs in variable_caveats(list(var_info), code_names, limits, level, mode, scans).items():
        keep = [c for c in (var_info[nm].get("caveats") or []) if not (isinstance(c, dict) and c.get("id") in ("arbitrary-codes", "in-sample"))]
        var_info[nm]["caveats"] = keep + cs


def codes_notes(r) -> list[dict]:
    """The notes beside the codes CSV of a result."""
    pl = r.payload
    rec = pl.get("recon") or {}
    names = [c for c in (pl.get("code_names") or []) if not str(c).endswith("_sd")]
    limits = ((pl.get("frozen") or {}).get("reference") or {}).get("limits") or {}
    rows = []
    if names:
        rows.append({"subject": ", ".join(names), "text": code_text(pl.get("scans")), "anchor": ANCHOR["arbitrary-codes"]})
    if limits:
        rows.append({"subject": "flag, status", "text": limit_text(limits, str(rec.get("limit_level", "99")), (pl.get("split") or {}).get("mode", "holdout")),
                     "anchor": ANCHOR["in-sample"]})
    return rows

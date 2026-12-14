"""What the outputs of a map cannot say (review warnings M14, M36, M37), with the numbers of the result.

The identifiers are those of FluoViz's registry (``fluoviz.core.caveats``): ``in-sample`` (the anomaly limit), ``circular-groups`` (the groups of units), ``not-identification`` (the
trilinear share of a prototype).  A caveat travels as ``{"id", "text"}`` in ``var_info[name]["caveats"]``; the notes beside a CSV are rows ``{"subject", "text", "anchor"}``.  An older
FluoViz ignores both.  No text cites unpublished work."""
from __future__ import annotations

ANCHOR = {"in-sample": "outliers", "circular-groups": "circular", "not-identification": "fit"}
RATE = {"99": "1-in-100", "95": "1-in-20"}
FEW = 30                     # fewer held-out samples than this: the limit itself is rough

GROUPS = ("Groups split the map's prototypes into at least two parts even when the data have no groups; their profiles and z-maps show how they were cut. Agreement with independent "
          "metadata (table below) is the evidence that they mean something.")
GROUPS_EXPORT = ("Groups split the map's prototypes into at least two parts even when the data have no groups; their profiles and z-maps (Groups tab) show how they were cut. "
                 "Agreement with independent metadata is the evidence that they mean something.")
TRILINEAR = ("A high index says the image is close to one emission profile times one excitation profile. Two overlapping fluorophores, or two with the same excitation spectrum, also "
             "score high (two peaks 20 nm apart: 0.97; same excitation: 1.00), so it does not show that a component is one compound.")
TRILINEAR_PLANE = "index:trilinear_share"


def limit_text(limits: dict, level: str = "99") -> str:
    """The sentence of review M36 for the flags of the training samples: ``limits`` as ``kinds.stats.distance_limits`` gives them (``n``, ``source``), ``level`` 95 / 99.  The held-out
    distances come from the k-fold validation: the final map was trained on every sample, so every training sample is judged with its own training distance."""
    rate = RATE.get(str(level), "nominal")
    n, source = int(limits.get("n") or 0), limits.get("source", "held-out")
    if source == "held-out":
        where = f"the limit comes from {n} held-out sample{'s' if n != 1 else ''}, so its {rate} rate is approximate"
    elif source == "training":
        where = f"the limit comes from the distances of the {n} training samples, doubled (too few were held out), so its {rate} rate is only a rough guide"
    else:
        where = "no limit could be set (too few samples)"
    text = (f"Training samples are judged with distances the map was fitted to, so they are flagged less often than new samples; {where}. "
            "A flag is a reason to look, not a contamination test.")
    extra = ["The held-out distances come from the k-fold validation; the final map was trained on every sample, so every sample here is judged with its own training distance."]
    if source == "held-out" and 0 < n < FEW:
        extra.append(f"With only {n} held-out samples the limit itself is rough.")
    return " ".join([text] + extra)


def _c(cid: str, text: str) -> dict:
    return {"id": cid, "text": text}


def attach(var_info: dict, limits: dict, level: str, k: int) -> None:
    """Set the caveats of the variables of a map (in place; called again when the units are grouped again): ``flag`` / ``status`` (M36) and ``som_cluster`` (M37, two groups or more)."""
    lt = limit_text(limits, level)
    for nm, info in var_info.items():
        keep = [c for c in (info.get("caveats") or []) if not (isinstance(c, dict) and c.get("id") in ("in-sample", "circular-groups"))]
        if nm in ("flag", "status"):
            info["caveats"] = keep + [_c("in-sample", lt)]
        elif nm == "som_cluster":
            info["caveats"] = keep + ([_c("circular-groups", GROUPS_EXPORT)] if int(k) >= 2 else [])


def export_notes(pl: dict, what: str) -> list[dict]:
    """The notes beside a CSV of a map (``what``: positions, planes, clusters, history)."""
    rows = []
    k = int((pl.get("clusters") or {}).get("k") or 0)
    if what in ("positions", "clusters") and k >= 2:
        rows.append({"subject": "group", "text": GROUPS_EXPORT, "anchor": ANCHOR["circular-groups"]})
    if what == "positions" and pl.get("limit_caveat"):
        rows.append({"subject": "status", "text": pl["limit_caveat"], "anchor": ANCHOR["in-sample"]})
    if what == "planes" and TRILINEAR_PLANE in (pl.get("planes") or {}):
        rows.append({"subject": TRILINEAR_PLANE, "text": TRILINEAR, "anchor": ANCHOR["not-identification"]})
    return rows

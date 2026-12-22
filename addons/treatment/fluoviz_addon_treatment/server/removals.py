"""Removals across a step: the pairs, the table, what the peaks are made of, the differences between read-outs."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from ..core import removal as R
from .caveats import note, resolved
from .common import REMOVALS, bad, choice, get_result, natural, number, readout_keys, slug, text
from .data import Data, few

COVER_LO = 0.8                      # the components explain less than this part of the signal of a feature: said in words


def parse(p, body: dict) -> dict:
    if not isinstance(body, dict):
        bad("The request must be an object.")
    req = {"step": text(body, "step", "the variable that tells the samples before the step from those after it"), "before": text(body, "before", "the value of the samples before the step"),
           "after": text(body, "after", "the value of the samples after the step"), "pair": text(body, "pair", "the variable that says which samples belong together"),
           "readouts": readout_keys(body), "model": text(body, "model", "a PARAFAC model", required=False), "interval": choice(body, "interval", ("t", "bootstrap"), "t"),
           "min_share": number(body.get("min_share", 0.8), "The share that counts as one component", 0.5, 1.0), "title": text(body, "title", "a title", required=False)}
    if req["before"] == req["after"]:
        bad("The values before and after the step must differ.")
    if req["pair"] == req["step"]:
        bad("The pairs need a variable of their own (a date, a campaign, a plant): the step variable cannot also say which samples belong together.")
    st = body.get("stands_for") or {}
    if not isinstance(st, dict) or not all(isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) and v >= 1 for k, v in st.items()):
        bad("'stands_for' must give a component number (1, 2 ...) for a read-out.")
    req["stands_for"] = {k: v for k, v in st.items() if k in req["readouts"]}
    rep = body.get("replace")
    if rep is not None:
        get_result(p, rep, REMOVALS)
    req["replace"] = rep
    return req


def pairs(d: Data, req: dict) -> dict:
    """The pairs, the samples left without a partner, and the pairs with more than one sample on a side (their signals are averaged)."""
    step, pair = d.levels(req["step"]), d.levels(req["pair"])
    side: dict = {}
    seen = {"before": 0, "after": 0}
    nopair = []
    for i, (s, q) in enumerate(zip(step, pair)):
        which = "before" if s == req["before"] else "after" if s == req["after"] else None
        if which is None:
            continue
        seen[which] += 1
        if q is None:
            nopair.append(d.ids[i])
            continue
        side.setdefault(q, {"before": [], "after": []})[which].append(i)
    for w in ("before", "after"):
        if not seen[w]:
            bad(f"No included sample has the value '{req[w]}' in the variable of the step.")
    full = sorted((q for q, v in side.items() if v["before"] and v["after"]), key=natural)
    if not full:
        bad("No pair is complete: no value of the pairing variable has a sample before and a sample after the step.")
    alone = [d.ids[i] for q, v in side.items() if q not in full for i in v["before"] + v["after"]]
    return {"names": full, "before": [side[q]["before"] for q in full], "after": [side[q]["after"] for q in full], "alone": alone + nopair,
            "averaged": sum(len(side[q]["before"]) > 1 or len(side[q]["after"]) > 1 for q in full)}


def _mean(v: np.ndarray, groups: list) -> np.ndarray:
    """The mean over the samples of every group; NaN when one is missing."""
    return np.array([np.asarray(v[g], float).mean(axis=0) for g in groups])


def run(p, req: dict, progress=None) -> tuple:
    """``(payload, variables, var_info, after ids, summary)``."""
    with p.lock:
        d = Data(p, req["model"])
        P = pairs(d, req)
        cols = [d.column(k) for k in req["readouts"]]
        inside = [d.inside(c) for c in cols]
        step_label, pair_label = d.label(req["step"]), d.label(req["pair"])
    nb, na = P["before"], P["after"]
    B = np.column_stack([_mean(c.values, nb) for c in cols])
    A = np.column_stack([_mean(c.values, na) for c in cols])
    eta = np.column_stack([R.removal(B[:, j], A[:, j]) for j in range(len(cols))])
    rows, caveats = [], []
    for j, c in enumerate(cols):
        s = R.mean_interval(eta[:, j], method=req["interval"])
        rows.append({**c.public(), "slug": slug(c.label), "summary": s, "typical": R.ratio_interval(B[:, j], A[:, j]), "n_missing": int((~np.isfinite(eta[:, j])).sum()),
                     "n_negative": int((eta[:, j] < 0).sum())})
    sel = None
    if d.comp is not None:
        sel = _selectivity(d, cols, inside, nb, na, B, eta, req)
    contrasts = _contrasts(cols, eta, sel)
    # ---- what the numbers cannot say
    feats = [c for c in cols if c.readout is not None]
    if feats:
        caveats.append(note("removal-weighted-mean"))
        if len(feats) > 1:
            rev = [c for c in contrasts if c.get("reversed")]
            t = None
            if rev:
                t = note("removal-contrast")["text"] + " Here it has the opposite sign for " + "; ".join(f"{c['label']} ({c['components']})" for c in rev[:3]) + (f" and {len(rev) - 3} more" if len(rev) > 3 else "") + "."
            caveats.append(note("removal-contrast", t))
        if d.comp is None:
            caveats.append({"id": "removal-weighted-mean", "subject": "Selectivity", "text": "No PARAFAC model was chosen, so this table cannot say what each peak or region is made of."})
    caveats.append(note("removal-pairs"))
    if sel:
        caveats += [note("selectivity-model"), note("share-convention", "Shares are shares of the fluorescence signal in a peak or region. Components differ in fluorescence efficiency, so they say nothing about the "
                                                                        "composition of the organic matter.")]
    for c in cols:
        for n in c.notes:
            if n["id"] not in ("peak-name", "component-size"):
                caveats.append({**n, "subject": c.label})
    if any(n["id"] == "spectral-shift" for c in cols for n in c.notes) or sel:
        caveats = [c for c in caveats if c["id"] != "spectral-shift"]
        caveats.append(note("spectral-shift", "PARAFAC gives a component one spectrum before and after the step. If the step shifts it, the removals of the components are biased."))
    payload = {"step": {"key": req["step"], "label": step_label, "before": req["before"], "after": req["after"]}, "pair": {"key": req["pair"], "label": pair_label},
               "pairs": [{"name": q, "before": [d.ids[i] for i in b], "after": [d.ids[i] for i in a]} for q, b, a in zip(P["names"], nb, na)], "alone": P["alone"], "averaged": P["averaged"],
               "readouts": rows, "before": B, "after": A, "removal": eta, "selectivity": sel, "contrasts": contrasts, "interval": req["interval"], "min_share": req["min_share"],
               "caveats": resolved(caveats)}
    # ---- variables: the removal of a pair on its samples after the step
    where = [(k, i) for k, g in enumerate(na) for i in g]
    variables, info = {}, {}
    for j, c in enumerate(cols):
        name = f"removal_{rows[j]['slug']}"
        while name in variables:
            name += "_2"
        variables[name] = np.array([eta[k, j] for k, _ in where], float)
        cav = [note("removal-weighted-mean")] if c.readout is not None else [note("spectral-shift")] if c.component is not None else []
        info[name] = {"kind": "numeric", "label": f"Removal of {c.label}", "units": "fraction", "caveats": cav,
                      "description": f"1 − after / before for {c.label}{f' ({c.where})' if c.where else ''}, between '{req['before']}' and '{req['after']}' of {step_label}, paired by {pair_label}. It is given to the samples after the step."}
    summary = {"n_pairs": len(P["names"]), "n_readouts": len(cols), "step": f"{req['before']} → {req['after']}", "caveats": [{k: c[k] for k in ("id", "text")} for c in payload["caveats"] if not c["subject"]]}
    return payload, variables, info, [d.ids[i] for _, i in where], summary, d.sig


def _selectivity(d: Data, cols, inside, nb, na, B, eta, req) -> dict:
    F = d.amounts.shape[1]
    cb, ca = _mean(d.amounts, nb), _mean(d.amounts, na)
    ceta = np.column_stack([R.removal(cb[:, k], ca[:, k]) for k in range(F)])
    out = {"model": {"id": d.comp.rid, "title": d.comp.title, "components": d.comp.peaks(), "stale": bool(d.comp.stale)}, "component_removal": ceta,
           "component_summary": [R.mean_interval(ceta[:, k], method=req["interval"]) for k in range(F)], "features": []}
    lost = [q for q in range(len(nb)) if not np.isfinite(ceta[q]).any()]
    out["n_without_scores"] = len(lost)
    for j, (c, s) in enumerate(zip(cols, inside)):
        if s is None:
            continue
        sb, sa = _mean(s, nb), _mean(s, na)
        wb, wa = R.shares(sb), R.shares(sa)
        ok = np.isfinite(wb).all(axis=1)
        med = np.median(wb[ok], axis=0) if ok.any() else np.full(F, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            cover = np.where(B[:, j] > 0, sb.sum(axis=1) / B[:, j], np.nan)
        main = int(np.nanargmax(med)) if ok.any() else None
        stands = req["stands_for"].get(c.key)
        if stands is not None and stands > F:
            bad(f"{c.label} cannot stand for component C{stands}: the model has {F}.")
        exp = R.expected_removal(wb, ceta)
        cv = cover[np.isfinite(cover)]
        out["features"].append({"key": c.key, "label": c.label, "column": j, "before": wb, "after": wa, "median": med, "lo": wb[ok].min(axis=0) if ok.any() else med, "hi": wb[ok].max(axis=0) if ok.any() else med,
                                "main": main, "stands_for": main if stands is None else stands - 1, "main_share": None if main is None else float(med[main]), "mixed": bool(main is not None and med[main] < req["min_share"]),
                                "coverage": float(np.median(cv)) if cv.size else None, "poorly_described": bool(cv.size and not COVER_LO <= np.median(cv) <= 2 - COVER_LO), "expected": exp,
                                "expected_mean": R.mean_interval(exp)["mean"], "main_removal": None if main is None else out["component_summary"][main]["mean"], "linear": c.readout.linear})
    return out


def _contrasts(cols, eta, sel) -> list[dict]:
    feats = {f["column"]: f for f in (sel or {}).get("features", [])}
    out = []
    for i, j in combinations(range(len(cols)), 2):
        diff = eta[:, i] - eta[:, j]
        s = R.mean_interval(diff)
        e = {"i": i, "j": j, "label": f"{cols[i].label} − {cols[j].label}", "n": s["n"], "mean": s["mean"], "lo": s["lo"], "hi": s["hi"], "p": R.paired_test(diff), "alpha": None, "pairs_factor": None,
             "components": "", "component_mean": None, "component_lo": None, "component_hi": None, "same_component": False, "reversed": False, "kind": "other"}
        if i in feats and j in feats:
            e["kind"] = "features"
            w = R.contrast_weights(feats[i]["median"], feats[j]["median"], feats[i]["stands_for"], feats[j]["stands_for"])
            if w["a"] is not None:
                e["same_component"] = w["a"] == w["b"]
                if w["alpha"] is not None:
                    c = sel["component_removal"][:, w["a"]] - sel["component_removal"][:, w["b"]]
                    m = R.mean_interval(c)
                    e.update(alpha=w["alpha"], pairs_factor=w["pairs_factor"], components=f"C{w['a'] + 1} − C{w['b'] + 1}", component_mean=m["mean"], component_lo=m["lo"], component_hi=m["hi"],
                             reversed=bool(np.isfinite(m["mean"]) and np.isfinite(s["mean"]) and m["mean"] * s["mean"] < 0))
        out.append(e)
    for e, q in zip(out, R.holm([e["p"] for e in out])):
        e["p_holm"] = float(q)
    return out


def table(pl: dict, what: str) -> tuple:
    """``(header, rows)`` of a download."""
    R_ = pl["readouts"]
    eta, B, A = (np.asarray(pl[k], float) for k in ("removal", "before", "after"))
    names = [q["name"] for q in pl["pairs"]]
    if what == "pairs":
        return (["pair", "samples_before", "samples_after", "readout", "signal_before", "signal_after", "removal"],
                [[q["name"], " + ".join(q["before"]), " + ".join(q["after"]), r["label"], float(B[k, j]), float(A[k, j]), float(eta[k, j])] for k, q in enumerate(pl["pairs"]) for j, r in enumerate(R_)])
    if what == "summary":
        return (["readout", "pairs", "mean_removal", "low_95", "high_95", "median_removal", "typical_removal_log_ratio", "typical_low_95", "typical_high_95", "pairs_with_negative_removal", "main_component",
                 "share_of_main_component", "signal_described_by_the_model", "removal_expected_from_components"],
                [[r["label"], r["summary"]["n"], r["summary"]["mean"], r["summary"]["lo"], r["summary"]["hi"], r["summary"]["median"], r["typical"]["value"], r["typical"]["lo"], r["typical"]["hi"], r["n_negative"]]
                 + _feature_cells(pl, j) for j, r in enumerate(R_)])
    if what == "contrasts":
        return (["difference", "pairs", "mean", "low_95", "high_95", "p", "p_holm", "components", "damping", "component_difference", "component_low_95", "component_high_95", "opposite_sign"],
                [[c["label"], c["n"], c["mean"], c["lo"], c["hi"], c["p"], c["p_holm"], c["components"], _n(c["alpha"]), _n(c["component_mean"]), _n(c["component_lo"]), _n(c["component_hi"]),
                  ("yes" if c["reversed"] else "no") if c["alpha"] is not None else ""] for c in pl["contrasts"]])
    if what == "shares":
        if not pl["selectivity"]:
            bad("This table was made without a PARAFAC model, so it has no shares.")
        rows = []
        for f in pl["selectivity"]["features"]:
            for side in ("before", "after"):
                W = np.asarray(f[side], float)
                rows += [[f["label"], q, side] + [float(x) for x in W[k]] for k, q in enumerate(names)]
        return ["readout", "pair", "side"] + [f"share_of_signal_{c['name']}" for c in pl["selectivity"]["model"]["components"]], rows
    bad("'what' must be pairs, summary, contrasts or shares.")


def _n(v):
    return float("nan") if v is None else v


def _feature_cells(pl: dict, j: int) -> list:
    f = next((f for f in (pl["selectivity"] or {}).get("features", []) if f["column"] == j), None)
    if f is None or f["main"] is None:
        return ["", float("nan"), float("nan"), float("nan")]
    return [f"C{f['main'] + 1}", f["main_share"], _n(f["coverage"]), f["expected_mean"]]


def alone_text(pl: dict) -> str:
    return few(pl["alone"])

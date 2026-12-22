"""Dose series: the bottles, the curve of every read-out, the dose for a removal, the apparent isotherm."""
from __future__ import annotations

import numpy as np

from ..core import dose as D
from ..core import isotherm as I
from .caveats import note, resolved
from .common import DOSES, bad, choice, flag, get_result, natural, number, readout_keys, slug, text
from .data import Data

MAX_SERIES = 8
WIDE = 3.0                          # the interval of the exponent spans more than this factor: not identified
IN_RANGE = (0.2, 0.9)
MIN_IN_RANGE = 4


def parse(p, body: dict) -> dict:
    if not isinstance(body, dict):
        bad("The request must be an object.")
    req = {"dose": text(body, "dose", "the variable with the carbon dose"), "reference": None, "series": text(body, "series", "the variable that separates the series", required=False),
           "readouts": readout_keys(body), "model": text(body, "model", "a PARAFAC model", required=False), "error": choice(body, "error", D.ERRORS, "relative"), "floor": choice(body, "floor", D.FLOORS, "free"),
           "removal": number(body.get("removal", 0.5), "The removal", 0.01, 0.99), "at": None if body.get("at") is None else number(body["at"], "The dose", 1e-9, 1e9), "isotherm": flag(body, "isotherm"),
           "dilutions": flag(body, "dilutions"), "unit": (text(body, "unit", "the unit of the dose", required=False) or "mg/L")[:30], "title": text(body, "title", "a title", required=False)}
    ref = body.get("reference")
    if ref is not None:
        if not isinstance(ref, dict):
            bad("The reference must be a variable and its value.")
        req["reference"] = {"key": text(ref, "key", "the variable that marks the bottles without carbon"), "level": text(ref, "level", "the value of the bottles without carbon")}
    if req["series"] and req["series"] == req["dose"]:
        bad("The dose cannot also separate the series.")
    if req["dilutions"] and not req["series"]:
        bad("To compare dilutions, choose the variable that separates them.")
    rep = body.get("replace")
    if rep is not None:
        get_result(p, rep, DOSES)
    req["replace"] = rep
    return req


def bottles(d: Data, req: dict) -> list[dict]:
    """The series: ``{"name", "index", "dose"}``.  A bottle without carbon that has no value in the series variable is the reference of every series."""
    dose = d.numbers(req["dose"], "The dose")
    if req["reference"]:
        ref = np.array([v == req["reference"]["level"] for v in d.levels(req["reference"]["key"])])
        if not ref.any():
            bad(f"No included sample has the value '{req['reference']['level']}' in the variable of the bottles without carbon.")
        dose = np.where(ref, 0.0, dose)
    if (dose < 0).any():
        bad("A dose is below zero. Check the variable of the dose.")
    if not (dose > 0).any():
        bad("No included sample has a dose above zero in this variable.")
    has = np.isfinite(dose)
    if not req["series"]:
        i = np.flatnonzero(has)
        return [{"name": "", "index": i, "dose": dose[i], "shared": 0}]
    lev = d.levels(req["series"])
    common = [i for i in np.flatnonzero(has) if lev[i] is None and dose[i] == 0]
    names = sorted({lev[i] for i in np.flatnonzero(has & (dose > 0)) if lev[i] is not None}, key=natural)
    if not names:
        bad("No sample with a dose has a value in the variable that separates the series.")
    if len(names) > MAX_SERIES:
        bad(f"The variable that separates the series has {len(names)} values among the bottles; at most {MAX_SERIES} series are drawn. Choose another variable.")
    out = []
    for n in names:
        i = np.array([k for k in np.flatnonzero(has) if lev[k] == n] + common)
        out.append({"name": n, "index": i, "dose": dose[i], "shared": len(common)})
    return out


def run(p, req: dict, progress=None) -> tuple:
    with p.lock:
        d = Data(p, req["model"])
        S = bottles(d, req)
        cols = [d.column(k) for k in req["readouts"]]
        labels = {"dose": d.label(req["dose"]), "series": d.label(req["series"]) if req["series"] else ""}
        dil_on = bool((p.state["corrections"].get("dilution") or {}).get("enabled"))
    out_series, var = [], {c.key: np.full(len(d.ids), np.nan) for c in cols}
    total = len(S) * len(cols)
    for a, s in enumerate(S):
        item = {"name": s["name"], "ids": [d.ids[i] for i in s["index"]], "dose": s["dose"], "n_zero": int((s["dose"] == 0).sum()), "n_shared": s["shared"], "readouts": []}
        for b, c in enumerate(cols):
            if progress:
                progress((a * len(cols) + b) / total, f"{c.label}{' · ' + s['name'] if s['name'] else ''}")
            r = one(s["dose"], c.values[s["index"]], req, c)
            item["readouts"].append(r)
            if r["fraction"] is not None:
                own = np.array([len(S) == 1 or s["shared"] == 0 or k < len(s["index"]) - s["shared"] for k in range(len(s["index"]))])
                var[c.key][s["index"][own]] = r["fraction"][own]
        out_series.append(item)
    dil = _dilutions(S, cols, req, dil_on) if req["dilutions"] else None
    cav = [note("surrogate-dose")]
    if any(c.readout is not None for c in cols):
        cav.append(note("removal-weighted-mean"))
    if any(c.component is not None for c in cols):
        cav.append(note("spectral-shift", "PARAFAC gives a component one spectrum at every dose. If the carbon changes it, what remains of the components is biased."))
    if req["isotherm"]:
        cav += [note("iso-apparent"), note("iso-dilution"), note("iso-k-units"), note("iso-both-axes")]
    for c in cols:
        cav += [{**n, "subject": c.label} for n in c.notes if n["id"] not in ("peak-name", "component-size", "spectral-shift")]
    payload = {"dose": {"key": req["dose"], "label": labels["dose"], "unit": req["unit"]}, "series_by": {"key": req["series"], "label": labels["series"]}, "columns": [{**c.public(), "slug": slug(c.label)} for c in cols],
               "series": out_series, "removal": req["removal"], "at": req["at"], "error": req["error"], "floor": req["floor"], "isotherm": req["isotherm"], "dilutions": dil, "caveats": resolved(cav)}
    keep = np.flatnonzero(np.any([np.isfinite(v) for v in var.values()], axis=0))
    variables, info = {}, {}
    for c in cols:
        name = f"remaining_{slug(c.label)}"
        while name in variables:
            name += "_2"
        variables[name] = var[c.key][keep]
        info[name] = {"kind": "numeric", "label": f"Fraction of {c.label} remaining", "units": "fraction", "caveats": [note("surrogate-dose")] + ([note("removal-weighted-mean")] if c.readout is not None else []),
                      "description": f"Signal of {c.label}{f' ({c.where})' if c.where else ''} divided by the fitted signal without carbon, for the bottles of the dose series ({labels['dose']})."}
    summary = {"n_series": len(S), "n_bottles": int(sum(len(s["index"]) - s["shared"] for s in S) + S[0]["shared"]), "n_readouts": len(cols), "removal": req["removal"], "isotherm": req["isotherm"],
               "caveats": [{k: c[k] for k in ("id", "text")} for c in payload["caveats"] if not c["subject"]]}
    return payload, variables, info, [d.ids[i] for i in keep], summary, d.sig


def one(dose: np.ndarray, y: np.ndarray, req: dict, c) -> dict:
    """One read-out of one series."""
    y = np.asarray(y, float)
    use = D.usable(dose, y, req["error"])
    zero = dose == 0
    out = {"key": c.key, "label": c.label, "signal": y, "used": use, "fraction": None, "fit": None, "band": None, "target": None, "at": None, "iso": None, "flags": [], "problem": "", "n_left_out": int((~use).sum())}
    if not zero.any():
        out["flags"].append(note("dose-no-zero"))
    try:
        f = D.fit_dose(dose, y, req["error"], req["floor"])
    except D.DoseError as exc:
        out["problem"] = str(exc)
        if (zero & use).any() and y[zero & use].mean() > 0:
            out["fraction"] = y / y[zero & use].mean()
        out["flags"] = resolved(out["flags"])
        return out
    out["fraction"] = y / f.s0
    dp = f.dose[f.dose > 0]
    grid = np.unique(np.r_[np.linspace(0, dp.max(), 24), np.geomspace(dp.min() / 2, dp.max(), 18)])
    out["band"] = f.remaining_at(grid)
    out["target"] = f.dose_for(req["removal"])
    out["fit"] = {"s0": f.s0, "d50": f.d50, "h": f.h, "floor": f.f, "sigma": f.sigma, "nu": f.nu, "p_flat": f.p_flat, "rmse_fraction": float(np.sqrt(np.mean((f.y / f.s0 - f.phi(f.dose)) ** 2)))}
    if req["at"] is not None:
        r = f.remaining_at([req["at"]])
        out["at"] = {"dose": req["at"], "removal": float(1 - r["value"][0]), "lo": float(1 - r["hi"][0]), "hi": float(1 - r["lo"][0]), "beyond": bool(req["at"] > dp.max())}
    flat = f.p_flat > 0.05
    if flat:
        out["flags"].append(note("dose-no-effect"))
    elif out["target"]["beyond"]:
        t = out["target"]
        txt = None
        if t["value"] is None:
            txt = f"The fitted curve never removes {100 * req['removal']:.0f} %" + (", and no curve that agrees with the bottles does." if t["excluded"] else "; the data only say that it takes more than the lower limit of the interval.")
        out["flags"].append(note("dose-extrapolated", txt))
    if req["isotherm"]:
        out["iso"] = _iso(dose, y, f, req, out["flags"], flat)
    out["flags"] = resolved(out["flags"])
    return out


def _iso(dose, y, f, req, flags: list, flat: bool) -> dict | None:
    try:
        a = I.fit_isotherm(dose, y, req["error"])
    except D.DoseError as exc:
        return {"problem": str(exc)}
    dp = np.unique(f.dose[f.dose > 0])
    rem = 1 - f.phi(dp)
    ll = I.loglog(dose, y, a.s0)
    zero = (dose == 0) & D.usable(dose, y, req["error"])
    out = {"problem": "", "s0": a.s0, "m": a.m, "m_lo": a.m_lo, "m_hi": a.m_hi, "K": a.K, "kappa": a.kappa, "sigma": a.sigma, "nu": a.nu, "doses": [float(dp.min()), float(dp.max())],
           "removals": [float(rem.min()), float(rem.max())], "loglog": ll, "bias": None if flat else I.usual_slope_bias(a, dose[D.usable(dose, y, req["error"])]), "with_floor": None, "p_floor": None}
    g = np.geomspace(dp.min(), dp.max(), 40)
    s = a.s0 * a.phi(g)
    out["line"] = {"dose": g, "signal": s, "loading": (a.s0 - s) / g, "fraction": a.phi(g)}
    fl = None
    try:
        b = I.fit_isotherm(dose, y, req["error"], floor=True)
        fl = I.floor_test(a, b)
        out["with_floor"] = {"m": b.m, "m_lo": b.m_lo, "m_hi": b.m_hi, "floor": b.f, "kappa": b.kappa}
        out["p_floor"] = fl
    except D.DoseError:
        pass
    has_floor = fl is not None and fl < 0.05 and out["with_floor"]["floor"] > 0.01
    if has_floor:
        flags.append(note("iso-not-adsorbed", f"Part of the signal, about {100 * out['with_floor']['floor']:.0f} %, does not go away at any dose. The exponent without that part ({a.m:.2f}) has no meaning: it grows without "
                                              f"limit near the part that stays."))
    inside = int(((rem >= IN_RANGE[0]) & (rem <= IN_RANGE[1])).sum())
    lo, hi = a.m_lo, a.m_hi
    if lo is None or hi is None or hi / lo > WIDE or inside < MIN_IN_RANGE:
        flags.append(note("iso-range", f"The removals of this series ({100 * rem.min():.0f} to {100 * rem.max():.0f} %) do not fix the exponent well: "
                                       + ("the interval of 1/n is open. " if lo is None or hi is None else f"the interval of 1/n is {lo:.2f} to {hi:.2f}. ")
                                       + f"{inside} of the {dp.size} doses remove between 20 and 90 %; {MIN_IN_RANGE} or more are needed."))
    if a.m > 1:
        flags.append(note("iso-exponent"))
    if ll and ll["slope"] is not None and ll["slope"] < 0:
        flags.append(note("iso-negative"))
    out["has_floor"] = bool(has_floor)
    if not zero.any():
        out["bias"] = None
    return out


def _dilutions(S, cols, req, dil_on: bool) -> dict:
    out = {"readouts": [], "problem": "", "warning": ""}
    if len(S) < 2:
        out["problem"] = "Only one series was found: a comparison needs two dilutions or more."
        return out
    if dil_on:
        out["warning"] = ("The dilution correction is switched on: peaks, regions and components are multiplied back to the undiluted water, so their signals are not those in the bottles. Switch it off on the "
                          "Corrections page for this comparison.")
    for c in cols:
        try:
            r = I.compare_dilutions([(s["dose"], c.values[s["index"]]) for s in S], req["error"])
            out["readouts"].append({"label": c.label, **r, "problem": ""})
        except D.DoseError as exc:
            out["readouts"].append({"label": c.label, "problem": str(exc)})
    return out


def table(pl: dict, what: str) -> tuple:
    nan = float("nan")
    n = lambda v: nan if v is None else float(v)                                             # noqa: E731
    each = [(s, r) for s in pl["series"] for r in s["readouts"]]
    unit = pl["dose"]["unit"]
    if what == "bottles":
        return (["series", "sample", f"dose_{unit}", "readout", "signal", "fraction_remaining", "used_in_the_fit"],
                [[s["name"], i, float(s["dose"][k]), r["label"], float(r["signal"][k]), n(None if r["fraction"] is None else r["fraction"][k]), "yes" if r["used"][k] else "no"]
                 for s, r in each for k, i in enumerate(s["ids"])])
    if what == "curves":
        return (["series", "readout", f"dose_{unit}", "fraction_remaining", "low_95", "high_95"],
                [[s["name"], r["label"]] + [float(r["band"][q][k]) for q in ("dose", "value", "lo", "hi")] for s, r in each if r["band"] for k in range(len(r["band"]["dose"]))])
    if what == "doses":
        rows = []
        for s, r in each:
            t, f, a = r["target"] or {}, r["fit"] or {}, r["at"] or {}
            rows.append([s["name"], r["label"], pl["removal"], n(t.get("value")), n(t.get("lo")), n(t.get("hi")), "" if not t else "yes" if t["beyond"] else "no", n(a.get("dose")), n(a.get("removal")), n(a.get("lo")),
                         n(a.get("hi")), n(f.get("s0")), n(f.get("d50")), n(f.get("h")), n(f.get("floor")), n(f.get("sigma")), r["problem"]])
        return (["series", "readout", "removal", f"dose_{unit}", "dose_low_95", "dose_high_95", "beyond_the_doses_tried", "stated_dose", "removal_at_stated_dose", "removal_low_95", "removal_high_95", "signal_without_carbon",
                 "D50", "steepness", "fraction_that_stays", "scatter", "problem"], rows)
    if what == "isotherms":
        if not pl["isotherm"]:
            bad("This dose series was computed without the apparent isotherm.")
        rows = []
        for s, r in each:
            i = r["iso"]
            if not i or i["problem"]:
                continue
            w, ll = i["with_floor"] or {}, i["loglog"] or {}
            rows.append([s["name"], r["label"], n(i["s0"]), *i["doses"], *i["removals"], n(i["m"]), n(i["m_lo"]), n(i["m_hi"]), n(i["K"]), n(i["kappa"]), n(w.get("floor")), n(w.get("m")), n(i["p_floor"]), n(ll.get("slope")),
                         n(ll.get("r2")), n(ll.get("n"))])
        return (["series", "readout", "apparent_S0", "dose_from", "dose_to", "removal_from", "removal_to", "apparent_exponent_1_over_n", "low_95", "high_95", "apparent_K_in_units_of_the_readout", "loading_fraction_at_S0",
                 "fraction_not_adsorbed", "exponent_with_that_fraction", "p_fraction_not_adsorbed", "usual_line_slope", "usual_line_r2", "usual_line_points"], rows)
    bad("'what' must be bottles, curves, doses or isotherms.")


def flag_rows(pl: dict) -> list[dict]:
    """The notes of single read-outs, for the exports."""
    return [{"subject": " · ".join(x for x in (s["name"], r["label"]) if x), "text": f["text"], "anchor": f.get("anchor")} for s in pl["series"] for r in s["readouts"] for f in r["flags"]]

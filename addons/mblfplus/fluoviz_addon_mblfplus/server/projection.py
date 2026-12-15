"""The fit applied on the page itself (review items 15 and 16): the samples the fit left out scored against it (``projection``), and one measurement of a training sample predicted
from the other (``predicted``).  Both use the frozen model of the saved-model kind (``kinds.model.PlusModel``, the same numbers a saved model gives), built from the fit once and kept."""
from __future__ import annotations

import threading

import numpy as np
from fastapi import HTTPException

from ..core import frozen as FZ
from .results import fit_of

_LOCK = threading.Lock()
_MODELS: dict = {}                       # (rid, id(fit), with reference) -> PlusModel
DATA_PARTS = ("raw", "corrections", "masks", "window")


def plus_model(p, r, reference: bool = False):
    """The frozen model of result ``r`` (with the reference of its training samples when ``reference``: scoring them takes a few seconds)."""
    from ..kinds.freeze import ife_of, tree_of
    from ..kinds.model import PlusModel
    fit = fit_of(r)
    key = (r.id, id(fit), bool(reference))
    with _LOCK:
        hit = _MODELS.get(key)
    if hit is not None:
        return hit
    from .payload import infos_from
    if reference:
        tree = tree_of(fit, r.payload, list(r.sample_ids or []), ife_of(p, r.payload))
    else:
        tree = FZ.model_tree(fit, infos_from(r.payload), (r.payload.get("data") or {}).get("covariates"), r.payload, list(r.sample_ids or []), ife_of(p, r.payload))
    m = PlusModel(tree)
    with _LOCK:
        if len(_MODELS) > 8:
            _MODELS.clear()
        _MODELS[key] = m
    return m


def _why_left_out(p, r, ids: list[str]) -> dict:
    dropped = {str(a): str(b) for a, b in ((r.payload.get("data") or {}).get("dropped") or [])}
    excluded = set(p.state.get("excluded") or [])
    out = {}
    for i in ids:
        if i in excluded:
            out[i] = "excluded from the analyses"
        elif i in dropped:
            out[i] = dropped[i]
        else:
            out[i] = "not in the fit"
    return out


def projection(p, r) -> dict:
    """The samples of the project that are not in the fit (excluded, or left out for lack of the absorbance or of a covariate), scored with the frozen model: their scores with
    the 90 % interval, how typical they are against the training samples, their misfit and the absorbance against its prediction from the EEM."""
    stale = [x for x in p.stale_parts(r) if x in DATA_PARTS]
    blanks = set(p.state.get("blanks") or [])
    others = [i for i in p.ids if i not in set(r.sample_ids or []) and i not in blanks]
    if stale:
        from fluoviz.core.project import PART_LABELS
        return {"available": False, "reason": f"The model is outdated ({', '.join(PART_LABELS[x] for x in stale)} changed): fit it again to see the left-out samples against it.",
                "ids": [], "n": len(others)}
    if not others:
        return {"available": True, "reason": "", "ids": [], "n": 0}
    from fluoviz_addon_common.project_data import apply_data
    m = plus_model(p, r, reference=True)
    data = apply_data(p, others, m.names, "model")
    vals = None
    if m.cov is not None:
        from .prep import values_for
        try:
            vals = values_for(p, list(m.cov["keys"]), others)
        except Exception:                                                       # noqa: BLE001 - a covariate that cannot be read: scored with the covariates unknown
            vals = {}
    ev = m.evaluate(data, 0.0, vals)
    why = _why_left_out(p, r, others)
    typ = (m.tree.get("reference") or {}).get("typical") or {}
    full = typ.get("+".join(m.names)) or {}
    return {"available": True, "reason": "", "n": len(others), "ids": others, "why": [why[i] for i in others], "names": m.class_names, "tags": m.tags,
            "mean": ev.scores, "lower": ev.lower, "upper": ev.upper, "sd": ev.sd, "usable": ev.usable, "typical": [str(x) if u else "unusable" for x, u in zip(ev.typical, ev.usable)],
            "per_value": ev.per_value, "misfit": ev.misfit.get("fluorescence"), "abs_surprise": ev.abs_surprise,
            "measured": [" and ".join(n for n, q in zip(m.names, row) if q) or "nothing" for row in ev.present], "covariates_known": ev.known,
            "notes": [" ".join(w + ([f"Covariates not known: {'; '.join(cw)}."] if cw and not k else [])) for w, cw, k in zip(ev.why, ev.cov_why or [[]] * len(ev.why), ev.known)],
            "limits": [{"q01": (lim or {}).get("q01"), "q05": (lim or {}).get("q05"), "held_out": bool((lim or {}).get("held_out"))} for lim in ev.limits],
            "reference": {"q01": full.get("q01"), "q05": full.get("q05"), "median": full.get("median"), "held_out": bool(full.get("held_out"))},
            "n_draws": m.scorer.n_draws, "n_importance": m.scorer.n_importance}


def predicted(p, r, sid: str, target: str) -> dict:
    """One training sample: the measurement ``target`` (absorbance | fluorescence) predicted from the other one (and the covariates) with its 90 % band, against the measured one."""
    m = plus_model(p, r)
    if target not in m.names or len(m.names) < 2:
        raise HTTPException(400, "This model has only the EEM: there is no other measurement to predict from. Fit with the absorbance to compare the two.")
    ids = list(r.sample_ids or [])
    i = ids.index(sid)
    fit = fit_of(r)
    Ys, X = FZ.training_data(fit)
    sc = m.scorer
    t = sc.mode(target)
    src = [d for d in range(sc.D) if d != t]
    one = [Y[:, [i]] for Y in Ys]
    terms = sc.terms([one[d] if d in src else None for d in range(sc.D)])
    use = np.zeros((1, sc.D), bool)
    for d in src:
        use[0, d] = np.isfinite(one[d]).any()
    if not use.any():
        raise HTTPException(400, f"The sample {sid} has no {' or '.join(m.names[d] for d in src)} to predict from.")
    pr = sc.predict(t, terms, use, None if X is None else X[[i]])
    meas = one[t][:, 0]
    has = bool(np.isfinite(meas).any())
    z, share = FZ.surprise(one[t], pr) if has else (np.array([np.nan]), np.array([np.nan]))
    out = {"id": sid, "target": target, "source": m.names[src[0]], "n_draws": sc.n_draws, "z": float(z[0]), "outside": float(share[0]), "measured_available": has}
    if target == "absorbance":
        x = np.asarray(m.tree["modes"][t]["coords"], float)[:, 0]
        out.update(x=x, mean=pr["mean"][:, 0], lower=pr["lower"][:, 0], upper=pr["upper"][:, 0], measured=meas, residual=meas - pr["mean"][:, 0])
    else:
        conv = (lambda a: np.ascontiguousarray(sc.embed(t, a).T).astype(np.float32))
        out.update(mean=conv(pr["mean"][:, 0]), lower=conv(pr["lower"][:, 0]), upper=conv(pr["upper"][:, 0]), measured=conv(meas), residual=conv(meas - pr["mean"][:, 0]))
    out["text"] = predicted_words(out)
    return out


def predicted_words(o: dict) -> str:
    what, src = ("absorbance spectrum", "EEM") if o["target"] == "absorbance" else ("EEM", "absorbance spectrum")
    if not o["measured_available"]:
        return f"The sample has no measured {what}: the band shows what the model expects from its {src}."
    z, sh = o["z"], o["outside"]
    head = (f"The measured {what} against the {what} the model predicts from the {src} alone: root mean square z {z:.2g}, {100 * sh:.0f} % of the "
            f"{'wavelengths' if o['target'] == 'absorbance' else 'points'} outside the 90 % band (about 1 and 10 % are expected).")
    if o["target"] == "absorbance":
        if z > 3 or sh > 0.5:
            tail = (" The measured absorbance is far from what the fluorescence predicts: an inner-filter problem (a spectrum measured on another dilution, a wrong path length), "
                    "or something that absorbs without fluorescing which the training samples did not have, can do this. It is in-sample: the fit saw this spectrum.")
        else:
            tail = " The absorbance agrees with the fluorescence as the training samples showed it (in-sample: the fit saw this spectrum)."
    else:
        tail = (" The EEM is far from what the absorbance predicts: a fluorophore without the absorbance the training samples had, or quenching, can do this."
                if z > 3 or sh > 0.5 else " The EEM agrees with the absorbance as the training samples showed it (in-sample).")
    return head + tail

"""Freeze a fitted model (a result ``mblfplus-N``) as a saved model of kind ``mblfplus``.

Unlike the siblings, the result does not carry a ready ``payload["frozen"]``: the fit itself is in the payload (``fitted``), and the frozen model (``core.frozen.model_tree``: the
thinned draws as float32, the bases, the scale, the covariates, the clean-up of the absorbance) is built from it when the model is saved, together with what the training samples
give through it (their scores, how typical they are).  The steps are then those of the ``common`` add-on (``fluoviz_addon_common.freeze``): the result must be up to date, the data
recipe of the project is captured, a few training samples are read again through the recipe and scored with the frozen numbers, and the model is refused when

* their scores differ from those of the training data scored the same way by more than 1e-5 of the largest score (the recipe does not give the training data back), or
* the scores of all the training samples through the score integral differ from the posterior means of the fit by more than the tolerance of ``core.frozen.compare_with_fit``
  (a median ratio of 1.16, at most 1.65; the classes that may be empty are left out).
"""
from __future__ import annotations

import copy

import numpy as np
from fluoviz_addon_common import freeze as C

from fluoviz.analysis.frozen import FrozenError, SavedModel

from ..core import frozen as FZ
from .mblfplus_kind import KIND, description_for, options_for, outputs_for
from .model import PlusModel

ADDON_ID = "mblfplus"
KIT = C.FreezeKit(addon_id=ADDON_ID, kind=KIND, noun="model", did="fitted", again="Fit again with the same settings",
                  unusable="This result cannot be saved as a model (its fit cannot be read).")
TIGHT = 1e-5


def addon_version() -> str:
    from .. import __version__
    return __version__


def kind_label(tree: dict) -> str:
    return "Non-negative latent classes (MvtBLF+)" if tree.get("kind") == "mvtblf_plus" else "Non-negative latent classes (BFP)"


def ife_of(p, payload: dict) -> dict | None:
    """The clean-up of the absorbance spectra the fit used (the project's, when the absorbance was used)."""
    if not any(g.get("name") == "absorbance" for g in payload.get("grid") or []):
        return None
    return {**copy.deepcopy(p.state["corrections"]["ife"]), "outside": "edge"}


def tree_of(fit, payload: dict, ids: list[str], ife: dict | None) -> dict:
    """The frozen model of a fit with the reference of its training samples (``core.frozen.reference_of``)."""
    from ..server.payload import infos_from
    infos = infos_from(payload)
    cov = (payload.get("data") or {}).get("covariates")
    tree = FZ.model_tree(fit, infos, cov, payload, ids, ife)
    sc = FZ.Scorer(tree)
    Ys = [np.asarray(m.data, float) * float(m.scale) for m in fit.modes]
    X = np.asarray(fit.X, float) if sc.L else None
    fit_scores = np.asarray((payload.get("scores") or {}).get("mean"), float) if (payload.get("scores") or {}).get("mean") is not None else None
    tree["reference"] = FZ.reference_of(sc, Ys, X, payload.get("loo"), fit_scores)
    return tree


def pack(tree: dict, n_samples: int) -> dict:
    model = PlusModel(tree)
    ref = tree["reference"]
    cmp = FZ.compare_with_fit(ref["scores"], ref["fit_scores"], ~np.asarray(tree.get("empty") or [False] * model.K, bool)) if ref.get("fit_scores") is not None else None
    validation = {"n_samples": int(n_samples), "convergence": dict(tree.get("verdict") or {}), "max_rhat": tree.get("max_rhat"),
                  "reproduction": cmp["words"] if cmp else "", "frozen_bytes": int(FZ.frozen_size(tree))}
    out = C.pack_frozen(tree, model.names, {"ids": list(tree["ids"]), "scores": ref.get("fit_scores")}, validation, description_for(model, n_samples),
                        options=options_for(), outputs=outputs_for(model), kind_label=kind_label(tree))
    out["needs"]["meta_columns"] = []                         # covariates are read from the metadata when they are there; a sample without them is still scored
    out["optional_meta"] = [k[5:] for k in model.meta_keys()]
    out["compare"] = cmp
    return out


def unpack_frozen(frozen) -> tuple[dict, PlusModel]:
    return C.unpack_frozen(KIT, frozen, lambda tree: PlusModel(tree))


def saved_from_frozen(frozen: dict, title: str, note: str = "", recipe_meta: dict | None = None, source: dict | None = None) -> SavedModel:
    return C.saved_from_frozen(KIT, frozen, title, note, recipe_meta, source, version=addon_version())


def _tight(ev, ref: dict, pos) -> str | None:
    stored = np.asarray(ref["scores"], float)[pos]
    scale = max(float(np.nanmax(np.abs(np.asarray(ref["scores"], float)))), 1e-300)
    err = float(np.nanmax(np.abs(ev.scores - stored))) / scale if np.isfinite(ev.scores).any() else np.inf
    if not err < TIGHT:
        return ("This model cannot be saved: reading its own training samples again through the data recipe gives other class scores than the training data "
                f"(the largest difference is {err:.1e} of the largest score). The model would describe new samples wrongly, so it was not saved.")
    return None


def freeze_mblfplus(p, result, title: str, note: str = "") -> SavedModel:
    """The saved model of a result ``mblfplus-N`` of the open project (plain-English ``FrozenError`` when that is not possible)."""
    stale = p.stale_parts(result)
    if stale:
        from fluoviz.core.project import PART_LABELS
        raise FrozenError(f"This model is outdated ({', '.join(PART_LABELS[x] for x in stale)} changed since it was fitted). Use '{KIT.again}' first: a saved model must describe "
                          "the data it was fitted on.")
    ids = [str(i) for i in (result.sample_ids or [])]
    if not ids:
        raise FrozenError("This result holds no samples, so it cannot be saved as a model.")
    from ..server.results import fit_of
    try:
        fit = fit_of(result)
    except Exception as exc:                                                    # noqa: BLE001 - an HTTPException of the route helper, or a damaged fit
        raise FrozenError(f"{KIT.unusable} ({getattr(exc, 'detail', exc)}) Use '{KIT.again}', then save it.") from None
    payload = result.payload or {}
    tree = tree_of(fit, payload, ids, ife_of(p, payload))
    frozen = pack(tree, len(ids))
    cmp = frozen.pop("compare")
    if cmp and not cmp["ok"]:
        raise FrozenError("This model cannot be saved: the scores of its training samples through the score integral (what a new sample gets) are too far from the posterior means "
                          f"the result shows ({cmp['words']}). The fit may not have converged; fit it again with longer sampling, then save it.")
    _frozen, model = unpack_frozen(frozen)
    from fluoviz.core.recipe import RecipeError, capture_recipe
    try:
        recipe = capture_recipe(p, uses_eem=True, uses_abs="absorbance" in model.names, ids=ids)
    except RecipeError as exc:
        raise FrozenError(str(exc)) from None
    # (a partial fit: the samples without the absorbance are read again with the others only if the recipe gives them, so the check uses the samples that have every measurement)
    whole = np.all([np.isfinite(np.asarray(m.data, float)).any(axis=0) for m in fit.modes], axis=0)
    keep = np.flatnonzero(whole)
    ref = {**tree["reference"], "scores": np.asarray(tree["reference"]["scores"], float)[keep]}
    C.check_reproduces(KIT, p, recipe, model, ref, [ids[i] for i in keep], _tight)
    source = {"project": p.name, "result": result.id, "result_title": result.title, "params": copy.deepcopy(result.params), "fluoviz": C.fluoviz_version(),
              "data_sig": copy.deepcopy(result.data_sig)}
    return saved_from_frozen(frozen, title, note, recipe.to_meta(), source)

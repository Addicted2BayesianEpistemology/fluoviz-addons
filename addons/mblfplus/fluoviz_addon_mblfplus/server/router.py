"""The API of the add-on, ``/api/addon/mblfplus/...`` (SPEC section 6).

    GET    /engine                    the Stan engine: ready / missing / unavailable (and whether it is the one of the add-on mblf)
    POST   /engine/prepare   (job)    prepare it (about 450 MB, once)
    DELETE /engine                    remove it (never one shared with mblf)
    GET    /defaults                  facts about the data, the settings and their limits, a recommended request
    POST   /domain                    the domain of a request: the mean EEM, which pixels are in the domain and which are points of the model, their number against the limit
                                      of the basis, the absorbance wavelengths taken (no basis is built)
    POST   /check                     what a request would do: samples, points, bases, whether each basis resolves the data (nothing is fitted)
    POST   /basis-preview             ?n= : the first n basis functions of every measurement for a request (the same prepared data as /check)
    POST   /fit              (job)    fit and save the result ``mblfplus-N``
    POST   /scan             (job)    fit several models (numbers of classes, MvtBLF+ / BFP, seeds) and save the comparison ``mblfplus-scan-N``
    GET    /scan/{rid}                a scan for the page;  GET /scan/{rid}/export: its table as CSV
    GET    /{rid}                     the result for the page (with what changed since, in words)
    GET    /{rid}/sample/{sid}        one sample: its data, the class part and each class's contribution, the residual;
                                      ?predict=absorbance|fluorescence: that measurement predicted from the other one, with its band, against the measured one
    GET    /{rid}/projection          the samples the fit left out (excluded, or without the absorbance or a covariate) scored against it
    GET    /{rid}/contrast            ?key=&a=&b= : level a of a category covariate against level b (b empty = the average of the levels), per class with the feasible range
    GET    /{rid}/compare             the PARAFAC models of the project that the fit can be compared with
    POST   /{rid}/compare             {"parafac": rid} | {"table_text", "table_name"}: Tucker congruence of the classes with the components, intervals over the draws, Hungarian
                                      pairs, verdicts (``server/comparison.py``, ``core/compare.py``)
    GET    /{rid}/methods             the methods paragraph and its references
    GET    /{rid}/export              ?what=scores|classes|spectra|covariates|noise|diagnostics|samples|draws|openfluor &format=csv|npz|zip|txt (with their notes;
                                      ``server/exports.py``; openfluor also takes name, creator, email, doi, reference, unit, fluorometer, description, sources, ecozones)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi import HTTPException
from fastapi.responses import Response

from fluoviz.server.analysis import project, result_public, start_job
from fluoviz.server.encoding import JsonRouter
from fluoviz.server.helpers import attachment_headers

from ..core import engine as E
from ..core import summaries as SM
from ..core.spec import (BASIS, BASIS_CHOICES, BASIS_COUNTS, BFP_SETTINGS, CODINGS, EEM_BASES, EEM_BASIS_WORDS, GRID, KIND_WORDS, LOO_DEFAULT, MAX_DARK, MAX_DESIGN, MAX_K, MAX_LEVELS, MAX_PIXELS, MIN_COVERAGE,
                         MAX_PIXELS_TENSOR, MAX_SCAN_FITS, MAX_SCAN_K, MAX_SEEDS, MIN_PER_LEVEL, NOISE_PRIORS, POINT_METHODS, POINT_SHARES, POINTS_DEFAULT, PRESETS, PRIORS,
                         SAFE_BASIS, Config, ScanSpec, SpecError)
from ..core import points as PT
from . import comparison, exports, fitjob, prep, projection as PJ, scanjob
from .methods import methods_text, references
from .payload import for_browser, infos_from
from .results import fit_of, get_result, get_scan, stale_words

router = JsonRouter(prefix="/api/addon/mblfplus", tags=["mblfplus"])
DATA_DIR: Path | None = None             # set by register(api): api.data_dir


def data_dir() -> Path:
    if DATA_DIR is None:
        raise HTTPException(500, "The add-on was not started properly (no data folder).")
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    return Path(DATA_DIR)


def stop_jobs() -> None:
    """``api.on_remove``: the add-on is removed or updated, so the fits and the preparation of the engine that run now are cancelled and their processes stopped."""
    try:
        from fluoviz.server.state import get_state
        jm = get_state().jobs
        for jid, job in list(jm.jobs.items()):
            if job.kind in ("mblfplus-fit", "mblfplus-scan", "mblfplus-engine") and job.status in ("queued", "running"):
                jm.cancel(jid)
    except Exception:                                                           # noqa: BLE001 - removing the add-on must go on
        pass
    E.stop_all()


def _cfg(body) -> Config:
    try:
        return Config.from_dict(body or {})
    except SpecError as exc:
        raise HTTPException(400, str(exc)) from None


# ----------------------------------------------------------------------------- the engine
@router.get("/engine")
def engine(size: int = 0):
    return E.locate(data_dir(), bool(size)).public()


@router.post("/engine/prepare")
def engine_prepare():
    d = data_dir()
    eng = E.locate(d)
    if eng.state == "unavailable":
        raise HTTPException(400, eng.message)

    def work(progress):
        try:
            return E.prepare(d, progress).public()
        except E.EngineError as exc:
            raise ValueError(str(exc)) from None

    return start_job("mblfplus-engine", "Preparing the Stan engine", work)


@router.delete("/engine")
def engine_remove():
    try:
        E.remove(data_dir())
    except E.EngineError as exc:
        raise HTTPException(400, str(exc)) from None
    return E.locate(data_dir()).public()


# ----------------------------------------------------------------------------- advice and checks
@router.get("/defaults")
def defaults():
    p = project()
    included = [s for s in p.ids if s in set(p.included_ids())]
    n_abs = 0
    if p.abs is not None:
        _wl, _A, ids = p.abs_view()
        n_abs = len(set(ids) & set(included))
    meta, cats = [], []
    for col in list(p.meta.columns):
        if p.meta_types.get(col) != "numeric":
            cats.append(category_facts(p, col, included))
            continue
        vals = np.asarray(p.meta.loc[included, col], float) if len(p.meta.index) else np.zeros(0)
        meta.append({"key": f"meta:{col}", "label": col, "n": int(np.isfinite(vals).sum())})
    return {"n_samples": len(included), "absorbance": {"available": n_abs > 0, "n": n_abs}, "covariates": meta, "categories": cats,
            "codings": [{"value": k, "label": v} for k, v in CODINGS.items()], "max_levels": MAX_LEVELS, "max_design": MAX_DESIGN, "min_per_level": MIN_PER_LEVEL,
            "eem_bases": [{"value": k, "label": v, "words": EEM_BASIS_WORDS[k], "max_points": MAX_PIXELS_TENSOR if k == "tensor" else MAX_PIXELS} for k, v in EEM_BASES.items()],
            "engine": E.locate(data_dir()).public(),
            "kinds": KIND_WORDS, "presets": PRESETS, "max_K": MAX_K, "max_dark": MAX_DARK,
            "priors": {k: {"default": v[0], "min": v[1], "max": v[2], "label": v[3]} for k, v in PRIORS.items()},
            "noise_priors": {m: {k: {"default": v[0], "min": v[1], "max": v[2], "label": v[3]} for k, v in keys.items()} for m, keys in NOISE_PRIORS.items()},
            "bfp": {k: {"default": v[0], "min": v[1], "max": v[2], "label": v[3], "whole": v[4]} for k, v in BFP_SETTINGS.items()},
            "grid": {k: {"default": v[0], "min": v[1], "max": v[2]} for k, v in GRID.items()},
            "points": {"methods": [{"value": k, "label": v} for k, v in POINT_METHODS.items()], "defaults": dict(POINTS_DEFAULT), "auto_points": dict(PT.AUTO_POINTS),
                       "shares": {k: {"default": v[0], "min": v[1], "max": v[2], "label": v[3]} for k, v in POINT_SHARES.items()}},
            "min_coverage": {"default": MIN_COVERAGE[0], "min": MIN_COVERAGE[1], "max": MIN_COVERAGE[2]},
            "basis": {k: {"default": v[0], "min": v[1], "max": v[2], "label": v[3]} for k, v in BASIS.items()},
            "basis_choices": {k: {"default": v[0], "label": v[2], "options": [{"value": o, "label": lab} for o, lab in v[1].items()]} for k, v in BASIS_CHOICES.items()},
            "basis_counts": {k: {"default": None, "min": v[0], "max": v[1], "label": v[2]} for k, v in BASIS_COUNTS.items()},
            "safe_basis": SAFE_BASIS, "loo_default": LOO_DEFAULT,
            "scan": {"max_K": min(MAX_SCAN_K, MAX_K), "max_seeds": MAX_SEEDS, "max_fits": MAX_SCAN_FITS},
            "request": Config(absorbance=n_abs > 0).to_dict() | {"sampler": {"preset": "standard"}},
            "recommended": recommended(n_abs > 0)}


def category_facts(p, col: str, included: list) -> dict:
    """A metadata column that is not a number, as a possible category covariate: its levels among the included samples (numbers in numeric order, then text) with their
    counts, and whether it can be used (``usable``; ``why`` when not: one level only, or more than ``MAX_LEVELS``)."""
    from ..core.data import _label, _levels
    vals = [_label(v) for v in (p.meta.loc[included, col].tolist() if len(p.meta.index) else [])]
    levels = _levels(vals)
    counts = [sum(1 for v in vals if v == lev) for lev in levels]
    why = ("" if 2 <= len(levels) <= MAX_LEVELS else "it has one level only" if len(levels) < 2 else f"it has {len(levels)} levels (at most {MAX_LEVELS})")
    return {"key": f"meta:{col}", "label": col, "kind": p.meta_types.get(col, "text"), "n": int(sum(counts)), "levels": [{"level": lev, "n": int(m)} for lev, m in zip(levels, counts)],
            "usable": not why, "why": why}


def recommended(absorbance: bool) -> dict:
    """The one-click request: MvtBLF+ with 2 classes, the absorbance when the project has it, the quick preset, no covariates, the default priors, grid and basis."""
    r = Config(absorbance=absorbance).to_dict()
    r["sampler"] = {"preset": "quick", "adapt_delta": 0.9, "max_treedepth": 10, "keep": 400}
    r["input"]["covariates"] = []
    return r


@router.post("/domain")
def domain(body: dict):
    p = project()
    cfg = _cfg(body)
    try:
        return prep.domain_view(p, cfg)
    except SpecError as exc:
        raise HTTPException(400, str(exc)) from None


@router.post("/basis-preview")
def basis_preview(body: dict, n: int = 6):
    p = project()
    cfg = _cfg(body)
    if not 1 <= n <= 12:
        raise HTTPException(400, "Ask for 1 to 12 basis functions.")
    try:
        return prep.basis_preview(p, cfg, n)
    except SpecError as exc:
        raise HTTPException(400, str(exc)) from None


@router.post("/check")
def check(body: dict):
    p = project()
    cfg = _cfg(body)
    try:
        prepared = prep.get_prepared(p, cfg)
    except SpecError as exc:
        raise HTTPException(400, str(exc)) from None
    words, suggest = [], []
    for i in prepared.info:
        if i.at_cap and i.name == "fluorescence" and cfg.basis["max_basis"] < SAFE_BASIS:
            n = int(min(max(i.needed, cfg.basis["max_basis"] + 1), SAFE_BASIS))
            suggest.append({"key": "max_basis", "value": n, "text": f"Raise the largest number of basis functions of the EEM to {n}"
                            + (f" ({i.needed} would keep the share of the prior variance asked for; {SAFE_BASIS} is the most offered here, as a fit takes longer with every "
                               "function)" if i.needed > SAFE_BASIS else "") + "."})
        elif i.at_cap and i.name == "absorbance" and cfg.basis["max_basis_abs"] < BASIS["max_basis_abs"][2]:
            n = int(min(max(i.needed, cfg.basis["max_basis_abs"] + 1), BASIS["max_basis_abs"][2]))
            suggest.append({"key": "max_basis_abs", "value": n, "text": f"Raise the largest number of basis functions of the absorbance to {n}."})
    for i in prepared.info:                                                       # 1.2.0: the truncation error above the noise the data show (theorem D.1)
        nc = (i.choice or {}).get("noise") or {}
        tr = (i.choice or {}).get("truncation") or {}
        key = "energy" if i.name == "fluorescence" else "energy_abs"
        if nc.get("above_noise") and tr.get("source") == "rule" and 1.0 - nc["delta_noise"] > cfg.basis[key] + 1e-12:
            v = float(min(1.0 - nc["delta_noise"], BASIS[key][2]))
            lat = (i.choice or {}).get("scale") == "latent"                     # 1.4.0: the latent check carries the error of the log-shapes through the exponential
            suggest.append({"key": key, "value": v, "text": f"Leave out at most {100 * (1 - v):.2g} % of the prior variance of the {'EEM' if i.name == 'fluorescence' else 'absorbance'} "
                            f"basis (now {100 * (1 - cfg.basis[key]):.2g} %): what the basis leaves out "
                            + ("of the classes' log-shapes, carried through the exponential, would then be no larger than the measurement error the priors expect."
                               if lat else "would then be no larger than the noise of the data.")})
    if prepared.N < 10:
        words.append(f"Only {prepared.N} samples have what the model needs.")
    for a in prepared.adequacy:
        if a["informative"] and not a["adequate"]:
            words.append(f"The basis of the {a['name']} leaves a residual {a['ratio']:.1f} times the noise the priors expect (about {a['expected']:.2f} for a basis that "
                         f"resolves the data; {100 * a['relative_residual']:.0f} % of the signal): it is too smooth for the narrowest band. Shorten the length-scales or allow more "
                         "basis functions, or the measurement error will be overestimated.")
    eem = next((i for i in prepared.info if i.name == "fluorescence"), None)
    basis = {"value": cfg.eem_basis, "label": EEM_BASES[cfg.eem_basis], "words": EEM_BASIS_WORDS[cfg.eem_basis],
             "max_points": MAX_PIXELS_TENSOR if cfg.eem_basis == "tensor" else MAX_PIXELS, "n_points": int(eem.index.shape[0]) if eem is not None else None,
             "n_basis": int(eem.n_basis) if eem is not None else None}
    from ..core.gpchoice import choice_text
    chosen = [{"name": i.name, "text": choice_text(i.name, i.choice)} for i in prepared.info if i.choice]
    from . import cost as CO
    n_eem = sum(int(i.index.shape[0]) for i in prepared.info if i.name == "fluorescence")
    n_abs = sum(int(i.index.shape[0]) for i in prepared.info if i.name == "absorbance")
    return {**prepared.public(), "eem_basis": basis, "chosen": chosen, "warnings": words, "suggest": suggest, "ok_to_fit": prepared.N >= 5,
            "cost": CO.estimate(p, cfg, prepared.N, n_eem, n_abs, sum(int(i.n_basis) for i in prepared.info if i.name == "fluorescence"),
                                sum(int(i.n_basis) for i in prepared.info if i.name == "absorbance"))}


# ----------------------------------------------------------------------------- fitting
@router.post("/fit")
def fit(body: dict):
    p = project()
    cfg = _cfg(body)
    if cfg.replace is not None:
        get_result(p, cfg.replace)
    d = data_dir()
    eng = E.locate(d)
    if eng.state != "ready":
        raise HTTPException(400, eng.message)

    def work(progress):
        try:
            return fitjob.run_fit(p, cfg, progress, d)
        except (E.EngineError, SpecError) as exc:
            raise ValueError(str(exc)) from None

    return start_job("mblfplus-fit", cfg.title or "Fitting non-negative latent classes", work)


@router.post("/scan")
def scan(body: dict):
    p = project()
    try:
        spec = ScanSpec.from_dict(body or {})
    except SpecError as exc:
        raise HTTPException(400, str(exc)) from None
    d = data_dir()
    eng = E.locate(d)
    if eng.state != "ready":
        raise HTTPException(400, eng.message)

    def work(progress):
        try:
            return scanjob.run_scan(p, spec, progress, d)
        except (E.EngineError, SpecError) as exc:
            raise ValueError(str(exc)) from None

    return start_job("mblfplus-scan", spec.title or "Comparing numbers of classes", work)


@router.get("/scan/{rid}")
def scan_result(rid: str):
    p = project()
    r = get_scan(p, rid)
    return {"result": result_public(p, r, with_payload=False), "payload": r.payload, "stale_words": stale_words(p, r)}


@router.get("/scan/{rid}/export")
def scan_export(rid: str):
    p = project()
    r = get_scan(p, rid)
    data, notes = exports.scan_table(p, r)
    try:
        from fluoviz.server.helpers import table_response
    except ImportError:
        return Response(data, media_type="text/csv", headers=attachment_headers(f"{rid}.csv"))
    return table_response(data, f"{rid}.csv", "text/csv", notes or None)


@router.get("/{rid}")
def result(rid: str):
    p = project()
    r = get_result(p, rid)
    return {"result": result_public(p, r, with_payload=False), "payload": for_browser(r.payload), "stale_words": stale_words(p, r)}


@router.get("/{rid}/projection")
def projection(rid: str):
    """The samples of the project that are not in the fit, scored against it with the frozen model (as a saved model would score them)."""
    p = project()
    r = get_result(p, rid)
    return PJ.projection(p, r)


@router.get("/{rid}/sample/{sid:path}")
def sample(rid: str, sid: str, predict: str | None = None):
    """One training sample: per mode its data, the class part (posterior mean), the residual and the mean contribution of every class, on the model's grid.  With ``predict``
    (absorbance | fluorescence): that measurement predicted from the other one with its 90 % band, against the measured one (review item 16)."""
    p = project()
    r = get_result(p, rid)
    ids = list(r.sample_ids or [])
    if sid not in ids:
        raise HTTPException(404, f"The sample '{sid}' is not one of the samples of {rid}.")
    if predict is not None:
        if predict not in ("absorbance", "fluorescence"):
            raise HTTPException(400, "Choose what to predict: absorbance or fluorescence.")
        return PJ.predicted(p, r, sid, predict)
    i = ids.index(sid)
    fit = fit_of(r)
    infos = infos_from(r.payload)
    idx = fit._index(SM.VIEW_DRAWS)
    eta = SM.flat(fit.scores()[:, idx])[:, i, :]                                 # (S, K)
    modes = []
    for d, (m, info) in enumerate(zip(fit.modes, infos), start=1):
        two = len(info.axes) == 2
        S = SM.flat(fit.surfaces(d, max_draws=None, projected=True)[:, idx])       # (S, M, K)
        parts = np.einsum("smk,sk->mk", S, eta) / S.shape[0] * float(m.scale)
        y = m.data[:, i] * float(m.scale)
        f = parts.sum(axis=1)
        conv = (lambda a: np.ascontiguousarray(info.embed(a).T if two else info.embed(a)).astype(np.float32))
        modes.append({"name": info.name, "data": conv(y), "fitted": conv(f), "residual": conv(y - f), "parts": [conv(parts[:, k]) for k in range(fit.K)],
                      "misfit": float(np.asarray(r.payload["misfit"][info.name])[i])})
    sc = r.payload["scores"]
    return {"id": sid, "index": i, "modes": modes, "scores": {k: np.asarray(sc[k])[i].tolist() for k in ("median", "q05", "q95")}, "names": sc["names"]}


@router.get("/{rid}/contrast")
def contrast(rid: str, key: str, a: str, b: str | None = None):
    """Level ``a`` of the category covariate ``key`` against level ``b`` (empty = the average of the levels), the other covariates at their mean: per class the ratio of the
    scores with its 90 % interval, P(increase), the feasible range of the ratio (each bound with its interval over the draws) and what sets the interval."""
    p = project()
    r = get_result(p, rid)
    cov = ((r.payload or {}).get("data") or {}).get("covariates") or {}
    if key not in (cov.get("categories") or {}):
        raise HTTPException(400, f"{key} is not a category covariate of {rid}.")
    fit = fit_of(r)
    c = cov["categories"][key]
    b = b or None
    try:
        out = SM.contrast(fit, cov, key, str(a), None if b is None else str(b))
    except SpecError as exc:
        raise HTTPException(400, str(exc)) from None
    counts = dict(zip(c["levels"], c.get("counts") or []))
    against = "the average of the levels" if b is None else b
    out.update({"label": c.get("label", key), "against": against, "n_a": counts.get(str(a)), "n_b": counts.get(b) if b is not None else None,
                "text": f"The ratio of the scores of every class between {c.get('label', key)} = {a} and {against}, the other covariates at their mean."})
    return out


@router.get("/{rid}/compare")
def compare_options(rid: str):
    """What a fit can be compared with: the PARAFAC models of the project, and the limits of the verdicts."""
    p = project()
    r = get_result(p, rid)
    from ..core import compare as CP
    return {"parafac": comparison.parafac_results(p), "kind": "spectra" if (r.payload.get("model") or {}).get("kind") == "bfp" else "surface",
            "limits": {"same": CP.SAME, "similar": CP.SIMILAR}}


@router.post("/{rid}/compare")
def compare(rid: str, body: dict):
    """The fluorescent classes against the components of a PARAFAC model of the project (``{"parafac": rid}``) or of a pasted table of component spectra
    (``{"table_text": ..., "table_name": ...}``: an OpenFluor model file or the loadings CSV of the PARAFAC page)."""
    p = project()
    r = get_result(p, rid)
    return comparison.compare(p, r, fit_of(r), body or {})


@router.get("/{rid}/methods")
def methods(rid: str):
    r = get_result(project(), rid)
    return {"text": methods_text(r), "references": references(r.payload or {})}


@router.get("/{rid}/export")
def export(rid: str, what: str = "scores", format: str | None = None, name: str = "", creator: str = "", email: str = "", doi: str = "",  # noqa: A002
           reference: str = "", unit: str = "", fluorometer: str = "", description: str = "", sources: str = "", ecozones: str = ""):
    p = project()
    r = get_result(p, rid)
    fields = {"name": name, "creator": creator, "email": email, "doi": doi, "reference": reference, "unit": unit, "fluorometer": fluorometer, "description": description,
              "sources": sources, "ecozones": ecozones}
    data, name, media, notes = exports.export(p, r, fit_of, what, format, fields)
    try:
        from fluoviz.server.helpers import table_response
    except ImportError:
        return Response(data, media_type=media, headers=attachment_headers(name))
    return table_response(data, name, media, notes or None)

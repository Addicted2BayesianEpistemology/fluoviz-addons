"""The API of the add-on, ``/api/addon/mblfplus/...`` (SPEC section 6).

    GET    /engine                    the Stan engine: ready / missing / unavailable (and whether it is the one of the add-on mblf)
    POST   /engine/prepare   (job)    prepare it (about 450 MB, once)
    DELETE /engine                    remove it (never one shared with mblf)
    GET    /defaults                  facts about the data, the settings and their limits, a recommended request
    POST   /check                     what a request would do: samples, points, bases, whether each basis resolves the data (nothing is fitted)
    POST   /fit              (job)    fit and save the result ``mblfplus-N``
    GET    /{rid}                     the result for the page
    GET    /{rid}/sample/{sid}        one sample: its data, the class part and each class's contribution, the residual
    GET    /{rid}/export              the scores as CSV (with their notes)
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from fastapi import HTTPException
from fastapi.responses import Response

from fluoviz.server.analysis import project, result_public, start_job
from fluoviz.server.encoding import JsonRouter
from fluoviz.server.helpers import attachment_headers

from ..core import engine as E
from ..core import summaries as SM
from ..core.spec import BASIS, GRID, KIND_WORDS, MAX_DARK, MAX_K, PRESETS, PRIORS, Config, SpecError
from . import fitjob, prep
from .payload import for_browser, infos_from
from .results import fit_of, get_result

router = JsonRouter(prefix="/api/addon/mblfplus", tags=["mblfplus"])
DATA_DIR: Path | None = None             # set by register(api): api.data_dir


def data_dir() -> Path:
    if DATA_DIR is None:
        raise HTTPException(500, "The add-on was not started properly (no data folder).")
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    return Path(DATA_DIR)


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
    meta = []
    for col in list(p.meta.columns):
        if p.meta_types.get(col) != "numeric":
            continue
        vals = np.asarray(p.meta.loc[included, col], float) if len(p.meta.index) else np.zeros(0)
        meta.append({"key": f"meta:{col}", "label": col, "n": int(np.isfinite(vals).sum())})
    return {"n_samples": len(included), "absorbance": {"available": n_abs > 0, "n": n_abs}, "covariates": meta, "engine": E.locate(data_dir()).public(),
            "kinds": KIND_WORDS, "presets": PRESETS, "max_K": MAX_K, "max_dark": MAX_DARK,
            "priors": {k: {"default": v[0], "min": v[1], "max": v[2], "label": v[3]} for k, v in PRIORS.items()},
            "grid": {k: {"default": v[0], "min": v[1], "max": v[2]} for k, v in GRID.items()},
            "basis": {k: {"default": v[0], "min": v[1], "max": v[2], "label": v[3]} for k, v in BASIS.items()},
            "request": Config(absorbance=n_abs > 0).to_dict() | {"sampler": {"preset": "standard"}}}


@router.post("/check")
def check(body: dict):
    p = project()
    cfg = _cfg(body)
    try:
        prepared = prep.get_prepared(p, cfg)
    except SpecError as exc:
        raise HTTPException(400, str(exc)) from None
    words = []
    if prepared.N < 10:
        words.append(f"Only {prepared.N} samples have what the model needs.")
    for a in prepared.adequacy:
        if a["informative"] and not a["adequate"]:
            words.append(f"The basis of the {a['name']} leaves a residual {a['ratio']:.1f} times the noise the priors expect (about {a['expected']:.2f} for a basis that "
                         f"resolves the data; {100 * a['relative_residual']:.0f} % of the signal): it is too smooth for the narrowest band. Shorten the length-scales or allow more "
                         "basis functions, or the measurement error will be overestimated.")
    return {**prepared.public(), "warnings": words, "ok_to_fit": prepared.N >= 5}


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


@router.get("/{rid}")
def result(rid: str):
    p = project()
    r = get_result(p, rid)
    return {"result": result_public(p, r, with_payload=False), "payload": for_browser(r.payload)}


@router.get("/{rid}/sample/{sid:path}")
def sample(rid: str, sid: str):
    """One training sample: per mode its data, the class part (posterior mean), the residual and the mean contribution of every class, on the model's grid."""
    p = project()
    r = get_result(p, rid)
    ids = list(r.sample_ids or [])
    if sid not in ids:
        raise HTTPException(404, f"The sample '{sid}' is not one of the samples of {rid}.")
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


@router.get("/{rid}/export")
def export(rid: str):
    r = get_result(project(), rid)
    sc = r.payload["scores"]
    names = sc["names"]
    buf = io.StringIO()
    buf.write("sample," + ",".join(f"{n} (median),{n} (5 %),{n} (95 %)" for n in names) + "\n")
    med, lo, hi = (np.asarray(sc[k]) for k in ("median", "q05", "q95"))
    for i, s in enumerate(sc["ids"]):
        buf.write(f'"{s}",' + ",".join(f"{med[i, k]:.6g},{lo[i, k]:.6g},{hi[i, k]:.6g}" for k in range(len(names))) + "\n")
    data, name = buf.getvalue().encode(), f"{rid}_scores.csv"
    notes = [{"subject": "scores", "text": c["text"], "anchor": "fit"} for c in r.payload.get("caveats") or []]
    try:
        from fluoviz.server.helpers import table_response
    except ImportError:
        return Response(data, media_type="text/csv", headers=attachment_headers(name))
    return table_response(data, name, "text/csv", notes or None)

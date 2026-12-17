"""The data of the open project as the models see them (``core.data``): the EEMs of the included samples as the Functional PCA reads them (no pre-treatment: the models need the
raw, non-negative scale), the absorbance spectra cleaned like the Corrections page does, the covariates (numbers and categories).  The last prepared data are kept (the basis takes seconds)."""
from __future__ import annotations

import numpy as np
from fluoviz_addon_common import project_data as C

from ..core import data as D
from ..core.spec import Config, SpecError

_CACHE = C.PreparedCache()


def labels_of(p, keys: list[str]) -> dict:
    out = {}
    for k in keys:
        kind, _, rest = k.partition(":")
        if kind == "res":
            rid, _, name = rest.partition(":")
            try:
                r = p.get_result(rid)
                out[k] = (r.var_info.get(name) or {}).get("label") or f"{name} ({rid})"
            except Exception:                                                   # noqa: BLE001
                out[k] = f"{name} ({rid})"
        else:
            out[k] = rest or k
    return out


def values_for(p, keys: list[str], ids: list[str]) -> dict:
    if not keys:
        return {}
    from fluoviz.server.routers.samples import qc_columns
    try:
        vals = p.variable_values(keys, qc_columns(p) if any(k.startswith("qc:") for k in keys) else None)
    except Exception as exc:                                                    # noqa: BLE001 - ProjectError and the like carry a plain sentence
        raise SpecError(str(exc)) from None
    pos = {s: k for k, s in enumerate(vals["ids"])}
    out = {}
    for k in keys:
        col = vals["columns"][k]
        if isinstance(col, np.ndarray):
            out[k] = np.asarray([col[pos[s]] if s in pos else np.nan for s in ids], float)
        else:
            out[k] = [col[pos[s]] if s in pos else None for s in ids]
    return out


def build(p, cfg: Config, progress=None) -> D.Prepared:
    say = progress or (lambda f, t="": None)
    inp = {"variables": ["fluorescence"] + (["absorbance"] if cfg.absorbance else []),
           "fluorescence": {"transform": "none", "min_coverage": float(cfg.min_coverage)}, "absorbance": {"transform": "none", "processed": True}}
    say(0.05, "Reading the EEMs")
    variables = C.make_variables(p, inp)
    included = set(p.included_ids())
    fv = variables[0]
    ids = [s for s in fv.ids if s in included]
    pos = {s: i for i, s in enumerate(fv.ids)}
    notes, dropped = [f"fluorescence: {t}" for t in fv.notes], [tuple(d) for d in fv.dropped]
    dom = fv.domain
    Y = fv.Y[[pos[s] for s in ids]]
    say(0.2, "Basis of the EEM")
    noise = cfg.point_noise()
    m1, i1, has1 = D.eem_mode(Y, dom.axes[0], dom.axes[1], dom.grid_index(), str(fv.units or ""), cfg.grid, cfg.basis, cfg.eem_basis, cfg.em_range, cfg.ex_range,
                              cfg.points, noise["eem"], float(cfg.priors.get("amp_median", 2.0)))
    modes, infos, keep = [m1], [i1], has1.copy()
    dropped += [(s, "less than 20 % of the EEM points measured") for s, h in zip(ids, has1) if not h]
    if cfg.absorbance:
        av = variables[1]
        apos = {s: i for i, s in enumerate(av.ids)}
        wl = av.domain.axes[0]
        A = np.full((len(ids), wl.size), np.nan)
        gi = av.domain.grid_index()[0]
        for k, s in enumerate(ids):
            if s in apos:
                A[k, gi] = av.Y[apos[s]]
        rng = cfg.abs_range or [float(np.min(i1.axes[1])), float(np.max(i1.axes[1]))]
        say(0.6, "Basis of the absorbance")
        m2, i2, has2 = D.abs_mode(A, wl, cfg.grid, cfg.basis, rng, cfg.points, noise["abs"], float(cfg.priors.get("amp_median", 2.0)))
        modes.append(m2)
        infos.append(i2)
        if cfg.partial:                                           # (review item 17) a sample without a spectrum stays, with its absorbance missing: scored from its EEM alone
            m2.data[:, ~has2] = np.nan
            if int((has2 & has1).sum()) < 3:
                raise SpecError("Fewer than 3 samples have an absorbance spectrum: the absorbance cannot be used.")
            lack = [s for s, h, h1 in zip(ids, has2, has1) if h1 and not h]
            if lack:
                notes.append(f"{len(lack)} sample{'s' if len(lack) != 1 else ''} without an absorbance spectrum {'are' if len(lack) != 1 else 'is'} used with the EEM alone "
                             f"({', '.join(lack[:6])}{' ...' if len(lack) > 6 else ''}): {'their' if len(lack) != 1 else 'its'} scores come from the fluorescence.")
        else:
            dropped += [(s, "no absorbance spectrum") for s, h, h1 in zip(ids, has2, has1) if h1 and not h]
            keep &= has2
    cov = None
    if cfg.covariates:
        vals = values_for(p, cfg.covariates, ids)
        cov, ok = D.covariates_from(vals, labels_of(p, cfg.covariates), cfg.covariates, cfg.categories)
        dropped += [(s, "a covariate is missing") for s, k, kk in zip(ids, ok, keep) if kk and not k]
        keep &= ok
    if keep.sum() < 2:
        raise SpecError(f"Only {int(keep.sum())} sample(s) have what the model needs.")
    say(0.9, "Checking the bases")
    out = D.finish(ids, modes, infos, keep, cov, notes, dropped, cfg.noise_priors_list(len(modes)) if cfg.noise != "constant" else None)
    say(1.0, "Data prepared")
    return out


def get_prepared(p, cfg: Config, progress=None) -> D.Prepared:
    meta = {k: p.meta[k[5:]].astype(str).tolist() for k in cfg.covariates if k.startswith("meta:") and k[5:] in p.meta.columns}
    key = C.request_key(p, cfg.input_key(), 0, res=sorted(p.results), meta=meta, included=sorted(p.included_ids()))
    return _CACHE.get(key, lambda: build(p, cfg, progress))


def forget() -> None:
    _CACHE.forget()


# ----------------------------------------------------------------------------- the domain step of the page (POST /domain) and the preview of the basis (POST /basis-preview)
def _img(a: np.ndarray) -> np.ndarray:
    """``(n_em, n_ex)`` -> the browser's EEM image ``(n_ex, n_em)`` float32 (NaN = nothing)."""
    return np.ascontiguousarray(np.asarray(a, float).T).astype(np.float32)


def domain_view(p, cfg: Config) -> dict:
    """What the model would see of the EEMs and the absorbance spectra with the domain settings of ``cfg`` (the minimum coverage, the ranges, how the points are taken, the
    basis of the EEM), without building a basis: the mean EEM of the included samples, every pixel of the instrument's grid marked 0 = not in the domain (not measured in
    enough samples: scatter bands, cut-out regions), 1 = in the domain but not taken (outside the ranges, or not kept), 2 = a point of the model; how the points were
    taken (``points``: the method asked and used, the share, the mean spacing, and for the adaptive placement the bend and the density along every axis); the number of
    points against the limit of the basis; the absorbance wavelengths taken; the cost of a fit (``cost``)."""
    from ..core.spec import MAX_PIXELS, MAX_PIXELS_TENSOR
    from . import cost as CO
    inp = {"variables": ["fluorescence"], "fluorescence": {"transform": "none", "min_coverage": float(cfg.min_coverage)}}
    fv = C.make_variables(p, inp)[0]
    included = set(p.included_ids())
    rows = [i for i, s in enumerate(fv.ids) if s in included]
    dom = fv.domain
    em, ex = (np.asarray(a, float) for a in dom.axes)
    obs = np.asarray(dom.obs, bool)
    gi = dom.grid_index()
    Y = np.asarray(fv.Y, float)[rows] if rows else np.zeros((0, dom.m))
    with np.errstate(all="ignore"):
        mean = dom.embed(np.nanmean(Y, axis=0) if rows else np.full(dom.m, np.nan))
    state = np.where(obs, 1, 0).astype(float)
    problem, how, pick = "", {}, None
    noise = cfg.point_noise()
    try:
        sel = D.eem_selection(Y, em, ex, gi, cfg.grid, cfg.em_range, cfg.ex_range, cfg.points, noise["eem"])
        ke, kx, how, pick, ie, ix = sel["ke"], sel["kx"], sel["how"], sel["pick"], sel["ie"], sel["ix"]
    except SpecError as exc:
        ke, kx, ie, ix, problem = np.zeros(0, int), np.zeros(0, int), np.zeros(0, int), np.zeros(0, int), str(exc)
    used = np.isin(gi[0], ke) & np.isin(gi[1], kx)
    state[gi[0][used], gi[1][used]] = 2
    n_points = int(used.sum())
    limit = MAX_PIXELS_TENSOR if cfg.eem_basis == "tensor" else MAX_PIXELS
    if not problem and n_points > limit:
        problem = D._too_many(n_points, limit, cfg.eem_basis, "steps" if cfg.legacy_points() else "points")
    elif not problem and n_points < 20:
        problem = (f"With {'these spacings' if cfg.legacy_points() else 'these settings'} and ranges the EEM has only {n_points} points: "
                   f"{'decrease the spacing' if cfg.legacy_points() else 'keep a larger share of the points'} or widen the ranges.")
    step = lambda a: float(np.median(np.diff(a))) if a.size > 1 else 0.0          # noqa: E731
    curves = None
    if pick and pick.get("bend") is not None:
        curves = {"em": em[ie], "ex": ex[ix], "bend_em": pick["bend"]["em"], "bend_ex": pick["bend"]["ex"], "density_em": pick["density"]["em"], "density_ex": pick["density"]["ex"]}
    out = {"n_samples": len(rows), "units": str(fv.units or ""), "em": em, "ex": ex, "em_full": [float(em.min()), float(em.max())], "ex_full": [float(ex.min()), float(ex.max())],
           "em_step": step(em), "ex_step": step(ex), "mean": _img(mean), "state": _img(state), "n_pixels_grid": int(em.size * ex.size), "n_domain": int(dom.m),
           "n_em": int(ke.size), "n_ex": int(kx.size), "em_kept": em[ke], "ex_kept": ex[kx], "n_points": n_points, "limit": limit,
           "limits": {"gp": MAX_PIXELS, "tensor": MAX_PIXELS_TENSOR}, "eem_basis": cfg.eem_basis, "min_coverage": float(cfg.min_coverage), "notes": list(fv.notes),
           "problem": problem, "points": how, "curves": curves, "absorbance": None}
    n_abs_points = 0
    if p.abs is not None:
        wl, A, ids = C.abs_matrix(p, True)
        wl = np.asarray(wl, float)
        n_abs = len(set(ids) & included)
        kx_axis = ex[kx] if kx.size else ex
        rng = cfg.abs_range or [float(np.min(kx_axis)), float(np.max(kx_axis))]
        pos = [i for i, s in enumerate(ids) if s in included]
        A = np.asarray(A, float)[pos] if pos else np.zeros((0, wl.size))
        with np.errstate(all="ignore"):
            amean = np.nanmean(A, axis=0) if pos else np.full(wl.size, np.nan)
        a_problem, a_how, a_curves, k = "", {}, None, np.zeros(0, int)
        try:
            asel = D.abs_selection(A, wl, cfg.grid, rng, cfg.points, noise["abs"])
            k, a_how = asel["k"], asel["how"]
            if asel["pick"] and asel["pick"].get("bend") is not None:
                a_curves = {"wl": wl[asel["inside"]], "bend": asel["pick"]["bend"], "density": asel["pick"]["density"]}
        except SpecError as exc:
            a_problem = str(exc)
        out["absorbance"] = {"available": n_abs > 0, "n": n_abs, "wl": wl, "mean": amean, "wl_full": [float(wl.min()), float(wl.max())], "wl_step": step(wl),
                             "range": [float(rng[0]), float(rng[1])], "from_excitation": cfg.abs_range is None, "n_kept": int(k.size), "kept": wl[k],
                             "points": a_how, "curves": a_curves, "problem": a_problem}
        if cfg.absorbance:
            n_abs_points = int(k.size)
    out["cost"] = CO.estimate(p, cfg, len(rows), n_points, n_abs_points)
    return out


def basis_preview(p, cfg: Config, n: int = 6) -> dict:
    """The first ``n`` basis functions of every measurement, as the model would build them for ``cfg`` (the same prepared data as /check): an EEM function as an image on the
    kept grid, an absorbance function as a curve; with the share of the prior variance each function carries (its eigenvalue over their sum)."""
    prepared = get_prepared(p, cfg)
    out = []
    for m, info in zip(prepared.modes, prepared.info):
        B = np.asarray(m.basis, float)
        k = int(min(n, B.shape[1]))
        two = len(info.axes) == 2
        var = (B ** 2 * np.asarray(m.weights, float).reshape(-1, 1)).sum(axis=0)          # the squared norm of every function: its prior variance (they are scaled by it)
        share = var / var.sum() if var.sum() > 0 else var
        funcs = [_img(info.embed(B[:, j])) if two else info.embed(B[:, j]).astype(float) for j in range(k)]
        out.append({"name": info.name, "two_d": two, "axes": [np.asarray(a, float) for a in info.axes], "n_basis": int(B.shape[1]), "captured": float(info.captured),
                    "lengthscales": list(info.lengthscales), "basis": info.basis_kind, "functions": funcs, "share": share[:k].tolist(), "at_cap": bool(info.at_cap),
                    "kernel": (info.choice or {}).get("kernel", "se"), "views": _views(m, info, prepared.ids, two)})
    return {"modes": out}


def _views(m, info, ids: list, two: bool) -> dict:
    """``gpchoice.views`` of a prepared mode, with the draws and the samples as images on the kept grid (EEM) or curves (absorbance)."""
    from ..core import gpchoice as G
    if not (info.choice or {}).get("kernel"):
        return {}
    Y = (np.asarray(m.data, float) * float(m.scale)).T                                    # the samples in their units (the model divides them by one number)
    v = G.views(Y, np.asarray(m.basis, float), info.axes, info.index, info.choice, info.spectrum, list(ids), vg_data=info.choice_data, weights=np.asarray(m.weights, float))
    shape = (lambda x: _img(info.embed(x))) if two else (lambda x: info.embed(x).astype(float))
    v["draws"] = [shape(x) for x in v["draws"]]
    v["samples"] = [shape(x) for x in v["samples"]]
    return v

"""The data of the open project as the models see them (``core.data``): the EEMs of the included samples as the Functional PCA reads them (no pre-treatment: the models need the
raw, non-negative scale), the absorbance spectra cleaned like the Corrections page does, the numeric covariates.  The last prepared data are kept (the basis takes seconds)."""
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
           "fluorescence": {"transform": "none", "min_coverage": 0.5}, "absorbance": {"transform": "none", "processed": True}}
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
    m1, i1, has1 = D.eem_mode(Y, dom.axes[0], dom.axes[1], dom.grid_index(), str(fv.units or ""), cfg.grid, cfg.basis)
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
        m2, i2, has2 = D.abs_mode(A, wl, cfg.grid, cfg.basis, rng)
        modes.append(m2)
        infos.append(i2)
        dropped += [(s, "no absorbance spectrum") for s, h, h1 in zip(ids, has2, has1) if h1 and not h]
        keep &= has2
    cov = None
    if cfg.covariates:
        vals = values_for(p, cfg.covariates, ids)
        cov, ok = D.covariates_from(vals, labels_of(p, cfg.covariates), cfg.covariates)
        dropped += [(s, "a covariate is missing") for s, k, kk in zip(ids, ok, keep) if kk and not k]
        keep &= ok
    if keep.sum() < 2:
        raise SpecError(f"Only {int(keep.sum())} sample(s) have what the model needs.")
    say(0.9, "Checking the bases")
    out = D.finish(ids, modes, infos, keep, cov, notes, dropped)
    say(1.0, "Data prepared")
    return out


def get_prepared(p, cfg: Config, progress=None) -> D.Prepared:
    key = C.request_key(p, cfg.input_key(), 0)
    return _CACHE.get(key, lambda: build(p, cfg, progress))


def forget() -> None:
    _CACHE.forget()

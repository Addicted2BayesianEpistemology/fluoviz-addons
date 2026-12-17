"""The comparison of a fit with a PARAFAC model of the project or with a table of component spectra (``GET`` / ``POST /{rid}/compare``; ``core/compare.py``), and what it needs of
FluoViz: the PARAFAC results of the project (``kind == "parafac"``: ``emission_loadings`` (J, F), ``excitation_loadings`` (I, F), ``em``, ``ex``) and the reader of tables of
component spectra of FluoViz's PARAFAC page (``_parse_component_table``: an OpenFluor model file, the older blocks, or the loadings CSV of that page)."""
from __future__ import annotations

import numpy as np
from fastapi import HTTPException

from ..core import compare as CP
from ..core import summaries as SM

MAX_TABLE = 5_000_000


def parafac_results(p) -> list[dict]:
    """The PARAFAC models of the project: ``[{id, title, nfac, n_em, n_ex, em_range, ex_range, stale}]``."""
    out = []
    for r in p.results.values():
        if r.kind != "parafac" or not isinstance(r.payload, dict) or "emission_loadings" not in r.payload:
            continue
        pl = r.payload
        em, ex = np.asarray(pl["em"], float), np.asarray(pl["ex"], float)
        out.append({"id": r.id, "title": r.title, "nfac": int(pl.get("nfac") or np.asarray(pl["emission_loadings"]).shape[1]), "n_em": int(em.size), "n_ex": int(ex.size),
                    "em_range": [float(em.min()), float(em.max())], "ex_range": [float(ex.min()), float(ex.max())], "stale": list(p.stale_parts(r))})
    return out


def parse_table(text: str) -> dict:
    """A table of component spectra, read by FluoViz's PARAFAC page reader: ``{emission (J, F), excitation (I, F), em, ex, names}``."""
    if not isinstance(text, str) or not text.strip():
        raise HTTPException(400, "Paste a table of component spectra (an OpenFluor model file, or the loadings CSV of the PARAFAC page).")
    if len(text) > MAX_TABLE:
        raise HTTPException(400, "That table is too large to be a table of component spectra (more than 5 MB of text).")
    from fluoviz.server.routers.parafac import _parse_component_table
    return _parse_component_table(text)


def reference(p, body: dict) -> dict:
    """The reference of a comparison from the request: ``{"parafac": rid}`` or ``{"table_text": ..., "table_name": ...}``."""
    rid = body.get("parafac")
    if rid:
        try:
            r = p.get_result(str(rid))
        except ValueError:
            raise HTTPException(404, f"There is no result '{rid}'.") from None
        if r.kind != "parafac" or "emission_loadings" not in (r.payload or {}):
            raise HTTPException(400, f"'{rid}' is not a PARAFAC model.")
        pl = r.payload
        B = np.asarray(pl["emission_loadings"], float)
        stale = list(p.stale_parts(r))
        note = (f"The PARAFAC model is outdated ({', '.join(stale)} changed since it was fitted); it is compared as it was stored." if stale else "")
        return {"B": B, "C": np.asarray(pl["excitation_loadings"], float), "em": np.asarray(pl["em"], float), "ex": np.asarray(pl["ex"], float),
                "names": [f"C{f + 1}" for f in range(B.shape[1])], "source": "parafac", "id": r.id, "title": r.title, "note": note}
    if body.get("table_text") is not None:
        t = parse_table(body.get("table_text"))
        names = [str(x) for x in (t.get("names") or [])]
        F = np.asarray(t["emission"]).shape[1]
        if len(names) != F:
            names = [f"Comp{f + 1}" for f in range(F)]
        return {"B": np.asarray(t["emission"], float), "C": np.asarray(t["excitation"], float), "em": np.asarray(t["em"], float), "ex": np.asarray(t["ex"], float),
                "names": names, "source": "table", "id": None, "title": str(body.get("table_name") or "pasted table")[:120], "note": ""}
    raise HTTPException(400, "Choose a PARAFAC model of the project ('parafac'), or paste a table of component spectra ('table_text').")


def eem_excitation(fit) -> np.ndarray:
    """The indices into BFP's excitation axis ``mu`` (the union of the excitation wavelengths of the EEM and the absorbance wavelengths) of the excitation wavelengths of the
    EEM: where the excitation spectrum was measured as excitation (1.4.0, audit item 4)."""
    return np.unique(np.asarray(fit.data_layout["ex_idx"], int).reshape(-1) - 1)


def compare(p, r, fit, body: dict) -> dict:
    """The comparison of the fluorescent classes of the fit ``r`` with the reference of the request (``core.compare``)."""
    ref = reference(p, body or {})
    nf = fit.K - fit.n_dark
    names = SM.class_names(fit)[:nf]
    empty = [bool(c.get("empty")) for c in (r.payload.get("classes") or [])][:nf] or [False] * nf
    try:
        if SM.is_bfp(fit):
            sp = fit.spectra(max_draws=SM.VIEW_DRAWS)
            exi = eem_excitation(fit)                                            # the excitation wavelengths of the EEM, not the absorbance-only ones of the axis mu
            u, v = SM.flat(sp["u"])[..., :nf], SM.flat(sp["v"])[:, exi][..., :nf]
            out = CP.compare_spectra(u, v, np.asarray(sp["emission"], float), np.asarray(sp["mu"], float)[exi], ref["B"], ref["C"], ref["em"], ref["ex"], names, ref["names"], empty)
        else:
            f = SM.flat(fit.surfaces(1, max_draws=SM.VIEW_DRAWS))[..., :nf]
            out = CP.compare_surfaces(f, np.asarray(fit.modes[0].coords, float), ref["B"], ref["C"], ref["em"], ref["ex"], names, ref["names"], empty,
                                      np.asarray(fit.modes[0].weights, float))
    except CP.CompareError as exc:
        raise HTTPException(400, str(exc)) from None
    out.update({"reference": {"source": ref["source"], "id": ref["id"], "title": ref["title"], "n_components": len(ref["names"]), "note": ref["note"]},
                "limits": {"same": CP.SAME, "similar": CP.SIMILAR}})
    out["n_draws"] = int(len(fit._index(SM.VIEW_DRAWS)) * fit.draws["lp__"].shape[0])
    return out

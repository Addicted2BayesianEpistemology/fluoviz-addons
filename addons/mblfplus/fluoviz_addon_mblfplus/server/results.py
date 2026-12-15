"""Finding a result ``mblfplus-N`` and its fit (decoded from the payload once, then kept on ``r.obj``)."""
from __future__ import annotations

from fastapi import HTTPException

from ..core import fitting as F

RESULT_KIND = "mblfplus"
SCAN_KIND = "mblfplus-scan"


def get_result(p, rid: str):
    try:
        r = p.get_result(rid)
    except ValueError:
        raise HTTPException(404, f"There is no result '{rid}' (it may have been deleted).") from None
    if r.kind != RESULT_KIND:
        raise HTTPException(400, f"'{rid}' is not a result of the non-negative latent classes.")
    return r


def get_scan(p, rid: str):
    try:
        r = p.get_result(rid)
    except ValueError:
        raise HTTPException(404, f"There is no scan '{rid}' (it may have been deleted).") from None
    if r.kind != SCAN_KIND:
        raise HTTPException(400, f"'{rid}' is not a scan of the numbers of classes.")
    return r


def fit_of(r):
    if r.obj is not None and hasattr(r.obj, "draws"):
        return r.obj
    try:
        fit = F.unpack((r.payload or {}).get("fitted"))
    except Exception as exc:                                                # noqa: BLE001 - a damaged or old result says so politely
        raise HTTPException(400, f"The fit of {r.id} cannot be read ({exc}). Use 'Fit again with the same settings'.") from None
    r.obj = fit
    return fit


def stale_words(p, r) -> str:
    """What changed since the result was made, in words ('' = nothing; ``common.results.stale_words``)."""
    from fluoviz_addon_common.results import stale_words as words
    return words(p, r)

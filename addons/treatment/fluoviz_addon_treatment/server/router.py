"""The API of the Treatment add-on, ``/api/addon/treatment/...`` (``docs/api.md`` says what every route takes and gives).

    GET  /choices                     the read-outs, the PARAFAC models and the absorbance range of the project
    GET  /levels?key=                 the values of a variable among the included samples
    POST /removals/check              the pairs a request would make (nothing is computed)
    POST /removals          (job)     the removals, saved as ``treatment-removals-N``
    POST /doses/check                 the bottles of every series
    POST /doses             (job)     the dose series, saved as ``treatment-doses-N``
    GET  /{page}/{rid}                a result for the page
    GET  /{page}/{rid}/export?what=   a CSV with its notes
"""
from __future__ import annotations

import csv
import io
from collections import Counter

import numpy as np
from fastapi import HTTPException
from fastapi.responses import Response

from fluoviz.server.analysis import project, result_public, save_result, start_job
from fluoviz.server.encoding import JsonRouter
from fluoviz.server.helpers import attachment_headers

from . import data, doses, removals
from .caveats import rows as note_rows
from .common import DOSES, REMOVALS, bad, get_result, natural

router = JsonRouter(prefix="/api/addon/treatment", tags=["treatment"])
PAGES = {"removals": (REMOVALS, removals), "doses": (DOSES, doses)}


@router.get("/choices")
def choices():
    return data.choices(project())


@router.get("/levels")
def levels(key: str):
    d = data.Data(project())
    n = Counter(v for v in d.levels(key) if v is not None)
    return {"key": key, "levels": [{"value": k, "n": n[k]} for k in sorted(n, key=natural)][:500], "n_levels": len(n), "n_missing": len(d.ids) - sum(n.values())}


@router.post("/removals/check")
def removals_check(body: dict):
    p = project()
    req = removals.parse(p, {**body, "readouts": body.get("readouts") or ["peak:T"]})
    P = removals.pairs(data.Data(p), req)
    return {"n_pairs": len(P["names"]), "pairs": P["names"][:200], "alone": P["alone"], "averaged": P["averaged"]}


@router.post("/removals")
def removals_run(body: dict):
    p = project()
    req = removals.parse(p, body)
    title = req["title"] or f"Removal {req['before']} → {req['after']}"

    def work(progress):
        progress(0.1, "Computing the removals")
        pl, var, info, ids, summary, sig = removals.run(p, req, progress)
        r = save_result(p, REMOVALS, title, req, pl, summary, sample_ids=ids, variables=var, var_info=info, data_sig=sig, rid=req["replace"])
        return {"rid": r.id}

    return start_job("treatment-removals-run", title, work)


@router.post("/doses/check")
def doses_check(body: dict):
    p = project()
    req = doses.parse(p, {**body, "readouts": body.get("readouts") or ["peak:T"]})
    S = doses.bottles(data.Data(p), req)
    return {"series": [{"name": s["name"], "n": len(s["index"]), "n_zero": int((s["dose"] == 0).sum()), "n_shared": s["shared"], "doses": np.unique(s["dose"][s["dose"] > 0]).tolist()} for s in S]}


@router.post("/doses")
def doses_run(body: dict):
    p = project()
    req = doses.parse(p, body)
    title = req["title"] or "Dose series"

    def work(progress):
        pl, var, info, ids, summary, sig = doses.run(p, req, progress)
        r = save_result(p, DOSES, title, req, pl, summary, sample_ids=ids, variables=var, var_info=info, data_sig=sig, rid=req["replace"])
        return {"rid": r.id}

    return start_job("treatment-doses-run", title, work)


def _page(page: str) -> tuple:
    if page not in PAGES:
        raise HTTPException(404, "There is no such page.")
    return PAGES[page]


@router.get("/{page}/{rid}")
def result(page: str, rid: str):
    kind, _ = _page(page)
    p = project()
    r = get_result(p, rid, kind)
    return {"result": result_public(p, r, with_payload=False), "payload": r.payload}


@router.get("/{page}/{rid}/export")
def export(page: str, rid: str, what: str):
    kind, mod = _page(page)
    p = project()
    r = get_result(p, rid, kind)
    header, rows = mod.table(r.payload, what)
    notes = note_rows(r.payload["caveats"]) + (doses.flag_rows(r.payload) if page == "doses" else [])
    if page == "removals" and r.payload["alone"]:
        notes.append({"subject": "Samples without a partner", "text": f"Left out: {removals.alone_text(r.payload)}.", "anchor": None})
    if p.stale_parts(r):
        notes.append({"subject": "", "text": "The data of the project changed after this result was computed.", "anchor": None})
    return with_notes(_csv(header, rows), f"{r.id}-{what}.csv", "text/csv", notes)


def _csv(header: list, rows: list) -> bytes:
    if not rows:
        bad("There is nothing to download: no read-out could be computed.")
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    for r in rows:
        w.writerow(["" if (isinstance(x, float) and not np.isfinite(x)) else x for x in r])
    return buf.getvalue().encode("utf-8")


def with_notes(content: bytes, name: str, media: str, notes: list) -> Response:
    """The download with its notes beside it (``<name>_notes.txt``); a FluoViz without the notes mechanism gets the file alone."""
    try:
        from fluoviz.server.helpers import table_response
    except ImportError:
        return Response(content, media_type=media, headers=attachment_headers(name))
    return table_response(content, name, media, notes or None)

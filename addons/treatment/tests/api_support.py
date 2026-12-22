"""Helpers of the API tests: an app with the add-on loaded by the framework, a project with the synthetic treatment data, jobs."""
from __future__ import annotations

import base64
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import synth as Y
from fluoviz.server.app import create_app
from fluoviz.server.state import reset_state

ADDON = Path(__file__).resolve().parents[1]
BASE = "/api/addon/treatment"


def make_app(workspace: Path):
    saved = os.environ.get("FLUOVIZ_ADDONS_DEV")
    os.environ["FLUOVIZ_ADDONS_DEV"] = os.pathsep.join([str(ADDON), str(ADDON.parent / "common")])
    try:
        S = reset_state(workspace)
        app = create_app()
    finally:
        if saved is None:
            os.environ.pop("FLUOVIZ_ADDONS_DEV", None)
        else:
            os.environ["FLUOVIZ_ADDONS_DEV"] = saved
    a = app.state.addons.addons.get("treatment")
    assert a is not None and a.active, getattr(a, "error", "the add-on did not start")
    return S, app


def load_project(S, noise: float = 0.01) -> np.ndarray:
    """The two data sets in one project: 16 pairs before and after a step, and three dilutions of one water with twelve bottles each.  Returns the amounts."""
    a1, m1 = Y.treatment()
    a2, m2 = Y.series(Y.DILUTIONS, ("1:4", "1:2", "1:1"))
    am, meta = np.vstack([a1, a2]), pd.concat([m1, m2])
    ids = list(meta.index)
    p = S.project
    p.set_eem(Y.eems(am, noise), Y.EX, Y.EM, ids)
    p.set_absorbance(Y.WL, Y.absorb(am), ids)
    p.merge_metadata(meta)
    return am


def decode(o):
    if isinstance(o, dict):
        if "$nd" in o:
            dt = {"f4": "<f4", "i4": "<i4", "u1": "u1"}[o["$nd"]]
            return np.frombuffer(base64.b64decode(o["b64"]), dtype=dt).reshape(o["shape"])
        return {k: decode(v) for k, v in o.items()}
    return [decode(v) for v in o] if isinstance(o, list) else o


def run_job(c, url, body, timeout=300):
    r = c.post(url, json=body)
    assert r.status_code == 200, r.text
    jid = r.json()["job_id"]
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = c.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "error", "cancelled"):
            return j
        time.sleep(0.05)
    raise AssertionError("the job did not finish")


def done(c, url, body, timeout=300):
    j = run_job(c, url, body, timeout)
    assert j["status"] == "done", j.get("error")
    return j["result"]


def notes_of(r) -> str:
    """The notes that travel beside a download."""
    from fluoviz.core.caveats import NOTES_HEADER
    return base64.b64decode(r.headers.get(NOTES_HEADER, "")).decode("utf-8")

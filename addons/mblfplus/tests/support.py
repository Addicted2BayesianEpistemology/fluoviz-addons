"""Helpers of the tests: a small synthetic project (two non-negative classes, one of them removed by a treatment covariate, absorbance spectra), an app with the add-on wired in,
jobs, decoding of typed arrays, and whether a Stan engine is available."""
from __future__ import annotations

import base64
import logging
import os
import time
from pathlib import Path

import numpy as np

ADDON = Path(__file__).resolve().parents[1]
BASE = "/api/addon/mblfplus"
EM = np.arange(300.0, 521.0, 10.0)
EX = np.arange(250.0, 401.0, 10.0)
ABS_WL = np.arange(240.0, 501.0, 5.0)


def _g(x, c, w):
    return np.exp(-0.5 * ((x - c) / w) ** 2)


def project_data(n: int = 24, seed: int = 0):
    """EEMs ``(n, n_em, n_ex)`` of two classes (NaN below the Rayleigh line), with a floor-plus-proportional noise; absorbance spectra driven by the same concentrations; metadata
    ``dose`` (0 / 1: the treatment removes 60 % of class 2) and ``site``."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    dose = (np.arange(n) % 2).astype(float)
    conc = rng.lognormal(0.0, 0.3, size=(n, 2))
    conc[:, 1] *= np.where(dose == 1, 0.4, 1.0)
    S = [np.outer(_g(EM, 450, 45), _g(EX, 270, 30)), np.outer(_g(EM, 345, 30), _g(EX, 280, 25))]
    X = np.einsum("nk,kmp->nmp", conc, np.stack(S))
    sd = (0.01 ** 0.6 + (0.03 * np.abs(X)) ** 0.6) ** (1 / 0.6)
    X = X + sd * rng.standard_normal(X.shape)
    X[:, EM[:, None] < EX[None, :] + 10.0] = np.nan
    shapes = np.stack([_g(ABS_WL, 270, 40), _g(ABS_WL, 280, 30)], axis=1)
    A = conc @ shapes.T * 0.05 + 0.005 + 0.0003 * rng.standard_normal((n, ABS_WL.size))
    ids = [f"S{i:02d}" for i in range(n)]
    meta = pd.DataFrame({"dose": dose, "site": np.where(np.arange(n) % 3 == 0, "a", "b")}, index=ids)
    return X, A, ids, meta


def engine_reason() -> str | None:
    from fluoviz_addon_mblfplus.core import engine as E
    if not os.environ.get("FLUOVIZ_MBLFPLUS_ENGINE"):
        return "no Stan engine for the tests: set FLUOVIZ_MBLFPLUS_ENGINE to a conda environment with cmdstan, cmdstanpy, numpy and scipy"
    eng = E.locate(Path("."))
    return None if eng.state == "ready" else eng.message


class FakeAPI:
    def __init__(self, app, data_dir: Path):
        self.app = app
        self.id, self.version = "mblfplus", "1.0.0"
        self.dir, self.web_dir, self.data_dir = ADDON, ADDON / "web", data_dir
        self.log = logging.getLogger("test.addon")
        self.result_kinds = []

    def add_router(self, router):
        assert router.prefix.startswith(f"/api/addon/{self.id}")
        self.app.include_router(router)

    def add_result_kind(self, kind, noun, saveable=False):
        self.result_kinds.append((kind, noun, saveable))

    def add_saved_kind(self, kind, label, applier, result_kinds=(), freezer=None):
        from fluoviz_addon_common.kinds import register_standalone
        register_standalone(kind, label, applier, freezer, result_kinds[0] if result_kinds else None)


def forget_kind() -> None:
    """The saved-model kind of an earlier app of the same test process is forgotten: the next app registers it again."""
    from fluoviz.analysis.frozen import KINDS
    from fluoviz.server import saved_kinds
    KINDS.pop("mblfplus", None)
    saved_kinds.FREEZERS.pop("mblfplus", None)
    saved_kinds.SAVEABLE_LABELS.pop("mblfplus", None)


def make_app(workspace: Path, loader: bool = True):
    from fluoviz.server.app import create_app
    from fluoviz.server.state import reset_state
    forget_kind()
    saved = os.environ.get("FLUOVIZ_ADDONS_DEV")
    if loader:
        os.environ["FLUOVIZ_ADDONS_DEV"] = os.pathsep.join([str(ADDON), str(ADDON.parent / "common")])
    else:
        os.environ.pop("FLUOVIZ_ADDONS_DEV", None)
    try:
        S = reset_state(workspace)
        app = create_app()
    finally:
        if saved is None:
            os.environ.pop("FLUOVIZ_ADDONS_DEV", None)
        else:
            os.environ["FLUOVIZ_ADDONS_DEV"] = saved
    reg = getattr(app.state, "addons", None)
    active = bool(reg and getattr(reg.addons.get("mblfplus"), "active", False))
    if not active:
        import fluoviz_addon_mblfplus as addon
        addon.register(FakeAPI(app, workspace / "_mblfplus_data"))
    return S, app, active


def load_project(S, n: int = 24, seed: int = 0):
    X, A, ids, meta = project_data(n, seed)
    p = S.project
    p.set_eem(X, EX, EM, ids)
    A = A.copy()
    A[3] = np.nan                                                        # one sample without an absorbance spectrum
    p.set_absorbance(ABS_WL, A, ids)
    p.merge_metadata(meta)
    return X, A, ids, meta


def decode(o):
    if isinstance(o, dict):
        if "$nd" in o:
            dt = {"f4": "<f4", "i4": "<i4", "u1": "u1", "f8": "<f8"}[o["$nd"]]
            return np.frombuffer(base64.b64decode(o["b64"]), dtype=dt).reshape(o["shape"])
        return {k: decode(v) for k, v in o.items()}
    if isinstance(o, list):
        if o and all((isinstance(v, (int, float)) and not isinstance(v, bool)) or v is None for v in o):
            return np.array([np.nan if v is None else v for v in o], float)
        return [decode(v) for v in o]
    return o


def run_job(c, url, body, timeout=1800):
    r = c.post(url, json=body)
    assert r.status_code == 200, r.text
    jid = r.json()["job_id"]
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = c.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "error", "cancelled"):
            return j
        time.sleep(0.2)
    raise AssertionError("the job did not finish")

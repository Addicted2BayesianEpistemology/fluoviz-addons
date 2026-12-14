"""The API of the add-on in FluoViz's app (the framework's loader with FLUOVIZ_ADDONS_DEV).  The fits need a Stan engine (``FLUOVIZ_MBLFPLUS_ENGINE``) and are skipped without one."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from support import BASE, decode, engine_reason, load_project, make_app, run_job

QUICK = {"chains": 2, "warmup": 150, "draws": 100, "keep": 200}


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    ws = tmp_path_factory.mktemp("ws")
    S, app, active = make_app(ws)
    c = TestClient(app)
    load_project(S, n=16)
    return S, c, active


def test_loaded_by_the_framework(env):
    S, c, active = env
    assert active, "the add-on was not loaded by FluoViz's add-on framework"


def test_defaults_and_check(env):
    S, c, _ = env
    d = c.get(f"{BASE}/defaults").json()
    assert d["n_samples"] == 16 and d["absorbance"]["available"]
    assert [m["key"] for m in d["covariates"]] == ["meta:dose"]                    # numbers only
    r = c.post(f"{BASE}/check", json={"input": {"absorbance": True, "covariates": ["meta:dose"]}})
    assert r.status_code == 200, r.text
    ck = r.json()
    assert ck["n_samples"] == 15                                                  # one sample has no absorbance spectrum
    assert [m["name"] for m in ck["modes"]] == ["fluorescence", "absorbance"]
    assert ["S03", "no absorbance spectrum"] in ck["dropped"]
    assert all(a["adequate"] for a in ck["adequacy"]), ck["adequacy"]
    bad = c.post(f"{BASE}/check", json={"model": {"n_dark": 2}})
    assert bad.status_code == 400 and "Dark classes" in bad.json()["error"]["message"]


def test_fit_is_refused_without_an_engine(env, monkeypatch):
    S, c, _ = env
    if engine_reason() is None:
        pytest.skip("an engine is available")
    r = c.post(f"{BASE}/fit", json={})
    assert r.status_code == 400


def _fit(c, body):
    j = run_job(c, f"{BASE}/fit", body)
    assert j["status"] == "done", j.get("error")
    return j["result"]["rid"]


@pytest.mark.slow
@pytest.mark.skipif(engine_reason() is not None, reason=str(engine_reason()))
def test_mvtblf_plus_fit_with_absorbance_and_a_covariate(env):
    S, c, _ = env
    rid = _fit(c, {"model": {"kind": "mvtblf_plus", "K": 2}, "sampler": QUICK, "input": {"absorbance": True, "covariates": ["meta:dose"]}, "seed": 3})
    res = c.get(f"{BASE}/{rid}").json()
    pl = decode(res["payload"])
    assert "fitted" not in pl and len(pl["classes"]) == 2
    assert np.asarray(pl["classes"][0]["modes"][0]["median"], float).shape == (16, 23)                # (n_ex, n_em) for the browser
    assert np.asarray(pl["scores"]["median"]).shape == (15, 2)
    cov = pl["covariates"][0]
    ratios = sorted(r_["ratio"]["median"] for r_ in cov["classes"])
    assert ratios[0] < 0.75, cov                                                 # one class is removed by the treatment (true ratio 0.4)
    for r_ in cov["classes"]:
        assert r_["feasible_low"] <= r_["ratio"]["median"] * 1.5
    assert {n["name"] for n in pl["noise"]} == {"fluorescence", "absorbance"}
    assert pl["diagnostics"]["verdict"]["level"] in ("ok", "warn", "bad")
    ids = {cv["id"] for cv in pl["caveats"]}
    assert {"feasible-range", "not-identification"} <= ids
    p = S.project
    r = p.get_result(rid)
    assert "mblfplus_c1" in r.variables and np.isfinite(r.variables["mblfplus_misfit"]).all()
    sm = c.get(f"{BASE}/{rid}/sample/S05").json()
    smd = decode(sm)
    assert np.asarray(smd["modes"][0]["data"], float).shape == (16, 23) and len(smd["modes"][0]["parts"]) == 2
    ex = c.get(f"{BASE}/{rid}/export")
    assert ex.status_code == 200 and b"Class 1 (median)" in ex.content
    r.obj = None                                                                 # as after the project was opened again: the fit is read from the payload
    assert c.get(f"{BASE}/{rid}/sample/S05").status_code == 200


@pytest.mark.slow
@pytest.mark.skipif(engine_reason() is not None, reason=str(engine_reason()))
def test_bfp_fit(env):
    S, c, _ = env
    rid = _fit(c, {"model": {"kind": "bfp", "K": 2}, "sampler": QUICK, "input": {"absorbance": True}, "seed": 4})
    pl = decode(c.get(f"{BASE}/{rid}").json()["payload"])
    k = pl["classes"][0]
    assert len(k["emission"]["median"]) == 23 and "yield" in k

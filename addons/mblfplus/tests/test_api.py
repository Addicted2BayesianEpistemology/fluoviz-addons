"""The API of the add-on in FluoViz's app (the framework's loader with FLUOVIZ_ADDONS_DEV).  The real fits need a Stan engine (``FLUOVIZ_MBLFPLUS_ENGINE``) and are skipped
without one; the routes after a fit are also tested without Stan, on a fit whose draws are made up (``fakefit.py``)."""
import json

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
    assert ck["adequacy"][1]["adequate"], ck["adequacy"]                          # 1.4.0: the basis is raised until it resolves the samples
    assert not [x for x in ck["suggest"] if x["key"] == "energy_abs"]
    old = {"input": {"absorbance": True, "covariates": ["meta:dose"], "basis": {"scale": "data"}}}                 # the data scale of 1.3.0
    ck = c.post(f"{BASE}/check", json=old).json()
    assert ck["adequacy"][0]["adequate"], ck["adequacy"]                          # the EEM at the paper's 0.1 %
    sg = {x["key"]: x["value"] for x in ck["suggest"]}                              # the clean absorbance needs a smaller share: offered, not applied
    assert not ck["adequacy"][1]["adequate"] and "energy_abs" in sg
    ck = c.post(f"{BASE}/check", json={"input": {"absorbance": True, "covariates": ["meta:dose"], "basis": {"energy_abs": sg["energy_abs"]}}}).json()   # no scale: as before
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
        assert r_["feasible_low_band"]["q05"] <= r_["feasible_low"] <= r_["feasible_low_band"]["q95"] and r_["sets"] in ("data", "prior", "both")
    assert pl["use"]["K"] == 2 and np.asarray(pl["correlation"]["mean"]).shape == (2, 2)
    assert all(0 <= c_["size_share"]["q05"] <= c_["size_share"]["q95"] <= 1 for c_ in pl["classes"])
    v = pl["versions"]
    assert v["cmdstan"] and v["mblfplus"] == "0.2.0" and v["seed"] == 3 and pl["sampler"]["keep"] == QUICK.get("keep", 400)
    assert "MvtBLF+" in c.get(f"{BASE}/{rid}/methods").json()["text"]
    assert S.project.get_result(rid).payload.get("component_images") is not None
    assert {n["name"] for n in pl["noise"]} == {"fluorescence", "absorbance"}
    lo = pl["loo"]                                                                # the leave-one-out, computed in the engine (review item 13)
    assert lo and not lo.get("error") and len(lo["pointwise"]) == 15 and np.isfinite(lo["elpd"]) and lo["se"] > 0 and 0 <= lo["n_bad"] <= 15
    r = S.project.get_result(rid)
    assert np.allclose(r.variables["mblfplus_loo"], lo["per_value"]) and r.var_info["mblfplus_pareto_k"]["units"] and pl["chains"]["n_chains"] == 2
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
    rid = _fit(c, {"model": {"kind": "bfp", "K": 2, "slack": True, "deviation": True}, "sampler": QUICK, "input": {"absorbance": True}, "seed": 4})
    pl = decode(c.get(f"{BASE}/{rid}").json()["payload"])
    k = pl["classes"][0]
    assert len(k["emission"]["median"]) == 23 and "yield" in k
    assert k["slack_verdict"]["level"] in ("one", "group", "undecided") and k["sigma_r"]["median"] > 0
    assert len(k["deviation"]["median"]) == len(k["deviation"]["x"]) > 0 and pl["deviation"]["sigma_h"]["median"] > 0
    for what in ("spectra", "draws"):
        assert c.get(f"{BASE}/{rid}/export", params={"what": what}).status_code == 200


# ----------------------------------------------------------------------------- 1.1.0, without Stan: a fit with made-up draws goes through the whole job
@pytest.fixture()
def fake_engine(monkeypatch):
    """The engine is "ready" and ``fitting.run`` returns a fit with made-up draws (``fakefit.py``)."""
    from fakefit import fake_fit
    from fluoviz_addon_mblfplus.core import engine as E
    from fluoviz_addon_mblfplus.core import fitting as F
    ready = E.Engine("ready", None, None, "ready (test)", "given")
    monkeypatch.setattr(E, "locate", lambda *a, **k: ready)
    monkeypatch.setattr(F, "run", lambda prepared, cfg, data_dir, progress=None: fake_fit(prepared, cfg, empty=cfg.K >= 3))
    return ready


def test_manifest_and_framework_hooks(env):
    S, c, active = env
    from support import ADDON
    m = json.loads((ADDON / "manifest.json").read_text())
    assert m["libraries_in_server"] is False and m["version"] == "1.4.0" and m["conda"] == {"all": []}
    import fluoviz_addon_mblfplus as addon
    assert addon.__version__ == m["version"]
    if active:
        reg = c.app.state.addons
        a = reg.addons["mblfplus"]
        assert any(getattr(f, "__name__", "") == "stop_jobs" for f in a.callbacks), a.callbacks        # api.on_remove(stop_jobs)


def test_defaults_recommend_a_request(env):
    S, c, _ = env
    d = c.get(f"{BASE}/defaults").json()
    rec = d["recommended"]
    assert rec["model"]["kind"] == "mvtblf_plus" and rec["model"]["K"] == 2 and rec["sampler"]["preset"] == "quick" and rec["input"]["absorbance"] is True
    assert rec["input"]["covariates"] == []
    assert set(d["noise_priors"]) == {"fluorescence", "absorbance"} and d["noise_priors"]["fluorescence"]["cv"]["default"] == 0.03
    assert d["bfp"]["slack_scale"]["default"] == 0.25 and d["bfp"]["emission_lengthscale"]["default"] is None and {"lkj_eta", "b_size", "nu"} <= set(d["priors"])
    assert rec["input"]["basis"]["kernel"] == "auto" and rec["input"]["basis"]["lengths"] == "auto" and rec["input"]["basis"]["n_basis"] is None
    auto = c.post(f"{BASE}/check", json=rec).json()                                            # 1.2.0: the kernel and length-scales chosen from the data
    fa = next(m for m in auto["modes"] if m["name"] == "fluorescence")
    assert fa["choice"]["kernel_source"] == "chosen" and fa["choice"]["scale"] == "latent" and fa["choice"]["truncation"]["source"] in ("rule", "samples", "cap")
    assert fa["n_basis"] >= fa["choice"]["truncation"]["rule"] and fa["at_cap"] == (fa["choice"]["truncation"]["source"] == "cap")
    rec = json.loads(json.dumps(rec))
    rec["input"]["basis"].update(kernel="se", lengths="given")                                  # the length-scales of 1.1.0, given
    r = c.post(f"{BASE}/check", json=rec)
    assert r.status_code == 200, r.text
    ck = r.json()
    sg = [x for x in ck["suggest"] if x["key"] == "max_basis"]
    assert sg and 60 < sg[0]["value"] <= d["safe_basis"], ck["suggest"]                       # with them the EEM basis stops at 60 functions on these data
    fl = next(m for m in ck["modes"] if m["name"] == "fluorescence")
    assert fl["at_cap"] and fl["needed"] == sg[0]["value"]
    raised = json.loads(json.dumps(rec))
    raised["input"]["basis"]["max_basis"] = sg[0]["value"]
    ck2 = c.post(f"{BASE}/check", json=raised).json()
    assert not [x for x in ck2["suggest"] if x["key"] == "max_basis"] and next(m for m in ck2["modes"] if m["name"] == "fluorescence")["n_basis"] == sg[0]["value"]
    bad = c.post(f"{BASE}/check", json={"model": {"kind": "bfp", "deviation": True}})
    assert bad.status_code == 400 and "Kasha" in bad.json()["error"]["message"]


def _fake_fit(c, body):
    j = run_job(c, f"{BASE}/fit", body, timeout=300)
    assert j["status"] == "done", j.get("error")
    return j["result"]["rid"]


def test_a_fit_without_stan_and_its_routes(env, fake_engine):
    S, c, _ = env
    rid = _fake_fit(c, {"model": {"kind": "mvtblf_plus", "K": 3, "n_dark": 1}, "sampler": {"preset": "quick", "keep": 100}, "input": {"absorbance": True, "covariates": ["meta:dose"]}, "seed": 7})
    res = c.get(f"{BASE}/{rid}").json()
    pl = decode(res["payload"])
    assert res["stale_words"] == "" and "fitted" not in pl and "component_images" not in pl
    assert pl["sampler"]["keep"] == 100 and pl["versions"]["seed"] == 7 and pl["versions"]["addon"] == "1.4.0" and pl["versions"]["fluoviz"]
    assert pl["use"]["used"] == 2 and pl["classes"][2]["empty"] and pl["classes"][3]["mean_score"]["units"] == "absorbance"
    assert np.asarray(pl["correlation"]["mean"]).shape == (4, 4)
    assert all(a["n_basis"] > 0 and a["n_points"] > 0 for a in pl["adequacy"])
    r = S.project.get_result(rid)
    ci = r.payload["component_images"]
    assert ci["score_vars"] == ["mblfplus_c1", "mblfplus_c2", "mblfplus_c3"] and np.asarray(ci["images"]).shape[0] == 3
    from fluoviz.server.analysis import result_component_images
    assert result_component_images(r) is not None
    cat = {e["key"]: e for e in S.project.variable_catalogue()}
    assert cat[f"res:{rid}:mblfplus_c1"].get("units") and cat[f"res:{rid}:mblfplus_d1"]["units"] == "absorbance"
    m = c.get(f"{BASE}/{rid}/methods").json()
    assert "MvtBLF+" in m["text"] and "2 of the 3" in m["text"] and any("Carpenter" in x for x in m["references"])
    sizes = {}
    for what, fmt in [("scores", None), ("classes", "csv"), ("classes", "npz"), ("covariates", None), ("noise", None), ("diagnostics", None), ("samples", "npz"),
                      ("samples", "csv"), ("draws", None)]:
        q = {"what": what} | ({"format": fmt} if fmt else {})
        e = c.get(f"{BASE}/{rid}/export", params=q)
        assert e.status_code == 200, (what, fmt, e.text[:300])
        notes = e.headers.get("x-fluoviz-notes")
        assert notes, (what, "no notes")
        sizes[(what, fmt)] = len(e.content)
        if what == "scores":
            assert b"Class 1 (median)" in e.content
            import base64
            txt = base64.b64decode(notes).decode("utf-8") if not notes.startswith("{") else notes
            assert "Units:" in txt and "feasible" in txt.lower()
        if what == "classes" and fmt == "csv":
            head = e.content.decode().splitlines()
            assert head[0].startswith("class,measurement,emission_nm") and any('"absorbance"' in x for x in head[1:])
        if what == "covariates":
            assert b"feasible low q05" in e.content and b"what sets the interval" in e.content
        if what == "draws":
            import io
            import zipfile
            z = zipfile.ZipFile(io.BytesIO(e.content))
            names = z.namelist()
            assert f"{rid}_fit/fit.json" in names and f"{rid}_fit/fit.npz" in names and f"{rid}_fit/README.txt" in names
            import tempfile
            from pathlib import Path
            import mblfplus as mp
            with tempfile.TemporaryDirectory() as tmp:
                z.extractall(tmp)
                back = mp.MvtBLFPlus.load(Path(tmp) / f"{rid}_fit")
                assert back.K == 4 and back.draws["Lambda"].shape[1] > 0
        if what == "samples" and fmt == "npz":
            import io
            with np.load(io.BytesIO(e.content)) as z:
                assert z["fluorescence_fitted"].shape[0] == len(pl["scores"]["ids"]) and "absorbance_residual" in z.files
    assert c.get(f"{BASE}/{rid}/export", params={"what": "spectra"}).status_code == 400           # not BFP
    assert c.get(f"{BASE}/{rid}/export", params={"what": "nothing"}).status_code == 400
    assert c.get(f"{BASE}/{rid}/export", params={"what": "draws", "format": "csv"}).status_code == 400
    # the data change: the result says what changed
    p = S.project
    sid = p.included_ids()[0]
    p.set_excluded([sid], True)
    try:
        res2 = c.get(f"{BASE}/{rid}").json()
        assert p.stale_parts(r) and res2["stale_words"] and "sample" in res2["stale_words"].lower(), res2["stale_words"]
    finally:
        p.set_excluded([sid], False)


def test_a_bfp_fit_without_stan_exports_its_spectra(env, fake_engine):
    S, c, _ = env
    rid = _fake_fit(c, {"model": {"kind": "bfp", "K": 2, "slack": True, "deviation": True}, "sampler": {"preset": "quick"}, "input": {"absorbance": True}})
    pl = decode(c.get(f"{BASE}/{rid}").json()["payload"])
    k = pl["classes"][0]
    assert k["slack_verdict"]["level"] in ("one", "group", "undecided") and "deviation" in k and pl["deviation"]["sigma_h"]["median"] > 0
    e = c.get(f"{BASE}/{rid}/export", params={"what": "spectra"})
    assert e.status_code == 200 and b"emission" in e.content and b"deviation h" in e.content and b"slack share" in e.content
    assert c.get(f"{BASE}/{rid}/export", params={"what": "spectra", "format": "npz"}).status_code == 200
    m = c.get(f"{BASE}/{rid}/methods").json()
    assert "Kasha-Vavilov" in m["text"] and any("Harshman" in x for x in m["references"])


def test_a_failed_fit_says_why_and_keeps_its_report(env, monkeypatch):
    S, c, _ = env
    from fluoviz_addon_mblfplus.core import engine as E
    ready = E.Engine("ready", None, None, "ready (test)", "given")
    monkeypatch.setattr(E, "locate", lambda *a, **k: ready)

    def boom(eng, data_dir, job, progress=None):
        (job / "error.json").write_text(json.dumps({"message": "The fit failed: the chains stopped", "detail": "Traceback (most recent call last):\nRuntimeError: Error in chain 1"}))
        raise E.EngineError("The fit failed: the chains stopped", "Traceback (most recent call last):\nRuntimeError: Error in chain 1")

    monkeypatch.setattr(E, "run_job", boom)
    j = run_job(c, f"{BASE}/fit", {"sampler": {"preset": "quick"}, "input": {"absorbance": True}}, timeout=300)
    assert j["status"] == "error" and "Technical detail: RuntimeError: Error in chain 1" in j["error"] and "failed-" in j["error"]
    import re
    path = re.search(r"kept in (\S+\.json)", j["error"]).group(1)
    from pathlib import Path
    rep = json.loads(Path(path).read_text())
    assert rep["input.json"]["kind"] == "mvtblf_plus"
    Path(path).unlink()


def test_stop_jobs_cancels_the_running_fits(env):
    from fluoviz.server.state import get_state
    from fluoviz_addon_mblfplus.server import router as R
    import threading
    import time
    started = threading.Event()

    def slow(progress):
        started.set()
        for _ in range(200):
            progress.check() if hasattr(progress, "check") else None
            time.sleep(0.05)
        return {}

    job = get_state().jobs.submit("mblfplus-fit", "test", slow)
    started.wait(5)
    R.stop_jobs()
    for _ in range(100):
        if job.status in ("cancelled", "done", "error"):
            break
        time.sleep(0.05)
    assert job.status == "cancelled"


# ----------------------------------------------------------------------------- review items 11 to 13: the scan and the leave-one-out, without Stan
SHIFT = {1: -60.0, 2: 0.0, 3: 0.5}


@pytest.fixture()
def fake_scan_engine(monkeypatch):
    """The engine is "ready"; every fit has made-up draws and a made-up leave-one-out whose level depends on the number of classes (2 classes are as good as 3)."""
    from fakefit import fake_fit
    from fluoviz_addon_mblfplus.core import engine as E
    from fluoviz_addon_mblfplus.core import fitting as F
    ready = E.Engine("ready", None, None, "ready (test)", "given")
    calls = []

    def run(prepared, cfg, data_dir, progress=None):
        calls.append((cfg.kind, cfg.K, cfg.seed, cfg.loo))
        if progress is not None:
            progress(0.5, "sampling")
        return fake_fit(prepared, cfg, seed=10 * cfg.K + (cfg.seed if cfg.kind == "mvtblf_plus" else 0), loo_shift=SHIFT[cfg.K] - (5.0 if cfg.kind == "bfp" else 0.0),
                        empty=cfg.K >= 3)

    monkeypatch.setattr(E, "locate", lambda *a, **k: ready)
    monkeypatch.setattr(F, "run", run)
    return calls


def test_a_scan_without_stan_is_saved_as_its_own_result(env, fake_scan_engine):
    S, c, _ = env
    body = {"request": {"model": {"K": 2}, "sampler": {"preset": "quick"}, "input": {"absorbance": True}, "seed": 4}, "kinds": ["mvtblf_plus", "bfp"], "K_min": 1, "K_max": 2,
            "seeds": 2}
    j = run_job(c, f"{BASE}/scan", body, timeout=300)
    assert j["status"] == "done", j.get("error")
    assert [x[:3] for x in fake_scan_engine] == [("bfp", 1, 4), ("bfp", 1, 5), ("mvtblf_plus", 1, 4), ("mvtblf_plus", 1, 5), ("bfp", 2, 4), ("bfp", 2, 5),
                                                ("mvtblf_plus", 2, 4), ("mvtblf_plus", 2, 5)]
    assert all(x[3] for x in fake_scan_engine)                                      # the leave-one-out of every fit
    rid = j["result"]["rid"]
    assert rid.startswith("mblfplus-scan-")
    r = S.project.get_result(rid)
    assert r.kind == "mblfplus-scan" and not r.variables and r.params["K_max"] == 2 and r.params["request"]["seed"] == 4
    listed = c.get("/api/results", params={"kind": "mblfplus-scan"}).json()["results"]
    assert [x["id"] for x in listed] == [rid]
    assert rid not in [x["id"] for x in c.get("/api/results", params={"kind": "mblfplus"}).json()["results"]]
    res = c.get(f"{BASE}/scan/{rid}").json()
    pl = decode(res["payload"])
    assert res["stale_words"] == "" and [x["key"] for x in pl["rows"]] == ["bfp-1", "mvtblf_plus-1", "bfp-2", "mvtblf_plus-2"]
    row = next(x for x in pl["rows"] if x["key"] == "mvtblf_plus-2")
    assert row["loo"]["n_bad"] == 1 and len(row["loo"]["pointwise"]) == pl["n_samples"] and row["use"]["K"] == 2 and row["feasible"]["median"] >= 0
    assert row["seeds"]["n_fits"] == 2 and row["seeds"]["level"] in ("warning", "critical")             # other made-up shapes with the other seed
    bfp = next(x for x in pl["rows"] if x["key"] == "bfp-2")
    assert bfp["seeds"]["level"] == "good" and bfp["other_seeds"][0]["seed"] == 5                       # the same made-up shapes with both seeds
    ch = pl["choice"]
    assert ch["best"] == "mvtblf_plus-2" and ch["chosen"] in ("bfp-2", "mvtblf_plus-2") and row["compare"]["elpd_diff"] == 0
    items = {i["id"]: i for i in pl["checks"]["items"]}
    assert {"converged", "choice", "simpler", "pareto", "used", "chains", "seeds", "feasible"} <= set(items)
    assert items["simpler"]["status"] == "good" and pl["checks"]["verdict"]["text"]
    assert pl["loo"]["max_draws"] > 0 and pl["sampler"]["chains"] == 2
    e = c.get(f"{BASE}/scan/{rid}/export")
    assert e.status_code == 200 and e.content.decode().splitlines()[0].startswith("model,fluorescent classes") and e.headers.get("x-fluoviz-notes")
    assert len(e.content.decode().splitlines()) == 5
    assert c.get(f"{BASE}/scan/mblfplus-1").status_code in (400, 404)
    assert c.get(f"{BASE}/{rid}").status_code == 400                                 # not a fitted model


def test_a_scan_is_refused_plainly(env, fake_scan_engine):
    S, c, _ = env
    r = c.post(f"{BASE}/scan", json={"kinds": ["mvtblf_plus", "bfp"], "K_min": 1, "K_max": 5, "seeds": 3})
    assert r.status_code == 400 and "at most 20" in r.json()["error"]["message"]
    r = c.post(f"{BASE}/scan", json={"K_min": 3, "K_max": 1})
    assert r.status_code == 400 and "at least the smallest" in r.json()["error"]["message"]
    r = c.post(f"{BASE}/scan", json={"request": {"model": {"n_dark": 1}}})
    assert r.status_code == 400 and "Dark classes" in r.json()["error"]["message"]
    d = c.get(f"{BASE}/defaults").json()
    assert d["scan"] == {"max_K": 5, "max_seeds": 5, "max_fits": 20} and d["loo_default"]["quick"] is True


def test_a_fit_without_stan_publishes_its_leave_one_out(env, fake_engine):
    S, c, _ = env
    rid = _fake_fit(c, {"model": {"kind": "mvtblf_plus", "K": 2}, "sampler": {"preset": "quick"}, "input": {"absorbance": True}})
    pl = decode(c.get(f"{BASE}/{rid}").json()["payload"])
    assert pl["loo"]["n_bad"] == 1 and len(pl["loo"]["per_value"]) == len(pl["scores"]["ids"]) and pl["chains"]["agree"]
    cat = {e["key"]: e for e in S.project.variable_catalogue()}
    assert cat[f"res:{rid}:mblfplus_loo"]["units"].startswith("log density") and f"res:{rid}:mblfplus_pareto_k" in cat
    assert S.project.get_result(rid).summary["elpd_loo"] is not None
    rid2 = _fake_fit(c, {"model": {"kind": "mvtblf_plus", "K": 2}, "sampler": {"preset": "quick"}, "input": {"absorbance": True}, "loo": False})
    pl2 = decode(c.get(f"{BASE}/{rid2}").json()["payload"])
    assert pl2["loo"] is None and "mblfplus_loo" not in S.project.get_result(rid2).variables and S.project.get_result(rid2).params["loo"] is False


@pytest.mark.slow
@pytest.mark.skipif(engine_reason() is not None, reason=str(engine_reason()))
def test_a_tiny_real_scan(env):
    """MvtBLF+ with 1 and 2 classes, quick, in the Stan engine: both fits with their leave-one-out, a choice and the checklist, saved as mblfplus-scan-N."""
    S, c, _ = env
    body = {"request": {"sampler": QUICK, "input": {"absorbance": True}, "seed": 2}, "kinds": ["mvtblf_plus"], "K_min": 1, "K_max": 2}
    j = run_job(c, f"{BASE}/scan", body)
    assert j["status"] == "done", j.get("error")
    rid = j["result"]["rid"]
    pl = decode(c.get(f"{BASE}/scan/{rid}").json()["payload"])
    assert [r["key"] for r in pl["rows"]] == ["mvtblf_plus-1", "mvtblf_plus-2"]
    for r in pl["rows"]:
        assert "error" not in r, r.get("error")
        assert np.isfinite(r["loo"]["elpd"]) and len(r["loo"]["pointwise"]) == 15 and r["seconds"] > 0 and r["seconds_loo"] > 0 and r["chains"]["n_chains"] == 2
    ch = pl["choice"]
    assert ch["best"] in ("mvtblf_plus-1", "mvtblf_plus-2") and ch["chosen"] in ("mvtblf_plus-1", "mvtblf_plus-2")
    two = pl["rows"][1]
    assert two["loo"]["elpd"] > pl["rows"][0]["loo"]["elpd"], "the data have two classes: two classes should predict them better than one"
    assert {i["id"] for i in pl["checks"]["items"]} >= {"converged", "choice", "pareto", "used", "chains", "seeds", "feasible"}
    print("scan timings:", [(r["key"], round(r["seconds"], 1), round(r["seconds_sampling"], 1), round(r["seconds_loo"], 1)) for r in pl["rows"]])

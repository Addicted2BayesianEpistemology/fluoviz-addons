"""Review items 19, 23 and 25 through the app, without Stan (fits with made-up draws, ``fakefit.py``): category covariates (``/defaults``, the payload, ``/contrast``, the
exports, the scan, saved models with an unknown level), the tensor-product basis (``/check``, the fit, saved models), the comparison with a PARAFAC model of the project and with a
pasted table (``/compare``), and the OpenFluor export of a BFP fit.  A slow test does the same with the real engine."""
import base64
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from support import ABS_WL, BASE, EM, EX, decode, engine_reason, load_project, make_app, project_data, run_job

CAT = {"meta:site": {"coding": "reference", "reference": "b"}}
BFP = {"model": {"kind": "bfp", "K": 2}, "sampler": {"preset": "quick", "keep": 120}, "seed": 3, "loo": False,
       "input": {"absorbance": True, "covariates": ["meta:dose", "meta:site"], "categories": CAT, "eem_basis": "tensor"}}


@pytest.fixture()
def world(tmp_path, monkeypatch):
    from fakefit import fake_fit
    from fluoviz_addon_mblfplus.core import engine as E
    from fluoviz_addon_mblfplus.core import fitting as F
    ready = E.Engine("ready", None, None, "ready (test)", "given")
    monkeypatch.setattr(E, "locate", lambda *a, **k: ready)
    monkeypatch.setattr(F, "run", lambda prepared, cfg, data_dir, progress=None: fake_fit(prepared, cfg, consistent=True, loo_shift=None, seed=cfg.seed or 0))
    S, app, _ = make_app(tmp_path / "ws")
    with TestClient(app) as c:
        c.S = S
        c.data = load_project(S, n=16)
        yield c
    S.shutdown()


def fit(c, body):
    j = run_job(c, f"{BASE}/fit", body, timeout=300)
    assert j["status"] == "done", j.get("error")
    return j["result"]["rid"]


def parafac(c, nfac=2):
    j = run_job(c, "/api/parafac/fit", {"nfac": nfac, "n_starts": 2, "seed": 1, "engine": "python"}, timeout=300)
    assert j["status"] == "done", j.get("error")
    return decode(j["result"])["result"]["id"]


def notes_of(e) -> str:
    n = e.headers.get("x-fluoviz-notes") or ""
    return n if n.startswith("{") or n.startswith("[") else base64.b64decode(n).decode("utf-8")


def test_defaults_list_the_categories_and_the_bases(world):
    c = world
    d = c.get(f"{BASE}/defaults").json()
    assert [m["key"] for m in d["covariates"]] == ["meta:dose"]                   # numbers, as before
    site = next(x for x in d["categories"] if x["key"] == "meta:site")
    assert site["usable"] and [lv["level"] for lv in site["levels"]] == ["a", "b"] and sum(lv["n"] for lv in site["levels"]) == site["n"]
    assert d["max_levels"] == 8 and {x["value"] for x in d["codings"]} == {"reference", "sum"}
    assert [(b["value"], b["max_points"]) for b in d["eem_bases"]] == [("gp", 2500), ("tensor", 8000)]
    ck = c.post(f"{BASE}/check", json={"input": {"eem_basis": "tensor", "covariates": ["meta:site"], "categories": CAT}}).json()
    assert ck["eem_basis"]["value"] == "tensor" and ck["modes"][0]["basis"] == "tensor" and ck["eem_basis"]["n_basis"] > 0
    assert ck["covariates"]["categories"]["meta:site"]["reference"] == "b" and [x["level"] for x in ck["covariates"]["columns"]] == ["a"]
    bad = c.post(f"{BASE}/check", json={"input": {"covariates": ["meta:site"], "categories": {"meta:site": {"coding": "reference", "reference": "z"}}}})
    assert bad.status_code == 400 and "not one of its levels" in bad.text
    bad = c.post(f"{BASE}/check", json={"input": {"eem_basis": "fpca"}})
    assert bad.status_code == 400


def test_a_bfp_fit_with_a_category_and_the_tensor_basis(world):
    c = world
    rid = fit(c, BFP)
    pl = decode(c.get(f"{BASE}/{rid}").json()["payload"])
    assert pl["grid"][0]["basis"] == "tensor"
    num, cat = pl["covariates"]
    assert num["kind"] == "numeric" and cat["kind"] == "category" and cat["reference"] == "b"
    assert [x["level"] for x in cat["contrasts"]] == ["a"] and len(cat["contrasts"][0]["classes"]) == 2
    assert [lv["level"] for lv in cat["levels"]] == ["a", "b"]
    # any two levels
    ct = c.get(f"{BASE}/{rid}/contrast", params={"key": "meta:site", "a": "b", "b": "a"}).json()
    r_ab = cat["contrasts"][0]["classes"][0]["ratio"]["median"]
    assert ct["against"] == "a" and ct["classes"][0]["ratio"]["median"] == pytest.approx(1 / r_ab, rel=0.05)
    assert c.get(f"{BASE}/{rid}/contrast", params={"key": "meta:site", "a": "a"}).json()["b"] is None             # against the average of the levels
    assert c.get(f"{BASE}/{rid}/contrast", params={"key": "meta:dose", "a": "1"}).status_code == 400
    assert c.get(f"{BASE}/{rid}/contrast", params={"key": "meta:site", "a": "q"}).status_code == 400
    e = c.get(f"{BASE}/{rid}/export", params={"what": "covariates"})
    assert e.status_code == 200 and b"site" in e.content and b"category" in e.content
    m = c.get(f"{BASE}/{rid}/methods").json()["text"]
    assert "tensor-product basis" in m and "reference level b" in m


def test_the_comparison_with_parafac_and_a_pasted_table(world):
    c = world
    rid = fit(c, BFP)
    pf = parafac(c, 2)
    opts = c.get(f"{BASE}/{rid}/compare").json()
    assert opts["kind"] == "spectra" and [x["id"] for x in opts["parafac"]] == [pf] and opts["limits"] == {"same": 0.95, "similar": 0.85}
    out = c.post(f"{BASE}/{rid}/compare", json={"parafac": pf}).json()
    assert out["reference"]["id"] == pf and len(out["pairs"]) == 2 and out["kind"] == "spectra" and out["text"]
    for p in out["pairs"]:
        assert p["verdict"] in ("same", "similar", "different") and p["emission"]["q05"] <= p["emission"]["q95"] and -1 <= p["value"]["median"] <= 1
    assert out["grid"]["interpolated"] is True                                     # 1.3.0: the excitation of BFP is read on all the absorbance wavelengths (1 nm), finer than the reference's
    assert c.post(f"{BASE}/{rid}/compare", json={"parafac": rid}).status_code == 400
    assert c.post(f"{BASE}/{rid}/compare", json={}).status_code == 400
    # the OpenFluor export of the fit, pasted back: every class is the same as itself
    e = c.get(f"{BASE}/{rid}/export", params={"what": "openfluor", "name": "Test model", "creator": "Tester"})
    assert e.status_code == 200 and e.headers["content-type"].startswith("text/plain")
    text = e.content.decode()
    assert text.startswith("#") and "Test model" in text and "Tester" in text and "Bayesian" in text
    assert "credible bands are not in this file" in notes_of(e)
    back = c.post(f"{BASE}/{rid}/compare", json={"table_text": text, "table_name": "my export"}).json()
    assert back["reference"]["source"] == "table" and back["reference"]["title"] == "my export"
    assert all(p["verdict"] == "same" and p["value"]["median"] > 0.99 for p in back["pairs"]), back["text"]
    assert c.post(f"{BASE}/{rid}/compare", json={"table_text": "nothing here"}).status_code == 400
    # an MvtBLF+ fit: surfaces against the outer products; no OpenFluor export
    rid2 = fit(c, {**BFP, "model": {"kind": "mvtblf_plus", "K": 2}})
    s = c.post(f"{BASE}/{rid2}/compare", json={"parafac": pf}).json()
    assert s["kind"] == "surface" and all("surface" in p for p in s["pairs"]) and s["grid"]["n_points"] > 0
    e2 = c.get(f"{BASE}/{rid2}/export", params={"what": "openfluor"})
    assert e2.status_code == 400 and "Only a BFP model" in e2.text


def test_a_saved_model_with_a_category_scores_new_samples(world):
    c = world
    rid = fit(c, {**BFP, "model": {"kind": "mvtblf_plus", "K": 2}})
    j = run_job(c, "/api/models", {"result": rid, "title": "with site"})
    assert j["status"] == "done", j.get("error")
    mid = decode(j["result"])["id"]
    from fluoviz.core.project import Project
    X, A, _, md = project_data(6, 21)
    ids = [f"N{i:02d}" for i in range(6)]
    md = md.set_axis(ids)
    md["site"] = ["a", "b", "c", "a", "b", "a"]                                     # 'c' is a level the model does not know
    q = Project("New samples")
    q.set_eem(X, EX, EM, ids)
    q.set_absorbance(ABS_WL, A, ids)
    q.merge_metadata(md)
    c.S.replace_project(q, None)
    j = run_job(c, f"/api/models/{mid}/apply", {"select": "all"})
    assert j["status"] == "done", j
    r = c.S.project.get_result(decode(j["result"])["rid"])
    assert np.isfinite(np.asarray(r.variables["mblfplus_c1"], float)).all()
    reasons = r.payload["reasons"]
    assert any("'c', a level the model was not fitted with" in x for x in reasons[2]), reasons[2]
    assert not any("level the model was not fitted with" in x for x in reasons[0])


def test_a_scan_carries_the_categories_and_the_basis(world, monkeypatch):
    from fakefit import fake_fit
    from fluoviz_addon_mblfplus.core import fitting as F
    seen = []

    def run(prepared, cfg, data_dir, progress=None):
        seen.append((cfg.eem_basis, cfg.categories, prepared.info[0].basis_kind, [x.get("level") for x in prepared.cov.columns]))
        return fake_fit(prepared, cfg, consistent=True, seed=cfg.K)

    monkeypatch.setattr(F, "run", run)
    c = world
    j = run_job(c, f"{BASE}/scan", {"request": BFP, "kinds": ["bfp"], "K_min": 1, "K_max": 2, "seeds": 1}, timeout=300)
    assert j["status"] == "done", j.get("error")
    r = c.S.project.get_result(j["result"]["rid"])
    req = r.params["request"]
    assert req["input"]["categories"] == CAT and req["input"]["eem_basis"] == "tensor"
    assert seen == [("tensor", CAT, "tensor", [None, "a"])] * 2


# ----------------------------------------------------------------------------- the real engine
@pytest.fixture()
def real(tmp_path):
    S, app, _ = make_app(tmp_path / "ws")
    with TestClient(app) as c:
        c.S = S
        load_project(S, n=24)
        yield c
    S.shutdown()


@pytest.mark.slow
@pytest.mark.skipif(engine_reason() is not None, reason=str(engine_reason()))
def test_real_bfp_with_a_category_and_the_tensor_basis_against_parafac(real):
    c = real
    body = {**BFP, "sampler": {"chains": 2, "warmup": 150, "draws": 100, "keep": 200}, "input": {**BFP["input"], "absorbance": False}}
    j = run_job(c, f"{BASE}/fit", body, timeout=1800)
    assert j["status"] == "done", j.get("error")
    rid = j["result"]["rid"]
    pl = decode(c.get(f"{BASE}/{rid}").json()["payload"])
    assert pl["grid"][0]["basis"] == "tensor" and pl["covariates"][1]["kind"] == "category"
    pf = parafac(c, 2)
    out = c.post(f"{BASE}/{rid}/compare", json={"parafac": pf}).json()
    assert len(out["pairs"]) == 2 and all(p["verdict"] in ("same", "similar") for p in out["pairs"]), out["text"]     # the synthetic data are two components
    e = c.get(f"{BASE}/{rid}/export", params={"what": "openfluor"})
    assert e.status_code == 200
    back = c.post(f"{BASE}/{rid}/compare", json={"table_text": e.content.decode()}).json()
    assert all(p["verdict"] == "same" for p in back["pairs"]), back["text"]
    ct = c.get(f"{BASE}/{rid}/contrast", params={"key": "meta:site", "a": "a", "b": "b"}).json()
    assert all(np.isfinite(r["ratio"]["median"]) and r["feasible_low"] <= r["feasible_high"] + 1e-9 for r in ct["classes"])

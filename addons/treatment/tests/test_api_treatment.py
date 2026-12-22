"""The routes on a project with a removal inserted into simulated EEMs and a dose series with a known dose-response."""
import csv
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

import api_support as K
import synth as Y
from fluoviz_addon_treatment.core.readouts import BUILTIN

STEP = {"step": "meta:point", "before": "GAC inlet", "after": "GAC outlet", "pair": "meta:campaign"}
FEATS = ["peak:T", "peak:C", "region:IV", "region:V"]
COMPS = [f"component:{k}" for k in range(1, 5)]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    S, app = K.make_app(tmp_path_factory.mktemp("ws"))
    am = K.load_project(S)
    with TestClient(app) as c:
        fit = K.done(c, "/api/parafac/fit", {"nfac": 4, "n_starts": 6, "seed": 1, "constraints": "nonneg", "normalize": "unit_norm"})
        c.S, c.am, c.model = S, am, fit["result"]["id"]
        # which fitted component is which true one (by its peak)
        A = np.column_stack([S.project.results[c.model].variables[f"C{k}_Fmax"] for k in range(1, 5)])
        R = np.corrcoef(A.T, am.T)[:4, 4:]
        c.order = [int(k) for k in R.argmax(axis=1)]
        assert sorted(c.order) == [0, 1, 2, 3] and R.max(axis=1).min() > 0.99
        yield c


@pytest.fixture(scope="module")
def removals(app):
    rid = K.done(app, f"{K.BASE}/removals", {**STEP, "readouts": FEATS + COMPS + ["abs:254", "var:meta:DOC"], "model": app.model})["rid"]
    r = app.get(f"{K.BASE}/removals/{rid}")
    assert r.status_code == 200, r.text
    return rid, K.decode(r.json()["payload"])


@pytest.fixture(scope="module")
def doses(app):
    rid = K.done(app, f"{K.BASE}/doses", {"dose": "meta:dose", "series": "meta:water", "readouts": ["peak:T", "peak:C"] + COMPS + ["abs:254"], "model": app.model, "removal": 0.5, "at": 10, "floor": "zero",
                                          "isotherm": True, "dilutions": True})["rid"]
    return rid, K.decode(app.get(f"{K.BASE}/doses/{rid}").json()["payload"])


def truth(app):
    n = Y.N_PAIRS
    b, a = app.am[:n], app.am[n:2 * n]
    return b, a, 1 - a / b


def test_the_choices_list_the_read_outs_the_model_and_the_levels(app):
    c = app.get(f"{K.BASE}/choices").json()
    assert c["models"][0]["id"] == app.model and c["models"][0]["components"] == 4 and c["absorbance"] == [230.0, 500.0] and all(r["available"] for r in c["readouts"]) and len(c["readouts"]) == 12
    v = app.get(f"{K.BASE}/levels", params={"key": "meta:point"}).json()
    assert v["levels"] == [{"value": "GAC inlet", "n": 16}, {"value": "GAC outlet", "n": 16}] and v["n_missing"] == 36
    q = app.post(f"{K.BASE}/removals/check", json=STEP).json()
    assert q["n_pairs"] == 16 and q["pairs"][:3] == ["day 1", "day 2", "day 3"] and q["alone"] == [] and q["averaged"] == 0


def test_the_inserted_removal_is_recovered_for_every_component_and_feature(app, removals):
    _, pl = removals
    b, a, eta = truth(app)
    M = np.array([[np.nan if v is None else v for v in row] for row in pl["removal"]], float)
    for j, k in enumerate(app.order):
        assert np.allclose(M[:, 4 + j], eta[:, k], atol=0.05), f"C{j + 1}"
        s = pl["readouts"][4 + j]["summary"]
        assert s["n"] == 16 and s["lo"] <= s["mean"] <= s["hi"] and s["mean"] == pytest.approx(eta[:, k].mean(), abs=0.015)
    X = Y.eems(app.am, 0.0)
    for j, key in enumerate(FEATS):
        y = BUILTIN[key].signal(X, Y.EX, Y.EM)
        assert np.allclose(M[:, j], 1 - y[16:32] / y[:16], atol=0.05), key
    assert np.allclose(M[:, -1], 1 - (a @ [0.8, 0.6, 0.4, 0.2]) / (b @ [0.8, 0.6, 0.4, 0.2]), atol=1e-6)           # DOC, a variable


def test_the_shares_are_those_of_the_simulation_and_predict_the_removal(app, removals):
    _, pl = removals
    b, _, _ = truth(app)
    for f in pl["selectivity"]["features"]:
        w = Y.true_shares(BUILTIN[f["key"]], b)[:, app.order]
        assert np.allclose(np.array(f["before"], float), w, atol=0.03), f["key"]
        assert f["coverage"] == pytest.approx(1, abs=0.03) and not f["poorly_described"]
        j = f["column"]
        assert f["expected_mean"] == pytest.approx(pl["readouts"][j]["summary"]["mean"], abs=0.02)
    assert {f["key"] for f in pl["selectivity"]["features"]} == set(FEATS)


def test_the_contrast_of_two_peaks_is_damped(app, removals):
    _, pl = removals
    c = next(c for c in pl["contrasts"] if c["label"] == "Peak T − Peak C")
    assert 0 < c["alpha"] < 1 and abs(c["mean"]) < abs(c["component_mean"]) and c["pairs_factor"] > 1 and not c["reversed"] and c["components"].startswith("C")
    assert c["p_holm"] >= c["p"]


def test_a_peak_that_stands_for_a_component_it_hardly_holds_points_the_other_way(app):
    """Peak C read as the tryptophan-like component, peak T as the humic-like one: the features then say the opposite of the components, and the page says so."""
    hum, trp = app.order.index(0) + 1, app.order.index(2) + 1
    rid = K.done(app, f"{K.BASE}/removals", {**STEP, "readouts": ["peak:T", "peak:C"], "model": app.model, "stands_for": {"peak:T": hum, "peak:C": trp}})["rid"]
    pl = app.get(f"{K.BASE}/removals/{rid}").json()["payload"]
    c = pl["contrasts"][0]
    assert c["alpha"] < 0 and c["reversed"] and c["components"] == f"C{hum} − C{trp}" and any("opposite sign for Peak T" in x["text"] for x in pl["caveats"])
    assert "cannot stand for" in str(K.run_job(app, f"{K.BASE}/removals", {**STEP, "readouts": ["peak:T"], "model": app.model, "stands_for": {"peak:T": 9}}))


def test_the_warnings_are_with_the_result_the_variables_and_the_downloads(app, removals):
    rid, pl = removals
    ids = [c["id"] for c in pl["caveats"]]
    for i in ("removal-weighted-mean", "removal-contrast", "removal-pairs", "share-convention", "selectivity-model", "spectral-shift"):
        assert i in ids, i
    assert any("composition" in c["text"] for c in pl["caveats"])
    v = {x["key"]: x for x in app.get("/api/variables").json()["variables"]}
    k = f"res:{rid}:removal_Peak_T"
    assert k in v and "weighted mean" in v[k]["caveats"][0]["text"]
    for what, n in (("pairs", 16 * 10), ("summary", 10), ("contrasts", 45), ("shares", 4 * 2 * 16)):
        r = app.get(f"{K.BASE}/removals/{rid}/export", params={"what": what})
        assert r.status_code == 200 and len(list(csv.reader(io.StringIO(r.text)))) == n + 1, what
        assert "weighted mean" in K.notes_of(r)
    assert app.get(f"{K.BASE}/removals/{rid}/export", params={"what": "x"}).status_code == 400


def test_a_table_without_a_model_says_what_it_cannot_say(app):
    rid = K.done(app, f"{K.BASE}/removals", {**STEP, "readouts": ["peak:T", "point:275:350", "box:250-280:300-380"], "interval": "bootstrap"})["rid"]
    pl = app.get(f"{K.BASE}/removals/{rid}").json()["payload"]
    assert pl["selectivity"] is None and any("No PARAFAC model" in c["text"] for c in pl["caveats"]) and len(pl["readouts"]) == 3
    assert app.get(f"{K.BASE}/removals/{rid}/export", params={"what": "shares"}).status_code == 400


def test_replicates_are_averaged_and_lonely_samples_are_left_out(app):
    p = app.S.project
    keep = p.meta["campaign"].copy()
    try:
        p.meta.loc["in_00", "campaign"] = "day 2"
        q = app.post(f"{K.BASE}/removals/check", json=STEP).json()
        assert q["n_pairs"] == 15 and q["alone"] == ["out_00"] and q["averaged"] == 1
    finally:
        p.meta["campaign"] = keep


@pytest.mark.parametrize("change, word", [({"before": "x"}, "No included sample"), ({"after": "GAC inlet"}, "must differ"), ({"pair": "meta:point"}, "variable of their own"), ({"readouts": []}, "at least one"),
                                          ({"readouts": ["component:1"]}, "PARAFAC model"), ({"readouts": ["abs:900"]}, "outside"), ({"readouts": ["point:1:2"]}, "not a point"), ({"model": "nope"}, "no longer"),
                                          ({"readouts": ["point:275:700"]}, "cannot be read")])
def test_wrong_requests_are_refused_in_words(app, change, word):
    r = app.post(f"{K.BASE}/removals", json={**STEP, "readouts": ["peak:T"], **change})
    text = r.text if r.status_code != 200 else str(app_job(app, r.json()["job_id"]))
    assert word in text


def app_job(c, jid):
    import time
    for _ in range(400):
        j = c.get(f"/api/jobs/{jid}").json()
        if j["status"] != "running" and j["status"] != "queued":
            assert j["status"] == "error"
            return j
        time.sleep(0.02)


# ----------------------------------------------------------------------------- dose series
def test_the_known_dose_response_is_recovered_in_every_series(app, doses):
    _, pl = doses
    assert [s["name"] for s in pl["series"]] == ["1:1", "1:2", "1:4"]
    for s in pl["series"]:
        assert s["n_zero"] == 3 and len(s["ids"]) == 12
        by = {r["key"]: r for r in s["readouts"]}
        for j, k in enumerate(app.order):
            r = by[f"component:{j + 1}"]
            assert r["target"]["value"] == pytest.approx(Y.D50[k], rel=0.12), (s["name"], j)
            assert r["target"]["lo"] < r["target"]["value"] < r["target"]["hi"] and r["at"]["removal"] == pytest.approx(10 / (10 + Y.D50[k]), abs=0.04)
        assert min(Y.D50) < by["peak:T"]["target"]["value"] < max(Y.D50)


def test_the_isotherm_carries_its_ranges_and_warnings(app, doses):
    rid, pl = doses
    r = pl["series"][0]["readouts"][0]
    i = r["iso"]
    assert i["m"] == pytest.approx(2.0, abs=0.6) or i["m"] > 0.8
    assert i["doses"] == [1.0, 45.0] and 0 < i["removals"][0] < i["removals"][1] < 1 and i["loglog"]["n"] >= 7 and i["bias"] is not None
    ids = [c["id"] for c in pl["caveats"]]
    for w in ("surrogate-dose", "iso-apparent", "iso-dilution", "iso-k-units", "iso-both-axes"):
        assert w in ids, w
    d = pl["dilutions"]
    assert len(d["readouts"]) == 7 and all(x["same_fraction"]["p"] > 0.001 for x in d["readouts"]) and d["warning"] == ""
    for what in ("bottles", "curves", "doses", "isotherms"):
        e = app.get(f"{K.BASE}/doses/{rid}/export", params={"what": what})
        assert e.status_code == 200 and "apparent isotherm" in K.notes_of(e), what
    v = {x["key"] for x in app.get("/api/variables").json()["variables"]}
    assert f"res:{rid}:remaining_Peak_T" in v


def test_a_reference_can_be_marked_by_another_variable_and_be_shared(app):
    p = app.S.project
    dose, water = p.meta["dose"].copy(), p.meta["water"].copy()
    try:
        raw = p.meta["bottle"] == "raw"
        p.meta.loc[raw, "dose"] = np.nan
        body = {"dose": "meta:dose", "series": "meta:water", "readouts": ["peak:T"], "reference": {"key": "meta:bottle", "level": "raw"}}
        s = app.post(f"{K.BASE}/doses/check", json=body).json()["series"]
        assert [x["n_zero"] for x in s] == [3, 3, 3]
        no = app.post(f"{K.BASE}/doses/check", json={**body, "reference": None}).json()["series"]
        assert [x["n_zero"] for x in no] == [0, 0, 0]
        p.meta.loc[raw & (water == "1:2"), "water"] = None
        s = app.post(f"{K.BASE}/doses/check", json=body).json()["series"]
        assert sorted((x["n_zero"], x["n_shared"]) for x in s) == [(3, 3), (6, 3), (6, 3)]
        rid = K.done(app, f"{K.BASE}/doses", {**body, "reference": None})["rid"]
        r = app.get(f"{K.BASE}/doses/{rid}").json()["payload"]["series"][0]["readouts"][0]
        assert "dose-no-zero" in [f["id"] for f in r["flags"]]
    finally:
        p.meta["dose"], p.meta["water"] = dose, water


def test_wrong_dose_requests_are_refused_in_words(app):
    for body, word in (({"dose": "meta:point"}, "holds text"), ({"dose": "meta:dose", "dilutions": True}, "separates them"), ({"dose": "meta:dose", "removal": 2}, "between"), ({}, "Choose the variable"),
                       ({"dose": "meta:dose", "reference": {"key": "meta:bottle", "level": "zz"}}, "No included sample")):
        r = app.post(f"{K.BASE}/doses/check", json={"readouts": ["peak:T"], **body})
        assert r.status_code == 400 and word in r.text, (body, r.text)


def test_a_saved_model_applied_to_the_samples_gives_the_same_removals(app, removals):
    _, pl = removals
    saved = K.done(app, "/api/models", {"result": app.model, "title": "treatment model"})
    K.done(app, f"/api/models/{saved['id']}/apply", {"select": "all"})
    m = [x for x in app.get(f"{K.BASE}/choices").json()["models"] if x["how"] == "applied"]
    assert len(m) == 1 and m[0]["components"] == 4
    rid = K.done(app, f"{K.BASE}/removals", {**STEP, "readouts": ["peak:T"] + COMPS, "model": m[0]["id"]})["rid"]
    q = K.decode(app.get(f"{K.BASE}/removals/{rid}").json()["payload"])
    a, b = np.array(pl["removal"], float)[:, 4:8], np.array(q["removal"], float)[:, 1:]
    assert np.allclose(a, b, atol=0.01)


def test_a_change_of_the_data_makes_the_result_outdated_and_it_survives_a_save(app, removals):
    rid, _ = removals
    p = app.S.project
    app.S.save_now()
    p.set_excluded(["out_03"], True)
    r = app.get(f"{K.BASE}/removals/{rid}").json()
    assert "samples" in r["result"]["stale"]
    e = app.get(f"{K.BASE}/removals/{rid}/export", params={"what": "summary"})
    assert "changed after" in K.notes_of(e)

"""The domain step and the basis step of the page (1.1.0): POST /domain (the mean EEM, the pixels of the domain and the points of the model, their number against the
limit of the basis, the absorbance wavelengths taken), the new request fields ``em_range``, ``ex_range`` and ``min_coverage``, and POST /basis-preview (the first basis
functions of every measurement).  No Stan engine is needed."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from support import BASE, EM, EX, decode, load_project, make_app

from fluoviz_addon_mblfplus.core.spec import Config, SpecError


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    ws = tmp_path_factory.mktemp("ws")
    S, app, _active = make_app(ws)
    c = TestClient(app)
    load_project(S, n=16)
    return S, c


def _post(c, url, body):
    r = c.post(url, json=body)
    assert r.status_code == 200, r.text
    return decode(r.json())


A = lambda x: np.asarray(x, float)          # noqa: E731  (small arrays arrive as lists)


def test_the_request_carries_the_domain():
    c = Config.from_dict({"input": {"em_range": [320, 480], "ex_range": [250, 350], "min_coverage": 0.8}})
    assert (c.em_range, c.ex_range, c.min_coverage) == ([320.0, 480.0], [250.0, 350.0], 0.8)
    d = c.to_dict()["input"]
    assert d["em_range"] == [320.0, 480.0] and d["min_coverage"] == 0.8
    assert Config.from_dict(c.to_dict()).input_key() == c.input_key()
    old = Config.from_dict({"input": {"absorbance": True}})                              # a request of 1.0 reads with the whole axes and 0.5
    assert (old.em_range, old.ex_range, old.min_coverage) == (None, None, 0.5)
    assert old.input_key() != c.input_key()
    for bad in ({"em_range": [400, 300]}, {"ex_range": [250]}, {"min_coverage": 0.01}, {"min_coverage": 1.5}):
        with pytest.raises(SpecError):
            Config.from_dict({"input": bad})


def test_domain_agrees_with_check(env):
    _S, c = env
    body = {"input": {"absorbance": True}}
    d = _post(c, f"{BASE}/domain", body)
    ck = _post(c, f"{BASE}/check", body)
    eem = next(m for m in ck["modes"] if m["name"] == "fluorescence")
    assert d["n_points"] == eem["n_points"] and d["limit"] == 2500 and not d["problem"]
    assert A(d["state"]).shape == (EX.size, EM.size) and A(d["mean"]).shape == (EX.size, EM.size)
    assert set(np.unique(A(d["state"]))) <= {0.0, 1.0, 2.0} and int((A(d["state"]) == 2).sum()) == d["n_points"]
    assert list(A(d["em_full"])) == [EM.min(), EM.max()] and list(A(d["ex_full"])) == [EX.min(), EX.max()]
    ab = d["absorbance"]
    assert ab["available"] and ab["from_excitation"] and list(A(ab["range"])) == [EX.min(), EX.max()]
    absm = next(m for m in ck["modes"] if m["name"] == "absorbance")
    assert ab["n_kept"] == absm["n_points"]


def test_ranges_narrow_the_points(env):
    _S, c = env
    body = {"input": {"absorbance": True, "em_range": [350, 480], "ex_range": [260, 340]}}
    d = _post(c, f"{BASE}/domain", body)
    ck = _post(c, f"{BASE}/check", body)
    eem = next(m for m in ck["modes"] if m["name"] == "fluorescence")
    full = _post(c, f"{BASE}/domain", {"input": {"absorbance": True}})
    assert 20 <= d["n_points"] < full["n_points"] and d["n_points"] == eem["n_points"]
    assert A(eem["axes"][0]).min() >= 350 and A(eem["axes"][0]).max() <= 480 and A(eem["axes"][1]).min() >= 260 and A(eem["axes"][1]).max() <= 340
    assert list(A(d["absorbance"]["range"])) == [260.0, 340.0]                                   # the absorbance follows the excitation range kept
    small = _post(c, f"{BASE}/domain", {"input": {"em_range": [300, 320], "ex_range": [250, 260]}})
    assert "only" in small["problem"] and small["n_points"] < 20
    r = c.post(f"{BASE}/check", json={"input": {"em_range": [300, 305]}})
    assert r.status_code == 400 and "emission range" in r.json()["error"]["message"]


def test_dense_grid_is_against_the_limit_of_the_basis(env):
    _S, c = env
    d = _post(c, f"{BASE}/domain", {"input": {"grid": {"em_step": 1, "ex_step": 1}}})
    assert d["limit"] == 2500 and d["n_points"] <= 2500 and not d["problem"]               # the test grid is small: every pixel of the domain fits
    t = _post(c, f"{BASE}/domain", {"input": {"eem_basis": "tensor"}})
    assert t["limit"] == 8000


def test_minimum_coverage(env):
    _S, c = env
    a = _post(c, f"{BASE}/domain", {"input": {"min_coverage": 0.5}})
    b = _post(c, f"{BASE}/domain", {"input": {"min_coverage": 1.0}})
    assert b["n_domain"] <= a["n_domain"] and b["min_coverage"] == 1.0


def test_basis_preview(env):
    _S, c = env
    body = {"input": {"absorbance": True}}
    pv = _post(c, f"{BASE}/basis-preview?n=4", body)
    ck = _post(c, f"{BASE}/check", body)
    names = [m["name"] for m in pv["modes"]]
    assert names == ["fluorescence", "absorbance"]
    f, a = pv["modes"]
    eem = next(m for m in ck["modes"] if m["name"] == "fluorescence")
    assert len(f["functions"]) == 4 and A(f["functions"][0]).shape == (len(eem["axes"][1]), len(eem["axes"][0])) and f["two_d"]
    assert f["n_basis"] == eem["n_basis"] and len(f["share"]) == 4 and A(f["share"])[0] >= A(f["share"])[-1] > 0
    assert len(a["functions"]) == 4 and len(a["functions"][0]) == len(a["axes"][0]) and not a["two_d"]
    t = _post(c, f"{BASE}/basis-preview?n=3", {"input": {"absorbance": False, "eem_basis": "tensor"}})
    assert [m["name"] for m in t["modes"]] == ["fluorescence"] and t["modes"][0]["basis"] == "tensor"
    assert c.post(f"{BASE}/basis-preview?n=13", json=body).status_code == 400
    assert c.post(f"{BASE}/basis-preview", json={"input": {"em_range": [300, 305]}}).status_code == 400

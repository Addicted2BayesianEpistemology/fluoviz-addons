"""Review warnings of the multimodal latent factor add-on (H7, H8): what the variables, the CSV files, the saved model and the page say about what a fit
cannot tell.  Pure Python: no Stan engine (the payload of a fit is built by hand)."""
import base64
import pathlib

import pytest

from fluoviz_addon_mblf.server import caveats as CV

WEB = pathlib.Path(__file__).resolve().parents[1] / "web"
NAMES = ["mblf_f1", "mblf_f1_sd", "mblf_f2", "mblf_f2_sd", "mblf_loo"]


def payload(K=2, est="bayes", level="ok", **diag):
    d = {"max_rhat": 1.004, "n_divergent": 0, "min_ess_bulk": 900.0, "min_ess_tail": 800.0, "verdict": {"level": level, "text": "", "items": []}}
    d.update(diag)
    return {"K": K, "estimation": est, "diagnostics": d, "loo": {"loo": est == "bayes"}}


# ----------------------------------------------------------------------------- H7: the rotation convention
def test_h7_scores_of_several_factors_carry_the_rotation_convention():
    cv = CV.variable_caveats(payload(K=2), NAMES)
    for nm in ("mblf_f1", "mblf_f1_sd", "mblf_f2", "mblf_f2_sd"):
        assert [c["id"] for c in cv[nm]] == ["rotation-convention"]
        assert "Varimax rotation, order by strength, sign of the largest loading" in cv[nm][0]["text"]
    assert "mblf_loo" not in cv
    assert CV.variable_caveats(payload(K=1), ["mblf_f1", "mblf_f1_sd", "mblf_loo"]) == {}


def test_h7_the_scores_and_loadings_csv_have_notes_beside_them():
    rows = CV.export_notes(payload(K=3), "scores")
    assert len(rows) == 1 and rows[0]["anchor"] == "shares" and "factor3_sd" in rows[0]["subject"]
    assert CV.export_notes(payload(K=3), "loadings")[0]["anchor"] == "shares"
    assert CV.export_notes(payload(K=1), "scores") == []


def test_h7_help_and_page():
    assert "the shares of the modes and the total shared variation do not depend on it" in (WEB / "help/pages.js").read_text()      # D20, unchanged
    js = (WEB / "components/MblfResults.js").read_text()
    assert "sign of the largest loading" in js and "data-mblf-rotation" in js and "rotated.value ? ' *' : ''" in js


# ----------------------------------------------------------------------------- H8: maximum likelihood is in-sample
def test_h8_a_maximum_likelihood_fit_says_its_numbers_are_in_sample():
    pl = payload(K=1, est="ml")
    cv = CV.variable_caveats(pl, ["mblf_f1", "mblf_loo"])
    assert cv["mblf_loo"][0]["id"] == "in-sample" and "in-sample and optimistic" in cv["mblf_loo"][0]["text"]
    assert [c["id"] for c in CV.result_caveats(pl)] == ["in-sample"]
    rows = CV.export_notes(pl, "compare")
    assert rows and "these coverages and gains are in-sample and optimistic" in rows[0]["text"] and rows[0]["anchor"] == "outliers"
    assert any("loo_per_value" in r["subject"] for r in CV.export_notes(pl, "scores"))
    assert CV.export_notes(payload(K=1), "compare") == []                                  # a Bayesian fit is held out (PSIS-LOO)


def test_h8_step7_and_the_variable_label():
    js = (WEB / "components/MblfPredict.js").read_text()
    assert "data-mblf-ml-in-sample" in js and "In-sample (not held out)" in js
    src = (pathlib.Path(CV.__file__).parent / "payload.py").read_text()
    assert "how typical (in-sample log density per value)" in src and "CV.attach(payload, var_info, summary)" in src


def test_attach_adds_to_var_info_and_summary():
    pl = payload(K=2, est="ml")
    vi = {nm: {"kind": "numeric", "label": nm, "description": ""} for nm in NAMES}
    summary = {}
    CV.attach(pl, vi, summary)
    assert [c["id"] for c in vi["mblf_f1"]["caveats"]] == ["rotation-convention"] and [c["id"] for c in vi["mblf_loo"]["caveats"]] == ["in-sample"]
    assert [c["id"] for c in summary["caveats"]] == ["rotation-convention", "in-sample"]


def test_the_notes_travel_in_the_download_header():
    from fluoviz_addon_mblf.server.router import with_notes
    pl = payload(K=2, est="ml")
    res = with_notes(b"sample,factor1\n", "mblf-1-scores.csv", "text/csv", CV.export_notes(pl, "scores"))
    head = res.headers.get("X-FluoViz-Notes")
    if head is None:
        pytest.skip("this FluoViz has no notes beside a download")
    text = base64.b64decode(head).decode("utf-8")
    assert "Varimax" in text and "in-sample" in text and res.body == b"sample,factor1\n"
    assert with_notes(b"x", "a.csv", "text/csv", []).headers.get("X-FluoViz-Notes") is None


def test_the_registry_knows_the_identifiers():
    reg = pytest.importorskip("fluoviz.core.caveats").REGISTRY
    for cid, anchor in CV.ANCHOR.items():
        assert reg[cid].anchor == anchor

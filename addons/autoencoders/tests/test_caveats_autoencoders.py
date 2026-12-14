"""Review warnings of the autoencoders add-on (M14, M36, M38): the anomaly flags are judged partly in-sample, the codes have no fixed meaning, the trilinear share is not an
identification.  Pure Python: no PyTorch."""
import base64
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest

from fluoviz_addon_autoencoders.server import caveats as CV

WEB = pathlib.Path(__file__).resolve().parents[1] / "web"
HELD = {"95": 0.1, "99": 0.2, "n": 12, "source": "held-out"}


def test_m36_the_limit_sentence_has_the_numbers_of_the_result():
    t = CV.limit_text(HELD, "99", "holdout")
    assert t.startswith("Training samples are judged with errors the network was fitted to, so they are flagged less often than new samples; the limit comes from 12 held-out "
                        "samples, so its 1-in-100 rate is approximate. A flag is a reason to look, not a contamination test.")
    assert "With only 12 held-out samples the limit itself is rough." in t
    big = CV.limit_text({**HELD, "n": 80}, "95", "holdout")
    assert "1-in-20" in big and "rough" not in big and "k-fold" not in big
    kf = CV.limit_text({**HELD, "n": 40}, "99", "kfold")
    assert "trained on every sample" in kf
    tr = CV.limit_text({**HELD, "n": 30, "source": "training"}, "99", "holdout")
    assert "doubled" in tr and "held-out samples, so" not in tr


def test_m38_codes_and_m36_flags_carry_caveats():
    names = ["z1", "z2", "z1_sd", "z2_sd", "recon_rmse", "flag", "status", "split"]
    cv = CV.variable_caveats(names, ["z1", "z2"], HELD, "99", "holdout")
    for nm in ("z1", "z2", "z1_sd", "z2_sd"):
        assert cv[nm] == [{"id": "arbitrary-codes", "text": CV.CODES}]
    assert cv["flag"][0]["id"] == "in-sample" and cv["status"][0]["text"] == CV.limit_text(HELD, "99", "holdout")
    assert "recon_rmse" not in cv and "split" not in cv


def test_m38_a_stability_scan_that_fails_makes_it_stronger():
    bad = {"stability": {"verdict": "The codes are NOT reproducible: other training runs find quite different codes (mean canonical correlation 0.41 between 5 runs). x"}}
    good = {"stability": {"verdict": "The codes are reproducible: another training run finds the same codes (mean canonical correlation 0.98 between 5 runs)."}}
    assert CV.code_text(bad).endswith(bad["stability"]["verdict"]) and CV.code_text(good) == CV.CODES == CV.code_text(None)
    vi = {"z1": {"kind": "numeric", "caveats": [{"id": "arbitrary-codes", "text": "old"}, "other"]}, "flag": {"kind": "category"}}
    CV.attach(vi, ["z1"], HELD, "99", "holdout", bad)
    assert vi["z1"]["caveats"][0] == "other" and "NOT reproducible" in vi["z1"]["caveats"][1]["text"] and len(vi["z1"]["caveats"]) == 2


def _result():
    payload = {"code_names": ["z1", "z2"], "recon": {"limit_level": "99"}, "split": {"mode": "holdout"}, "frozen": {"reference": {"limits": HELD}}}
    return SimpleNamespace(id="ae-1", payload=payload, sample_ids=["a", "b"], variables={"z1": np.array([0.1, 0.2]), "z2": np.array([1.0, 2.0]),
                                                                                          "flag": np.array(["inside the limits"] * 2), "status": np.array(["ok", "ok"])})


def test_the_codes_csv_has_notes_beside_it():
    rows = CV.codes_notes(_result())
    assert rows[0]["subject"] == "z1, z2" and rows[0]["anchor"] == "shares"
    assert rows[1]["subject"] == "flag, status" and rows[1]["anchor"] == "outliers" and "12 held-out samples" in rows[1]["text"]
    from fluoviz_addon_autoencoders.server.router import with_notes
    res = with_notes(b"sample,z1\n", "ae-1_codes.csv", "text/csv", rows)
    head = res.headers.get("X-FluoViz-Notes")
    if head is None:
        pytest.skip("this FluoViz has no notes beside a download")
    text = base64.b64decode(head).decode("utf-8")
    assert "no fixed meaning" not in text and "sign, order and meaning" in text and "contamination test" in text


def test_the_registry_knows_the_identifiers():
    reg = pytest.importorskip("fluoviz.core.caveats").REGISTRY
    for cid, anchor in CV.ANCHOR.items():
        assert reg[cid].anchor == anchor


def test_the_page_shows_them():
    res = (WEB / "components/AeResults.js").read_text()
    assert ':help="flagCaveat"' in res
    assert "data-ae-flag-caveat" in (WEB / "components/AeSamplesTab.js").read_text()
    use = (WEB / "components/AeUse.js").read_text()
    assert "data-ae-codes-caveat" in use and CV.CODES in use
    tri = (WEB / "components/AeTraversalsTab.js").read_text()
    assert CV.TRILINEAR in tri and "the code moves one fluorophore-like pattern" not in tri
    assert "by construction" not in (WEB / "help/usePages.js").read_text()
    src = (pathlib.Path(CV.__file__).parent / "payload.py").read_text()
    assert "CV.attach(var_info, model.code_names" in src and 'payload["recon"]["limit_caveat"]' in src

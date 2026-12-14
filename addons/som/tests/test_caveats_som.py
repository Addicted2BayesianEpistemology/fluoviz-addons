"""Review warnings of the self-organising map add-on (M14, M36, M37): the sentences with the numbers of a result, and where the page shows them."""
import pathlib

from fluoviz_addon_som.server import caveats as CV

WEB = pathlib.Path(__file__).resolve().parents[1] / "web"


def test_m36_the_limit_sentence():
    t = CV.limit_text({"n": 24, "source": "held-out"}, "99")
    assert t.startswith("Training samples are judged with distances the map was fitted to, so they are flagged less often than new samples; the limit comes from 24 held-out "
                        "samples, so its 1-in-100 rate is approximate. A flag is a reason to look, not a contamination test.")
    assert "With only 24 held-out samples the limit itself is rough." in t and "k-fold" in t
    big = CV.limit_text({"n": 60, "source": "held-out"}, "95")
    assert "With only" not in big and "1-in-20" in big
    assert "doubled" in CV.limit_text({"n": 10, "source": "training"}, "99")


def test_m37_groups_and_m36_flags_on_the_variables():
    vi = {"som_cluster": {"kind": "category"}, "flag": {"kind": "category"}, "status": {"kind": "category"}, "som_x": {"kind": "numeric"}}
    CV.attach(vi, {"n": 40, "source": "held-out"}, "99", 2)
    assert vi["som_cluster"]["caveats"] == [{"id": "circular-groups", "text": CV.GROUPS_EXPORT}] and vi["flag"]["caveats"][0]["id"] == "in-sample" and "caveats" not in vi["som_x"]
    CV.attach(vi, {"n": 40, "source": "held-out"}, "99", 1)
    assert vi["som_cluster"]["caveats"] == [] and len(vi["flag"]["caveats"]) == 1                   # one group: nothing was split


def test_export_notes():
    pl = {"clusters": {"k": 3}, "limit_caveat": "L", "planes": {"index:trilinear_share": {}}}
    assert [r["subject"] for r in CV.export_notes(pl, "positions")] == ["group", "status"]
    assert CV.export_notes(pl, "clusters")[0]["anchor"] == "circular"
    assert CV.export_notes(pl, "planes")[0]["text"] == CV.TRILINEAR and CV.export_notes({"planes": {}}, "planes") == []
    assert CV.export_notes(pl, "history") == []


def test_the_page_shows_them():
    g = (WEB / "components/SomGroups.js").read_text()
    assert "data-som-groups-caveat" in g and CV.GROUPS in g
    assert ':help="R.p.limit_caveat' in (WEB / "components/SomResults.js").read_text()

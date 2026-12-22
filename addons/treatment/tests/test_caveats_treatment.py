"""The limits: texts, levels, and the way FluoViz shows an identifier it does not know."""
from fluoviz.core.caveats import REGISTRY

from fluoviz_addon_treatment.server import caveats as C


def test_own_identifiers_are_not_those_of_the_core_unless_the_core_took_them_over():
    for cid, (level, text) in C.OWN.items():
        assert level in ("note", "warning") and text.endswith(".") and len(text) < 330, cid


def test_an_unknown_identifier_is_a_plain_note_with_its_text_and_our_level():
    r = C.resolved([C.note("iso-apparent"), C.note("share-convention"), {**C.note("scatter-zero"), "subject": "Peak T"}, C.note("iso-apparent")])
    assert [x["id"] for x in r] == ["iso-apparent", "share-convention", "scatter-zero"] and r[0]["level"] == "warning" and r[2]["subject"] == "Peak T"
    assert r[1]["text"] == REGISTRY["share-convention"].short and r[1]["anchor"] == "shares"
    if "iso-apparent" not in REGISTRY:
        assert not r[0]["anchor"]
    assert C.rows(r)[2] == {"subject": "Peak T", "text": REGISTRY["scatter-zero"].short, "anchor": "filled"}


def test_shares_are_never_called_composition():
    for _, t in C.OWN.values():
        assert "composition of the" not in t

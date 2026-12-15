"""The caveats of a result on the page (1.1.0, the page in steps): every chart and EEM picture of a fitted model, in step 6 (Results) and step 7 (Prediction), carries the
caveats of the result into its exports, the box "What this cannot tell you" lists them in step 6, and the pictures of the domain and the basis (steps 2 and 3, before any fit)
carry none.  Static checks of the page's files; the caveats themselves are tested in test_core.py and test_api.py."""
import re
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web" / "components"


def tags(name: str, tag: str) -> list:
    return re.findall(rf"<{tag}\b[^>]*>", (WEB / name).read_text(encoding="utf-8"))


def test_every_chart_and_picture_of_a_result_carries_the_caveats():
    for name in ("PlusResults.js", "PlusPredict.js"):
        charts, pics = tags(name, "ChartCard"), tags(name, "EEMView")
        assert charts and pics, name
        assert all(":export-caveats=" in c for c in charts), [c for c in charts if ":export-caveats=" not in c]
        assert all(":caveats=" in c for c in pics), [c for c in pics if ":caveats=" not in c]


def test_the_box_what_this_cannot_tell_you_is_in_step_6():
    js = (WEB / "PlusResults.js").read_text(encoding="utf-8")
    assert "What this cannot tell you" in js and "data-mblfplus-caveats" in js and 'v-for="c in p.caveats"' in js


def test_the_predictions_say_they_are_in_sample():
    js = (WEB / "PlusPredict.js").read_text(encoding="utf-8")
    assert "id: 'in-sample'" in js


def test_the_steps_before_a_fit_carry_no_caveats_of_a_result():
    js = (WEB / "PlusSteps.js").read_text(encoding="utf-8")
    assert ":caveats=" not in js and ":export-caveats=" not in js

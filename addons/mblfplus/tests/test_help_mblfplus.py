"""The Help guide and the interface contract (``docs/ui.md``): every bold label of the contract is on the page (or in the step frame of FluoViz that the page reuses), every
interface word of the guide is in the contract, the links of the guide lead to pages that exist, the guide describes the nine steps with the names of the stepper, and the
templates are safe to compile at run time.  (The browser check of every step is ``tests/e2e/flow_mblfplus.py``.)"""
import os
import re
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1]
WEB = ADDON / "web"
UI = (ADDON / "docs" / "ui.md").read_text(encoding="utf-8")
HELP = (WEB / "help.js").read_text(encoding="utf-8")
STATE = (WEB / "components" / "PlusState.js").read_text(encoding="utf-8")
FLUOVIZ = Path(os.environ.get("FLUOVIZ_DIR") or ADDON.parents[2] / "80_fluoViz")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\\u2019", "’").replace("&amp;", "&").replace("&#32;", " ")).strip()


def web_text() -> str:
    return norm("\n".join(p.read_text(encoding="utf-8") for p in sorted(WEB.rglob("*.js"))))


def fluoviz_text() -> str:
    d = FLUOVIZ / "fluoviz" / "web" / "js" / "components"
    return norm("\n".join(p.read_text(encoding="utf-8") for p in sorted(d.glob("Fpca*.js")))) if d.exists() else ""


def labels() -> list:
    body = UI.split("## Fixed phrases")[0]
    return sorted({norm(m.group(1)) for m in re.finditer(r"\*\*([^*]+)\*\*", body) if len(m.group(1)) > 1})


def present(label: str, text: str) -> bool:
    if label in text:
        return True
    pat = re.escape(label).replace(r"\ N\ ", r" [^<'`]{0,24} ")
    return re.search(pat, text) is not None


def steps_of_the_page() -> list:
    return re.findall(r"\{ n: \d, id: '[a-z]+', label: '([^']+)' \}", STATE)


def test_every_bold_label_of_the_contract_is_on_the_page():
    text, fpca = web_text(), fluoviz_text()
    missing = [lb for lb in labels() if not present(lb, text) and not (fpca and lb in fpca)]
    assert not missing, missing


def test_every_interface_word_of_the_guide_is_in_the_contract():
    ui = norm(UI)
    words = {norm(m.group(1)) for m in re.finditer(r"<Ui>(.*?)</Ui>", HELP)}
    missing = [w for w in sorted(words) if w not in ui]
    assert not missing, missing


def test_the_stepper_has_nine_steps_named_in_the_contract_and_the_guide():
    steps = steps_of_the_page()
    assert len(steps) == 9 and steps[0] == "1 · What to model" and steps[-1] == "9 · Use", steps
    for s in steps:
        assert f"**{s}**" in UI, s
        assert f"<Ui>{s}</Ui>" in HELP, s


def test_the_guide_has_a_page_for_the_steps_and_its_page_numbers_exist():
    ids = re.findall(r"page\('([a-z]+)'", HELP)
    assert ids[:2] == ["what", "steps"] and len(ids) == len(set(ids)) >= 15, ids
    for n in re.findall(r"\bpages? (\d+)", HELP):
        assert 1 <= int(n) <= len(ids), n
    for to in re.findall(r'<GLink to="([a-z]+)"', HELP):
        assert to in ids, to


def test_the_guide_does_not_speak_of_the_old_single_page():
    for old in ("settings card", "the card: choose", "tab <Ui>Checks</Ui>", "tab <Ui>Use</Ui>", "Advanced: priors, grid, basis and sampler", "end of the <Ui>Scores</Ui> tab"):
        assert old not in HELP, old


def test_the_templates_compile_at_run_time():
    for body in re.findall(r"`([^`]*)`\)", HELP):
        assert not re.search(r"<(?![A-Za-z/!])", body), "a '<' that is not a tag: write &lt;"


def test_every_component_the_page_imports_exists():
    page = (WEB / "page.js").read_text(encoding="utf-8")
    for rel in re.findall(r"from '\./(components/[A-Za-z]+\.js)'", page):
        assert (WEB / rel).exists(), rel
    for f in (WEB / "components").glob("*.js"):
        for rel in re.findall(r"from '\./([A-Za-z]+\.js)'", f.read_text(encoding="utf-8")):
            assert (WEB / "components" / rel).exists(), (f.name, rel)
    assert not (WEB / "components" / "PlusSettings.js").exists(), "the settings card of 1.0 is split into the steps"

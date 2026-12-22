"""The Help guide and the interface contract (``docs/ui.md``): the labels are on the pages, the words of the guide are in the contract, the links and imports lead somewhere, the caveats are explained."""
import json
import os
import re
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1]
WEB = ADDON / "web"
UI = (ADDON / "docs" / "ui.md").read_text(encoding="utf-8")
PAGES = (WEB / "help" / "pages.js").read_text(encoding="utf-8")
MAN = json.loads((ADDON / "manifest.json").read_text(encoding="utf-8"))
FLUOVIZ = Path(os.environ.get("FLUOVIZ_DIR") or ADDON.parents[2] / "80_fluoViz")
CORE_PAGES = {"Metadata & features", "Saved models"}


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("&amp;", "&")).strip()


def test_every_bold_label_of_the_contract_is_on_a_page():
    text = norm("\n".join(p.read_text(encoding="utf-8") for p in WEB.rglob("*.js") if "help" not in p.parts) + json.dumps(MAN, ensure_ascii=False))
    labels = {norm(m) for m in re.findall(r"\*\*([^*]+)\*\*", UI)}
    assert len(labels) > 50
    missing = [x for x in sorted(labels) if x not in text]
    assert not missing, missing


def test_every_interface_word_of_the_guide_is_in_the_contract():
    words = {norm(w) for w in re.findall(r"<Ui>(.*?)</Ui>", PAGES, flags=re.S)}
    assert len(words) > 25
    missing = [w for w in sorted(words) if w not in CORE_PAGES and w not in norm(UI)]
    assert not missing, missing


def test_the_links_of_the_guide_and_the_pages_lead_to_pages_that_exist():
    ids = set(re.findall(r"^export const \w+Page = page\('(\w+)'", PAGES, flags=re.M))
    assert ids == {"start", "removals", "selectivity", "doses", "isotherm", "limits"}
    assert set(re.findall(r'<GLink to="(\w+)"', PAGES)) <= ids
    assert set(re.findall(r'<PLink path="([^"]+)"', PAGES)) <= {"/removals", "/doses", "/metadata", "/models"}
    for f in ("removals.js", "doses.js"):
        assert re.search(r"topic: '(\w+)'", (WEB / f).read_text(encoding="utf-8")).group(1) in ids
    assert "addon:treatment:treatment" in (WEB / "help" / "parts.js").read_text(encoding="utf-8") and MAN["provides"]["help_tabs"][0]["key"] == "treatment"


def test_every_name_imported_from_fluoviz_exists():
    root = FLUOVIZ / "fluoviz" / "web" / "js"
    for f in WEB.rglob("*.js"):
        for names, target in re.findall(r"import\s*\{([^}]*)\}\s*from\s*'/static/js/([\w./]+)'", f.read_text(encoding="utf-8")):
            text = (root / target).read_text(encoding="utf-8")
            for n in names.split(","):
                n = n.split(" as ")[0].strip()
                assert re.search(rf"export\s+(?:async\s+)?(?:const|let|function\*?|class)\s+{n}\b|export\s*\{{[^}}]*\b{n}\b", text), f"{f.name}: {n} from {target}"


def test_the_help_explains_the_warnings_and_names_the_literature_it_cites():
    for w in ("weighted mean", "composition", "above 1 is not a sign of unfavourable adsorption", "does not adsorb", "Dilution", "S stands on both axes", "between 20 and 90 %"):
        assert w in PAGES, w
    refs = PAGES[PAGES.index("<h2>References</h2>"):]
    body = PAGES[:PAGES.index("<h2>References</h2>")]
    for name, year in re.findall(r"(Coble|Chen|Murphy|Wünsch|Kinniburgh|El-Khaiary|Tran|Schmit|Najm|Knappe|Zietzschmann|Altmann)[^()<;]*?\(?(\d{4})", body):
        assert re.search(rf"<li>{name}[^<]*\({year}\)", refs), (name, year)


def test_both_entries_of_the_sidebar_open_one_module_that_knows_their_addresses():
    """FluoViz 1.3.2 to 1.3.4 keep one page for every add-on: two modules would show whichever was opened first."""
    nav = MAN["provides"]["nav"]
    text = (WEB / "page.js").read_text(encoding="utf-8")
    assert {n["page"] for n in nav} == {"web/page.js"} and all(f"'{n['path']}':" in text for n in nav)

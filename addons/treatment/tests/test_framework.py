"""The add-on and the framework: a valid manifest, no heavy library, the zip, the versions, no trace of internal reports in what people read."""
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

from fluoviz.addons import manifest as mf

ADDON = Path(__file__).resolve().parents[1]
ROOT = ADDON.parents[1]
MAN = json.loads((ADDON / "manifest.json").read_text(encoding="utf-8"))


def test_the_manifest_is_valid_and_needs_no_library():
    m = mf.validate_manifest(MAN)
    assert m.id == "treatment" and m.conda == {"all": []} and m.extra_download_mb == 0 and MAN["requires_fluoviz"] == ">=1.3.2,<2"
    assert [n["path"] for n in MAN["provides"]["nav"]] == ["/removals", "/doses"] and all(n["badge"] == "add-on" and n["group"] == "Experimental methods" and (ADDON / n["page"]).is_file() for n in MAN["provides"]["nav"])
    assert "experimental" in MAN["summary"]


def test_the_versions_and_the_kinds_agree():
    import fluoviz_addon_treatment as a
    from fluoviz_addon_treatment.server.common import DOSES, REMOVALS
    assert a.__version__ == MAN["version"] and [k["kind"] for k in MAN["provides"]["result_kinds"]] == [REMOVALS, DOSES]


def test_importing_the_add_on_loads_no_heavy_library():
    code = (f"import sys; sys.path[:0] = [{str(ADDON)!r}, {str(ADDON.parent / 'common')!r}, {str(ROOT.parent / '80_fluoViz')!r}]; import fluoviz_addon_treatment; from fluoviz_addon_treatment.server import router; "
            "bad = [m for m in ('torch', 'tensorflow') if m in sys.modules]; assert not bad, bad; print('ok')")
    r = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-800:]


def test_the_build_makes_the_zip(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_addon.py"), "treatment", "--out", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    names = zipfile.ZipFile(tmp_path / f"treatment-{MAN['version']}.zip").namelist()
    top = f"treatment-{MAN['version']}/"
    for must in ("manifest.json", "fluoviz_addon_treatment/core/dose.py", "web/removals.js", "web/doses.js", "web/help.js", "web/components/Shared.js", "web/css/treatment.css"):
        assert top + must in names, must
    assert not any("/tests/" in n or "__pycache__" in n for n in names)


def test_no_text_names_an_internal_report():
    for f in [*ADDON.rglob("*.py"), *ADDON.rglob("*.js"), *ADDON.rglob("*.md"), *ADDON.rglob("*.json")]:
        assert not re.search("FV-" + "(AW|REV)", f.read_text(encoding="utf-8")), f

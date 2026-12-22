"""End-to-end flow of the two pages in a real browser (Chrome through the DevTools protocol, ``cdp.py``), with assertions.

    <FluoViz python> tests/e2e/flow_treatment.py [--url http://127.0.0.1:8765] [--shots DIR]

Without ``--url`` it starts FluoViz with the add-on in development mode, on a free port, with the synthetic treatment project of the tests and a PARAFAC model fitted to it.  With ``--url`` it uses a
server that is running and has that project open (an installed add-on, for example).  Run it with the FluoViz environment and FluoViz on ``PYTHONPATH``.  Exit status 0 = every assertion passed."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ADDON = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ADDON / "tests"), str(ADDON), str(ADDON.parent / "common")]

from cdp import Chrome, free_port        # noqa: E402

FAILS: list[str] = []


def check(cond, msg: str) -> None:
    if not cond:
        FAILS.append(msg)
        print("FAIL:", msg, flush=True)


def serve() -> str:
    import uvicorn

    import api_support as A
    S, app = A.make_app(Path(tempfile.mkdtemp(prefix="treat-ws-")))
    A.load_project(S)
    S.save_now()
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.1)
    url = f"http://127.0.0.1:{port}"
    fit(url)
    return url


def call(url: str, body=None) -> dict:
    rq = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(rq))


def fit(url: str) -> None:
    j = call(f"{url}/api/parafac/fit", {"nfac": 4, "n_starts": 6, "seed": 1, "constraints": "nonneg", "normalize": "unit_norm"})["job_id"]
    while call(f"{url}/api/jobs/{j}")["status"] in ("queued", "running"):
        time.sleep(0.3)


def flow(url: str, width: int, dark: bool, shots: Path | None) -> None:
    tag = f"{width}{'_dark' if dark else ''}"
    with Chrome(width=width, dark=dark) as ch:
        def shot(name):
            time.sleep(1.0)
            check(not ch.hscroll(), f"{tag}: {name} scrolls sideways")
            if shots:
                shots.mkdir(parents=True, exist_ok=True)
                ch.screenshot(str(shots / f"{name}_{tag}.png"))

        # ---- removals
        ch.goto(f"{url}/#/removals")
        ch.wait("document.querySelector('[data-tr-page=removals] [data-tr-picker]')", 40, "the page Removals")
        check(ch.count("[data-tr-readout^='component:']") == 4, f"{tag}: the four components are offered")
        ch.pick_var("[data-tr-step]", key="meta:point")
        ch.wait("document.querySelector('[data-tr-before]')?.value === 'GAC inlet' && document.querySelector('[data-tr-after]').value === 'GAC outlet'", 10, "the two levels")
        ch.pick_var("[data-tr-pair]", key="meta:campaign")
        ch.wait("(document.querySelector('[data-tr-check]')||{}).innerText?.includes('16 pairs')", 10, "the number of pairs")
        for k in ("region:IV", "region:V", "component:1", "component:2", "component:3", "component:4"):
            if ch.eval(f"document.querySelector('[data-tr-readout=\"{k}\"]').getAttribute('aria-pressed')") != "true":
                ch.click(f"[data-tr-readout='{k}']")
        ch.set_value("[data-tr-wl]", "254", "input")
        ch.click("[data-tr-wl-add]")
        ch.wait("document.querySelector('[data-tr-readout=\"abs:254\"]')", 5, "the absorbance chip")
        ch.click(".tr-stands summary")
        ch.eval("""(()=>{const e=document.querySelector('[data-tr-stands="region:IV"]'); e.selectedIndex=1; e.dispatchEvent(new Event('change')); return true;})()""")
        n = ch.count("[data-tr-page=removals] .js-plotly-plot")
        ch.click("[data-tr-run]")
        ch.wait("document.querySelector('[data-tr-summary]') && document.querySelectorAll('[data-tr-page=removals] .js-plotly-plot').length >= 2 && document.querySelector('[data-tr-page]').dataset.busy === '0'", 60, "the removals")
        time.sleep(1)
        check(ch.count("[data-tr-summary] tbody tr") == 9, f"{tag}: nine rows, not {ch.count('[data-tr-summary] tbody tr')} (charts before: {n})")
        check(ch.count("[data-tr-contrasts] tbody tr") == 36, f"{tag}: 36 differences")
        t = ch.text("[data-tr-limits]")
        check("weighted mean" in t and "composition" in t, f"{tag}: the limits")
        check("undefined" not in ch.text("[data-tr-page]") and "NaN" not in ch.text("[data-tr-page]"), f"{tag}: undefined or NaN on Removals")
        shot("removals")

        # ---- doses
        ch.goto(f"{url}/#/doses")
        ch.wait("document.querySelector('[data-tr-page=doses] [data-tr-picker]')", 40, "the page Dose series")
        ch.pick_var("[data-tr-dose]", key="meta:dose")
        ch.pick_var("[data-tr-series]", key="meta:water")
        ch.wait("document.querySelectorAll('[data-tr-page=doses] [data-tr-check] li').length === 3", 10, "three series")
        for sel in ("[data-tr-isotherm]", "[data-tr-dilutions]"):
            ch.eval(f"(()=>{{const e=document.querySelector({json.dumps(sel)}); const i=e.matches('input')?e:e.querySelector('input'); if(i&&!i.checked) i.click(); return true;}})()")
        ch.set_value("[data-tr-at]" if ch.eval("document.querySelector('[data-tr-at]').matches('input')") else "[data-tr-at] input", "10")
        ch.click("[data-tr-run]")
        ch.wait("document.querySelector('[data-tr-doses]') && document.querySelector('[data-tr-page]').dataset.busy === '0'", 120, "the dose series")
        time.sleep(1)
        check(ch.count("[data-tr-doses] tbody tr") == 2, f"{tag}: two rows of doses")
        check(ch.count("[data-tr-iso-table] tbody tr") == 3, f"{tag}: three fits of the apparent isotherm")
        check(ch.count("[data-tr-dilution-result] tbody tr") == 2, f"{tag}: the comparison of the dilutions")
        check(ch.text("h1").startswith("Dose series"), f"{tag}: the title")
        check("undefined" not in ch.text("[data-tr-page]") and "NaN" not in ch.text("[data-tr-page]"), f"{tag}: undefined or NaN on Dose series")
        shot("doses")
        ch.click_text(".switch, label", "Logarithmic dose")
        shot("doses_log")
        ch.click("[data-tr-show='1']")
        ch.click("[data-tr-iso='1']")
        time.sleep(0.5)
        check("Peak C" in ch.text("[data-tr-page]"), f"{tag}: another read-out")
        ch.goto(f"{url}/#/removals")
        ch.wait("document.querySelector('[data-tr-page=removals] [data-tr-summary]')", 20, "Removals again, as it was left")
        ch.goto(f"{url}/#/pca")
        ch.wait("!document.querySelector('[data-tr-page]')", 20, "a page of FluoViz")
        ch.goto(f"{url}/#/doses")
        ch.wait("document.querySelector('[data-tr-page=doses] [data-tr-doses]')", 20, "Dose series again, as it was left")

        # ---- help
        ch.click("[data-tr-howto]")
        ch.wait("document.querySelector('[data-tr-guide-title]')", 20, "the guide")
        check(ch.text("[data-tr-guide-title]") == "Dose series", f"{tag}: the button opens the page of the guide")
        for i in range(6):
            ch.click("[data-tr-guide] .guide-link", i)
            time.sleep(0.3)
            check(len(ch.text(".guide-body")) > 600, f"{tag}: page {i + 1} of the guide")
            if i in (0, 4):
                shot(f"help{i + 1}")
        check(not ch.errors, f"{tag}: console: {ch.errors[:4]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--shots", type=Path)
    a = ap.parse_args()
    base = a.url or serve()
    for w, dk in ((1300, False), (1300, True), (600, False)):
        flow(base, w, dk, a.shots)
    print("FAILED" if FAILS else "all passed", len(FAILS))
    sys.exit(bool(FAILS))

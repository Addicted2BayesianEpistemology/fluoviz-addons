"""End-to-end flow of the Non-negative latent classes add-on in a real browser (Chrome through the DevTools protocol, ``tests/e2e/cdp.py``), with assertions.

    FLUOVIZ_MBLFPLUS_ENGINE=<env with cmdstan> <FluoViz python> tests/e2e/flow_mblfplus.py [--kind mvtblf_plus|bfp] [--n-dark N] [--slack] [--dark] [--shots DIR] [--width 1300]

It starts FluoViz with the add-on loaded in development mode in this process, on a free port, with the small synthetic project of ``tests/support.py`` (EEMs of two classes,
absorbance spectra, a numeric covariate ``dose``), checks the settings card, the engine card and the summary of POST /check, chooses the covariate, fits with the quick preset,
opens every tab of the result (and one sample in the Samples tab), the Help guide page by page, a 600 px window (no sideways scroll), and finally looks at the console.
Exit status 0 = every assertion passed.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ADDON = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ADDON / "tests"), str(ADDON), str(ADDON.parent / "common")]

from cdp import Chrome, free_port        # noqa: E402

FAILS: list[str] = []
SHOTS: Path | None = None
LONG = 2400
STATE = "/addon-web/mblfplus/web/components/PlusState.js"


def check(cond, what):
    if not cond:
        FAILS.append(what)
        print("FAIL:", what, flush=True)
    else:
        print("ok  :", what, flush=True)


def shot(ch, name):
    if SHOTS:
        ch.screenshot(str(SHOTS / f"{name}.png"))


def start(port: int):
    import uvicorn
    import support as T
    S, app, active = T.make_app(Path(tempfile.mkdtemp(prefix="mblfplus-ws-")))
    assert active, "the add-on was not started by FluoViz's add-on framework"
    T.load_project(S)
    if hasattr(S, "save_now"):
        S.save_now()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.1)
    return S, server


def tab(ch, label):
    ok = ch.eval(f"(() => {{ const b = [...document.querySelectorAll('[data-mblfplus-tabs] button')].find((x) => x.textContent.trim().startsWith({label!r})); if (b) b.click(); return !!b; }})()")
    time.sleep(0.8)
    return ok


def seg(ch, selector, label):
    return ch.eval(f"(() => {{ const b = [...document.querySelectorAll('{selector} button')].find((x) => x.textContent.trim().startsWith({label!r})); if (b) b.click(); return !!b; }})()")


def main() -> int:
    global SHOTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="mvtblf_plus", choices=["bfp", "mvtblf_plus"])
    ap.add_argument("--n-dark", type=int, default=0, help="dark classes (BFP or MvtBLF+, with the absorbance)")
    ap.add_argument("--slack", action="store_true", help="BFP: the slack")
    ap.add_argument("--dark", action="store_true", help="the dark theme")
    ap.add_argument("--shots", default=None)
    ap.add_argument("--width", type=int, default=1300)
    a = ap.parse_args()
    if a.shots:
        SHOTS = Path(a.shots)
        SHOTS.mkdir(parents=True, exist_ok=True)
    port = free_port()
    S, server = start(port)
    url = f"http://127.0.0.1:{port}/#/mblfplus"
    try:
        with Chrome(width=a.width, dark=a.dark) as ch:
            ch.goto(url)
            ch.wait("document.querySelector('[data-mblfplus-page]')", 60, "the page")
            check("Non-negative latent classes" in ch.text("h1"), "the page title")
            check(ch.count("[data-mblfplus-addon-pill]") == 1, "the add-on pill")
            ch.wait("document.querySelector('[data-mblfplus-settings] [data-mblfplus-kind]')", 30, "the settings card")
            check(ch.count("[data-mblfplus-noresult]") == 1, "no model yet")
            ch.wait("document.querySelector('[data-mblfplus-engine][data-state=\"ready\"]')", 60, "the engine is ready")
            check(ch.count("[data-mblfplus-engine-remove]") == 1 or "shared" in ch.text("[data-mblfplus-engine]").lower() or ch.count("[data-mblfplus-engine-remove]") == 0, "the engine card")
            # the summary of POST /check with the defaults (the absorbance on: one sample has none)
            ch.wait("document.querySelector('[data-mblfplus-check-table] tbody tr')", 60, "the check of the request")
            txt = ch.text("[data-mblfplus-check]")
            check("points" in txt and "basis functions" in txt.lower(), "the check lists points and basis functions")
            check(ch.count("[data-mblfplus-check-table] tbody tr") == 2, "two measurements (EEM and absorbance)")
            check("23" in ch.text("[data-mblfplus-check] .fp-stat"), "23 samples used")
            check("S03" in ch.text("[data-mblfplus-dropped]"), "the sample without an absorbance spectrum is listed as left out")
            check("resolves the data" in txt, "the basis check")
            shot(ch, "01-settings-check")
            # the settings: the model, the covariate, the quick preset; the advanced disclosure
            check(seg(ch, "[data-mblfplus-kind]", "BFP" if a.kind == "bfp" else "MvtBLF+"), "the choice of the model")
            time.sleep(0.4)
            if a.kind == "bfp":
                check(ch.count("[data-mblfplus-link]") == 1 and ch.count("[data-mblfplus-slack]") == 1, "the link and the slack of BFP")
            ch.click('[data-mblfplus-cov="meta:dose"] input')
            ch.wait("document.querySelector('[data-mblfplus-check]').innerText.includes('Covariates: dose')", 60, "the check with the covariate")
            check(seg(ch, "[data-mblfplus-preset]", "Quick"), "the quick preset")
            ch.click("[data-mblfplus-advanced] summary")
            time.sleep(0.4)
            check(ch.count("[data-mblfplus-prior]") >= 3 and ch.count("[data-mblfplus-grid]") == 3 and ch.count("[data-mblfplus-basis]") >= 5, "the advanced priors, grid and basis")
            shot(ch, "02-advanced")
            ch.click("[data-mblfplus-advanced] summary")
            # (the quick look of the add-on, as the API tests use it: 2 chains of 250 + 200 iterations)
            ch.eval(f"(async () => {{ const m = await import('{STATE}'); Object.assign(m.P.set, {{ K: 2, n_dark: {a.n_dark}, slack: {'true' if a.slack else 'false'}, custom: true, chains: 2, warmup: 250, draws: 200, keep: 200 }}); return true; }})()", await_promise=True)
            ch.wait("!document.querySelector('[data-mblfplus-run]').disabled", 90, "the fit button is enabled")
            ch.click("[data-mblfplus-run]")
            ch.wait("document.querySelector('[data-mblfplus-page]').getAttribute('data-busy') === '1' || document.querySelector('[data-mblfplus-classes]')", 30, "the fit is running")
            check("Fitting the model" in ch.text("[data-mblfplus-fit]"), "the progress bar of the fit")
            time.sleep(3)
            shot(ch, "03-fitting")
            t0 = time.time()
            ch.wait("document.querySelector('[data-mblfplus-classes]') || document.querySelector('[data-mblfplus-fit-error]')", LONG, "the results after the fit")
            if ch.count("[data-mblfplus-fit-error]"):
                shot(ch, "04-fit-error")
                raise RuntimeError("the fit failed: " + ch.text("[data-mblfplus-fit-error]"))
            print(f"      (the fit took {time.time() - t0:.0f} s)", flush=True)
            time.sleep(1.5)
            shot(ch, "04-classes")
            n_thumbs = ch.count("[data-mblfplus-class]")
            check(n_thumbs == 2 + a.n_dark, f"one picture per class ({n_thumbs})")
            ch.click('[data-mblfplus-class="1"]')
            ch.wait("document.querySelector('[data-mblfplus-class-detail=\"Class 2\"]')", 10, "the second class")
            if a.kind == "bfp":
                check("Emission and excitation spectra" in ch.text("[data-mblfplus-classes]"), "the spectra of a BFP class")
                check("quantum yield" in ch.text("[data-mblfplus-classes]").lower(), "the apparent quantum yield (linked to the absorbance)")
            check("Absorbance of the class" in ch.text("[data-mblfplus-classes]"), "the absorbance of a class")
            seg(ch, "[data-mblfplus-stat]", "95")
            time.sleep(0.6)
            shot(ch, "04-class2-q95")
            check(ch.count("[data-mblfplus-caveats] li") >= 3, "the box 'What this cannot tell you'")
            labels = ch.eval("[...document.querySelectorAll('[data-mblfplus-tabs] button')].map((b) => b.textContent.trim())")
            check(labels == ["Classes", "Scores", "Covariates", "Measurement error", "Samples", "Checks"], f"the six tabs ({labels})")
            check(tab(ch, "Scores"), "the tab Scores")
            ch.wait("document.querySelector('[data-mblfplus-scores] .js-plotly-plot') && document.querySelector('[data-mblfplus-scores-table] tbody tr')", 30, "the scores")
            check(ch.count("[data-mblfplus-scores-table] tbody tr") == 23 and ch.count("[data-mblfplus-export]") == 1, "the table of the scores and the CSV")
            check("mblfplus_c1" in ch.text("[data-mblfplus-scores]"), "the names of the published variables")
            time.sleep(0.8)
            shot(ch, "05-scores")
            check(tab(ch, "Covariates"), "the tab Covariates")
            ch.wait("document.querySelector('[data-mblfplus-cov-table] tbody tr')", 30, "the covariate table")
            check(ch.count("[data-mblfplus-feasible]") == 2 + a.n_dark and "to" in ch.text("[data-mblfplus-feasible]"), "the feasible range next to every ratio")
            check(ch.count("[data-mblfplus-prior-set]") == 2 + a.n_dark, "what sets each interval (the data or the prior)")
            time.sleep(0.8)
            shot(ch, "06-covariates")
            check(tab(ch, "Measurement error"), "the tab Measurement error")
            ch.wait("document.querySelectorAll('[data-mblfplus-noise-mode]').length === 2", 30, "the measurement error of both measurements")
            check(ch.count("[data-mblfplus-noise-table] tbody tr") >= 6, "posterior against the prior: floor, coefficient of variation, sharpness, knee")
            time.sleep(0.8)
            shot(ch, "07-noise")
            check(tab(ch, "Samples"), "the tab Samples")
            ch.wait("document.querySelector('[data-mblfplus-sample]')", 60, "the first sample")
            first = ch.eval("document.querySelector('[data-mblfplus-sample]').getAttribute('data-mblfplus-sample')")
            ch.eval("(() => { const h = [...document.querySelectorAll('[data-mblfplus-samples-table] th')].find((x) => x.textContent.includes('Misfit, fluorescence')); if (h) { h.click(); h.click(); } return !!h; })()")
            time.sleep(0.4)
            sid = ch.eval("(() => { const r = document.querySelectorAll('[data-mblfplus-samples-table] tbody tr')[0]; if (!r) return null; r.click(); return r.querySelector('td').textContent.trim(); })()")
            check(sid is not None, "the table of the samples")
            ch.wait(f"document.querySelector('[data-mblfplus-sample=\"{sid}\"]') && document.querySelectorAll('[data-mblfplus-part]').length > 0", 60, "the sample with the largest misfit")
            check(sid != first or ch.count("[data-mblfplus-samples-table] tbody tr.on") == 1, "a sample is chosen from the table")
            check(ch.count("[data-mblfplus-part]") == 2, "each class's part of the sample")
            check(seg(ch, "[data-mblfplus-sample-view]", "Residual"), "the residual of the sample")
            time.sleep(1.0)
            check("Absorbance: measured, fitted" in ch.text("[data-mblfplus-samples]"), "the absorbance of the sample")
            shot(ch, "08-samples")
            check(tab(ch, "Checks"), "the tab Checks")
            ch.wait("document.querySelector('[data-mblfplus-diagnostics]') && document.querySelector('[data-mblfplus-adequacy] tbody tr')", 30, "the checks")
            check("R-hat" in ch.text("[data-mblfplus-diagnostics]") and ch.count("[data-mblfplus-checks] [data-mblfplus-verdict]") == 1, "the verdict and the diagnostics")
            shot(ch, "09-checks")
            # the settings of the model back into the card
            ch.click("[data-mblfplus-use-settings]")
            time.sleep(0.4)
            check(ch.eval(f"(async () => {{ const m = await import('{STATE}'); return m.P.set.covariates.join(',') === 'meta:dose' && m.P.set.kind === {a.kind!r}; }})()", await_promise=True),
                  "the settings of the model are put back in the card")
            # the guide, page by page
            ch.goto(f"http://127.0.0.1:{port}/#/help?tab=addon:mblfplus:mblfplus")
            ch.wait("document.querySelector('[data-mblfplus-guide-title]')", 30, "the guide")
            topics = ch.eval("[...document.querySelectorAll('[data-mblfplus-guide] [data-topic]')].map((b) => b.getAttribute('data-topic'))")
            check(len(topics) >= 6, f"the pages of the guide ({topics})")
            titles = []
            for t in topics:
                ch.click(f'[data-mblfplus-guide] [data-topic="{t}"]')
                time.sleep(0.4)
                titles.append(ch.text("[data-mblfplus-guide-title]"))
                if t == "feasible":
                    shot(ch, "10-guide-feasible")
            check(len(set(titles)) == len(topics), "every page of the guide opens")
            check("feasible set" in " ".join(titles).lower(), "the guide page about the feasible set")
            ch.goto(url)
            ch.wait("document.querySelector('[data-mblfplus-page]') && document.querySelector('[data-mblfplus-tabs]')", 60, "back to the page")
            tab(ch, "Classes")
            ch.call("Emulation.setDeviceMetricsOverride", width=600, height=900, deviceScaleFactor=1, mobile=False)
            ch.width = 600
            time.sleep(1.5)
            check(not ch.hscroll(), "no sideways scroll at 600 px")
            shot(ch, "11-narrow")
            for label in ("Covariates", "Measurement error", "Samples", "Checks"):
                tab(ch, label)
                time.sleep(1.0)
                check(not ch.hscroll(), f"no sideways scroll at 600 px ({label})")
            shot(ch, "11-narrow-checks")
            errs = [e for e in ch.errors if "favicon" not in e]
            check(not errs, "no console errors" + (f": {errs[:3]}" if errs else ""))
    except Exception:                                                             # noqa: BLE001
        traceback.print_exc()
        FAILS.append("the flow stopped")
    finally:
        server.should_exit = True
        if hasattr(S, "shutdown"):
            S.shutdown()
    print(f"\n{len(FAILS)} failure(s)" if FAILS else "\nall passed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

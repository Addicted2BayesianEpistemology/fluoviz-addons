"""End-to-end flow of the Non-negative latent classes add-on in a real browser (Chrome through the DevTools protocol, ``tests/e2e/cdp.py``), with assertions.

    cd <FluoViz>; PYTHONPATH=$PWD FLUOVIZ_MBLFPLUS_ENGINE=<env with cmdstan> runtime/env/bin/python <add-on>/tests/e2e/flow_mblfplus.py \
        [--kind mvtblf_plus|bfp] [--n-dark N] [--slack] [--dark] [--no-scan] [--shots DIR] [--width 1300]

It starts FluoViz with the add-on loaded in development mode in this process, on a free port, with the small synthetic project of ``tests/support.py`` (EEMs of two classes,
absorbance spectra, a numeric covariate ``dose``, a category ``site``), and walks the nine steps of the page (1.1.0):
  1 What to model: the measurements, the samples used and left out (S03 has no absorbance spectrum), the covariate dose and the category site (against the reference b),
    "Use samples that lack the absorbance" (the check then counts every sample), "Use the recommended settings" (which opens step 5);
  2 Domain: the points of the model (Automatic, a share evenly spread with its spacing, where the samples bend with the density charts, the spacings of an earlier version) and the time of a fit, against the limit of the basis, the map of the points, the mean EEM, the absorbance wavelengths; a narrower emission range gives fewer
    points and goes into the request; back to the defaults;
  3 Basis: what the data chose (kernel, length-scales, functions; 1.2.0), each given instead, Keep these as given values, the table "Does the basis resolve the data?", the one-click raise of the largest number of functions, the first basis functions (POST /basis-preview), the
    tensor-product basis;
  4 Model and sampler: the model (and for BFP the link, the slack, the deviation h and its own settings), the priors of the measurement error, the presets and Advanced,
    the leave-one-out switch, and a tiny scan of the numbers of classes (1 and 2) with its table, checklist and chart, then "Fit this one" (which opens step 5);
  5 Fit: the engine card, the summary "What will be fitted" with a button back to every step, the seed and the title, Fit the model with its progress; step 6 opens;
  6 Results: the tabs Classes (sizes, slack verdict, h, PARAFAC comparison), Scores (correlation), Covariates (feasible ranges, category contrasts), Measurement error,
    Samples (surprising samples by the leave-one-out, one sample);
  7 Prediction: the absorbance predicted from the EEM and the EEM predicted from the absorbance for one sample; the samples not in the fit (S03);
  8 Checks: the tabs Convergence (verdict, R-hat, chains agree, h), Leave-one-out, Basis, Stability (the scan of step 4), Versions;
  9 Use: the variables, the downloads (with OpenFluor for BFP), the methods paragraph and Copy, the clustering button, Save this model; the saved model is applied on the
    Saved models page to chosen samples and one of them is opened (its convergence is read in the words of the verdict the fit has).
Then the settings of the model back into steps 1 to 4, the choices after a reload and after another project epoch, the Help guide page by page, a 600 px window on every
step and tab (no sideways scroll), and the console.  Exit status 0 = every assertion passed.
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
STEP_LABELS = ["1 · What to model", "2 · Domain", "3 · Basis", "4 · Model and sampler", "5 · Fit", "6 · Results", "7 · Prediction", "8 · Checks", "9 · Use"]
CONVERGENCE_WORDS = {"ok": "passed its checks", "warn": "passed with warnings", "bad": "did not pass its checks"}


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


def js_state(ch, body: str):
    """Run ``body`` (JavaScript, with ``m`` = the module PlusState.js) and return its value."""
    return ch.eval(f"(async () => {{ const m = await import('{STATE}'); {body} }})()", await_promise=True)


def step(ch, n: int):
    ch.eval(f"document.querySelector('[data-fpca-step=\"{n}\"]').click()")
    ch.wait(f"document.querySelector('[data-fpca-panel=\"{n}\"]')", 20, f"step {n}")
    ch.eval("window.scrollTo(0, 0)")
    time.sleep(0.8)


def at_step(ch) -> int:
    return int(ch.eval("Number(document.querySelector('[data-mblfplus-page]').getAttribute('data-step'))") or 0)


def tabs_in(ch, sel):
    return ch.eval(f"[...document.querySelectorAll('{sel} button')].map((b) => b.textContent.trim())")


def tab(ch, label, sel="[data-mblfplus-tabs]"):
    ok = ch.eval(f"(() => {{ const b = [...document.querySelectorAll('{sel} button')].find((x) => x.textContent.trim().startsWith({label!r})); if (b) b.click(); return !!b; }})()")
    time.sleep(0.8)
    return ok


def seg(ch, selector, label):
    return ch.eval(f"(() => {{ const b = [...document.querySelectorAll('{selector} button')].find((x) => x.textContent.trim().startsWith({label!r})); if (b) b.click(); return !!b; }})()")


VIEW_LABELS = {"kernels": "Kernels", "variogram": "Semivariogram", "draws": "Draws", "truncation": "Truncation", "residuals": "Residuals"}


def views_drawn(ch, mode: str) -> list:
    """Show every view of the basis of ``mode`` under What the data chose; the views whose chart (or EEM pictures) did not appear."""
    missing = []
    for v, label in VIEW_LABELS.items():
        seg(ch, f'[data-mblfplus-view-pick="{mode}"]', label)
        sel = f'[data-mblfplus-view="{mode}:{v}"]'
        try:
            ch.wait(f"(() => {{ const e = document.querySelector('{sel}'); return !!e && (!!e.querySelector('.main-svg') || e.querySelectorAll('canvas, svg').length > 0); }})()", 30, f"the view {v}")
        except Exception:                                                        # noqa: BLE001 - reported as missing
            missing.append(v)
    seg(ch, f'[data-mblfplus-view-pick="{mode}"]', "Kernels")
    return missing


def switch(ch, selector):
    ch.eval(f"(() => {{ const s = document.querySelector('{selector}'); const i = s.querySelector('input') || s; i.click(); return true; }})()")


def main() -> int:
    global SHOTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="mvtblf_plus", choices=["bfp", "mvtblf_plus"])
    ap.add_argument("--n-dark", type=int, default=0, help="dark classes (BFP or MvtBLF+, with the absorbance)")
    ap.add_argument("--slack", action="store_true", help="BFP: the slack")
    ap.add_argument("--no-deviation", action="store_true", help="BFP: leave the deviation h from Kasha's rule off")
    ap.add_argument("--dark", action="store_true", help="the dark theme")
    ap.add_argument("--shots", default=None)
    ap.add_argument("--width", type=int, default=1300)
    ap.add_argument("--no-scan", action="store_true", help="leave out the scan of the numbers of classes")
    a = ap.parse_args()
    if a.shots:
        SHOTS = Path(a.shots)
        SHOTS.mkdir(parents=True, exist_ok=True)
    port = free_port()
    S, server = start(port)
    url = f"http://127.0.0.1:{port}/#/mblfplus"
    scan_rid = None
    try:
        with Chrome(width=a.width, dark=a.dark) as ch:
            ch.goto(url)
            ch.wait("document.querySelector('[data-mblfplus-page]')", 60, "the page")
            check("Non-negative latent classes" in ch.text("h1"), "the page title")
            check(ch.count("[data-mblfplus-addon-pill]") == 1, "the add-on pill")
            ch.wait("document.querySelector('[data-fpca-stepper]')", 30, "the stepper")
            labels = ch.eval("[...document.querySelectorAll('[data-fpca-step] .fp-lbl')].map((x) => x.textContent.trim())")
            check(labels == STEP_LABELS, f"the nine steps ({labels})")
            check(at_step(ch) == 1 and ch.count("[data-fpca-panel=\"1\"]") == 1, "the page opens on step 1")

            # ---------------------------------------------------------------- 1 · What to model
            ch.wait("document.querySelector('[data-mblfplus-what-n]')", 60, "the samples of the model")
            check("23" in ch.text("[data-mblfplus-what-n]"), "23 samples used (one has no absorbance spectrum)")
            check("S03" in ch.text("[data-mblfplus-dropped-table]") and "no absorbance spectrum" in ch.text("[data-mblfplus-dropped-table]"), "the sample left out and why")
            check("the absorbance spectra" in ch.text("[data-mblfplus-combo]"), "the sentence of what is modelled")
            check(ch.count("[data-fpca-panel='1'] .fp-explain, [data-fpca-panel='1'] details") >= 1 or "What this step does" in ch.text("[data-fpca-panel='1']"), "the explanation of the step")
            shot(ch, "01-what")
            # the samples that lack the absorbance: the switch, and the check counts them
            switch(ch, "[data-mblfplus-partial]")
            ch.wait("document.querySelector('[data-mblfplus-what-n]') && document.querySelector('[data-mblfplus-what-n]').textContent.includes('24')", 90, "the check with the samples that lack the absorbance")
            check(js_state(ch, "return m.P.set.partial === true;"), "the switch is in the settings")
            check(ch.count("[data-mblfplus-dropped-table]") == 0, "S03 is no longer left out")
            shot(ch, "01b-partial")
            switch(ch, "[data-mblfplus-partial]")
            ch.wait("document.querySelector('[data-mblfplus-what-n]') && document.querySelector('[data-mblfplus-what-n]').textContent.includes('23')", 90, "back to the samples with both measurements")
            # the recommended settings open step 5
            ch.click("[data-mblfplus-recommended]")
            time.sleep(0.8)
            rec = js_state(ch, "return [m.P.set.kind, m.P.set.K, m.P.set.preset, m.P.set.covariates.length, m.P.set.basis.max_basis];")
            check(rec[:4] == ["mvtblf_plus", 2, "quick", 0] and rec[4] == 60, f"the recommended settings ({rec})")
            check(at_step(ch) == 5, "the recommended settings open step 5")
            step(ch, 1)
            ch.click('[data-mblfplus-cov="meta:dose"] input')
            ch.wait("document.querySelector('[data-mblfplus-leftout-pre]').innerText.includes('Covariates: dose')", 60, "the check with the covariate")
            check(ch.count('[data-mblfplus-category="meta:site"]') == 1, "the category site is offered")
            ch.click('[data-mblfplus-category="meta:site"] input')
            time.sleep(0.4)
            js_state(ch, "m.P.set.categories['meta:site'].reference = 'b'; return true;")
            ch.wait("document.querySelector('[data-mblfplus-leftout-pre]').innerText.includes('site')", 60, "the check with the category")
            ch.eval("document.querySelector('[data-mblfplus-categories]').scrollIntoView()")
            shot(ch, "01c-covariates")

            # ---------------------------------------------------------------- 2 · Domain
            step(ch, 2)
            ch.wait("document.querySelector('[data-mblfplus-points]') && document.querySelector('[data-mblfplus-domain-map] .js-plotly-plot, [data-mblfplus-domain-map].js-plotly-plot')", 60, "the domain")
            full = js_state(ch, "return m.P.domain.ans ? [m.P.domain.ans.n_points, m.P.domain.ans.limit] : null;")
            check(full and full[0] > 100 and full[1] == 2500, f"the points of the model against the limit of the basis ({full})")
            check(ch.count("[data-mblfplus-domain-eem]") == 1 and ch.count("[data-mblfplus-domain-abs]") == 1, "the mean EEM and the absorbance wavelengths")
            check("of 368" in ch.text("[data-mblfplus-domain-stats]"), "the pixels of the domain against those of the instrument's grid")
            check(ch.count("[data-mblfplus-grid]") == 0 and ch.count("[data-mblfplus-points-control]") == 2 and ch.count("[data-mblfplus-coverage]") == 1,
                  "the choice of the points of every measurement (no spacing to type) and the minimum coverage")
            gives = ch.text('[data-mblfplus-points-gives="eem"]')
            check("All the data" in gives and "on average every" in gives, f"Automatic takes all the data of the small test EEM and says the spacing ({gives[:120]})")
            check(ch.count("[data-mblfplus-time]") == 1 and "about" in ch.text("[data-mblfplus-time]"), "how long a fit may take")
            check(ch.count("[data-mblfplus-points-over]") == 1, "the points over the mean EEM")
            shot(ch, "02-domain")
            # a share evenly spread: the user gives the share, the page says the spacing
            ch.eval("[...document.querySelectorAll('[data-mblfplus-points-method=\"eem\"] button')].find((b) => b.textContent.trim() === 'Evenly spread').click()")
            ch.wait("document.querySelector('[data-mblfplus-share=\"eem\"]')", 10, "the share field")
            js_state(ch, "m.P.set.points.eem_share = 0.3; return true;")
            ch.wait(f"(() => {{ const t = document.querySelector('[data-mblfplus-points]'); return !!t && !t.textContent.includes('{full[0]}'); }})()", 60, "fewer points with a share")
            ev = js_state(ch, "const a = m.P.domain.ans; return a ? [a.points.method, a.n_points, a.points.spacing, m.requestBody().input.points.eem, 'grid' in m.requestBody().input] : null;")
            check(ev and ev[0] == "even" and ev[1] < full[0] and ev[2][0] > 10 and ev[3] == "even" and ev[4] is False, f"a share evenly spread: fewer points, the spacing worked out, no grid sent ({ev})")
            g2 = ch.text('[data-mblfplus-points-gives="eem"]')
            check(f"{ev[1]} of the" in g2 and "on average every" in g2, f"the sentence says how many points and their mean spacing ({g2[:140]})")
            shot(ch, "02a-domain-even")
            # a share where the samples bend: the density along every axis
            js_state(ch, "m.P.set.points.eem = 'adaptive'; m.P.set.points.abs = 'adaptive'; m.P.set.points.abs_share = 0.4; return true;")
            ch.wait("document.querySelectorAll('[data-mblfplus-points-density] .js-plotly-plot, [data-mblfplus-points-density].js-plotly-plot').length >= 3", 60, "the density along every axis")
            ad = js_state(ch, "const a = m.P.domain.ans; return [a.points.method, !!a.curves, a.absorbance && a.absorbance.points.method];")
            check(ad == ["adaptive", True, "adaptive"], f"the placement where the samples bend, with its density along the emission, the excitation and the absorbance ({ad})")
            ch.eval("document.querySelector('[data-mblfplus-points-views]').scrollIntoView()")
            shot(ch, "02c-domain-adaptive")
            # a model of an earlier version keeps its spacings
            leg = js_state(ch, "const s = m.settingsFromParams({model: {}, sampler: {}, input: {grid: {em_step: 20, ex_step: 20, abs_step: 10}}}); return [s.points.eem, s.points.abs, s.grid.em_step];")
            check(leg == ["steps", "steps", 20], f"a model of an earlier version reads back with its spacings ({leg})")
            js_state(ch, "Object.assign(m.P.set.points, {eem: 'steps', abs: 'steps'}); Object.assign(m.P.set.grid, {em_step: 20, ex_step: 20, abs_step: 10}); return true;")
            ch.wait("document.querySelectorAll('[data-mblfplus-grid]').length === 3", 10, "the spacings of an earlier version")
            lg = js_state(ch, "const b = m.requestBody(); return [b.input.points.eem, b.input.grid && b.input.grid.em_step];")
            check(lg == ["steps", 20], f"its spacings go into the request ({lg})")
            ch.wait("(() => { const a = document.querySelector('[data-mblfplus-points-gives=\"eem\"]'); return !!a && a.textContent.includes('20'); })()", 60, "the spacing of 20 nm")
            shot(ch, "02d-domain-legacy")
            ch.click("[data-mblfplus-domain-reset]")
            time.sleep(0.6)
            check(js_state(ch, "return m.P.set.points.eem === 'auto' && m.P.set.points.abs === 'auto' && !('grid' in m.requestBody().input);"), "the points back to Automatic")
            ch.wait(f"(() => {{ const t = document.querySelector('[data-mblfplus-points]'); return !!t && t.textContent.includes('{full[0]}'); }})()", 60, "all the points again")
            switch(ch, "[data-mblfplus-em-range]")
            time.sleep(0.5)
            js_state(ch, "m.P.set.em_lo = 350; m.P.set.em_hi = 480; return true;")
            ch.wait(f"(() => {{ const t = document.querySelector('[data-mblfplus-points]'); return !!t && !t.textContent.includes('{full[0]}'); }})()", 60, "fewer points with a narrower emission range")
            got = js_state(ch, "return [m.requestBody().input.em_range, m.P.domain.ans && m.P.domain.ans.n_points];")
            check(got[0] == [350, 480] and got[1] < full[0], f"the emission range goes into the request and narrows the points ({got})")
            shot(ch, "02b-domain-range")
            ch.click("[data-mblfplus-domain-reset]")
            time.sleep(0.6)
            check(js_state(ch, "return m.requestBody().input.em_range === null && m.P.set.min_coverage === 0.5;"), "the domain back to the defaults")

            # ---------------------------------------------------------------- 3 · Basis
            step(ch, 3)
            ch.wait("document.querySelector('[data-mblfplus-check-table] tbody tr')", 60, "the check of the basis")
            check(ch.count("[data-mblfplus-check-table] tbody tr") == 2, "two measurements (EEM and absorbance)")
            check("resolves the data" in ch.text("[data-mblfplus-basis-check]") or "too smooth" in ch.text("[data-mblfplus-basis-check]"), "the verdict of the basis")
            ch.wait("document.querySelectorAll('[data-mblfplus-basis-eem] .eem-box, [data-mblfplus-basis-eem] > div').length >= 6", 90, "the first basis functions")
            check(ch.count("[data-mblfplus-basis-eem] > div") == 6 and ch.count("[data-mblfplus-basis-abs]") == 1, "six EEM basis functions and the absorbance ones")
            shot(ch, "03-basis")
            # 1.2.0: the kernel, the length-scales and the number of functions chosen from the data, each of them can be given
            ch.wait("document.querySelector('[data-mblfplus-chosen=\"fluorescence\"]') && document.querySelector('[data-mblfplus-chosen=\"absorbance\"]')", 90, "what the data chose")
            check(ch.count('[data-mblfplus-candidates="fluorescence"] tbody tr') == 4, "the four candidate kernels of the EEM")
            check("fits the log-shapes of the samples best" in ch.text('[data-mblfplus-chosen="fluorescence"]'), "the sentence of the choice (1.4.0: on the latent scale)")
            # the views that let a person judge the choice: every one draws, for the EEM and for the absorbance
            ch.wait("document.querySelector('[data-mblfplus-view-pick=\"fluorescence\"]') && document.querySelector('[data-mblfplus-view-pick=\"absorbance\"]')", 60, "the views of the basis")
            for mode in ("fluorescence", "absorbance"):
                miss = views_drawn(ch, mode)
                check(not miss, f"every view of the {mode} basis draws ({miss})")
            seg(ch, '[data-mblfplus-view-pick="fluorescence"]', "Draws")
            ch.wait("document.querySelectorAll('[data-mblfplus-views=\"fluorescence\"] .mblfplus-parts > div').length === 6", 30, "the draws and the samples of the EEM")
            check(ch.count('[data-mblfplus-views="fluorescence"] .mblfplus-parts > div') == 6, "three samples and three draws of the EEM")
            check("Class shapes drawn from the prior" in ch.text('[data-mblfplus-views="fluorescence"]'), "the draws are class shapes from the model's prior (1.4.0)")
            shot(ch, "03-views-draws")
            seg(ch, '[data-mblfplus-view-pick="absorbance"]', "Truncation")
            time.sleep(0.8)
            v = js_state(ch, "const a = m.P.preview.ans.modes.find((x) => x.name === 'absorbance').views; return [a.n, a.delta, a.delta_noise, a.semivariogram[0].curves.length];")
            check(v[0] >= 2 and abs(v[1] - 0.001) < 1e-9 and v[2] < v[1] and v[3] == 4, f"the truncation view of the absorbance: functions, delta, the noise level, four kernel curves ({v})")
            shot(ch, "03-views-truncation")
            for label, name in (("Semivariogram", "variogram"), ("Kernels", "kernels"), ("Residuals", "residuals"), ("Draws", "draws")):
                seg(ch, '[data-mblfplus-view-pick="absorbance"]', label)
                time.sleep(1.0)
                shot(ch, f"03-views-abs-{name}")
            seg(ch, '[data-mblfplus-view-pick="fluorescence"]', "Semivariogram")
            time.sleep(1.0)
            shot(ch, "03-views-eem-variogram")
            check(ch.count("[data-mblfplus-kernel]") == 2 and ch.count("[data-mblfplus-lengths]") == 2 and ch.count("[data-mblfplus-count]") == 2 and ch.count("[data-mblfplus-delta]") == 2,
                  "a kernel, length-scales and a number of functions for each measurement, and delta")
            # 1.4.0: the basis is chosen on the scale of the log-shapes and resolves the samples; the views say so
            sc = js_state(ch, "return m.P.check.ans.modes.map((x) => [x.name, x.choice.scale, x.choice.truncation.source, x.n_basis, x.choice.truncation.rule]);")
            check(all(x[1] == "latent" and x[3] >= (x[4] or 0) for x in sc), f"the basis chosen on the latent scale, at least the rule's number ({sc})")
            check(ch.count("[data-mblfplus-scale-data]") == 0, "no note of an earlier version on the latent scale")
            # the data scale of 1.3.0 (a model of an earlier version): the note, and the clean absorbance asks for a smaller share, offered by one click
            js_state(ch, "m.P.set.basis.scale = 'data'; return true;")
            ch.wait("document.querySelector('[data-mblfplus-scale-data]')", 10, "the note of the data scale")
            shot(ch, "03-basis-data-scale")
            ch.wait("document.querySelector('[data-mblfplus-raise=\"energy_abs\"]')", 90, "the offer of a smaller share left out for the absorbance")
            ch.click('[data-mblfplus-raise="energy_abs"]')
            time.sleep(0.4)
            got = js_state(ch, "return [m.P.set.basis.energy_abs, m.P.set.basis.energy];")
            check(got[0] > 0.999 and got[1] == 0.999, f"the smaller share fills in the setting of the absorbance only ({got})")
            ch.wait("!document.querySelector('[data-mblfplus-raise=\"energy_abs\"]') && document.querySelector('[data-mblfplus-check-table] tbody tr')", 90, "the check with the smaller share")
            check("too smooth" not in ch.text("[data-mblfplus-basis-check]"), "with it the basis of the absorbance resolves the data")
            shot(ch, "03-basis-delta")
            ch.click("[data-mblfplus-scale-latent]")
            time.sleep(0.4)
            check(js_state(ch, "return m.P.set.basis.scale;") == "latent" and ch.count("[data-mblfplus-scale-data]") == 0, "back to the latent scale by one click")
            for _ in range(90):                                                    # the check of the latent scale again, before the next steps
                if js_state(ch, "const a = m.P.check.ans; return !!(a && a.modes && a.modes.every((x) => x.choice.scale === 'latent'));"):
                    break
                time.sleep(1.0)
            chosen = js_state(ch, "const f = m.P.check.ans.modes.find((x) => x.name === 'fluorescence').choice; return [f.kernel, f.lengths, f.truncation.n];")
            check(seg(ch, '[data-mblfplus-lengths="fluorescence"]', "Given"), "the length-scales given")
            time.sleep(0.4)
            got = js_state(ch, "const b = m.requestBody().input.basis; return [b.lengths, b.em_lengthscale, b.ex_lengthscale];")
            check(got[0] == "given" and abs(got[1] - chosen[1][0]) < 0.01 * chosen[1][0], f"the given length-scales start from the fitted ones ({got}, {chosen})")
            ch.eval("(() => { const s = document.querySelector('[data-mblfplus-kernel=\"fluorescence\"]'); s.value = 'exp'; s.dispatchEvent(new Event('change')); })()")
            check(seg(ch, '[data-mblfplus-count="fluorescence"]', "Given"), "the number of functions given")
            time.sleep(0.4)
            got = js_state(ch, "const b = m.requestBody().input.basis; return [b.kernel, b.n_basis];")
            check(got == ["exp", chosen[2]], f"a given kernel and number of functions go into the request ({got})")
            ch.wait("(() => { const t = document.querySelector('[data-mblfplus-chosen=\"fluorescence\"]'); return !!t && t.textContent.includes('Exponential') && t.textContent.includes('given'); })()", 90, "the check with the given basis")
            follow = None
            for _ in range(300):
                follow = js_state(ch, "const a = m.P.preview.ans; if (!a) return null; const v = a.modes.find((x) => x.name === 'fluorescence').views; return v ? [v.n, v.semivariogram[0].curves.map((c) => c.kernel)] : null;")
                if follow and follow[0] == chosen[2] and follow[1] == ["exp"]:
                    break
                time.sleep(0.3)
            check(follow == [chosen[2], ["exp"]], f"the views follow the given kernel and number of functions ({follow})")
            seg(ch, '[data-mblfplus-view-pick="fluorescence"]', "Kernels")
            time.sleep(0.3)
            check("Only the Exponential kernel was fitted" in ch.text('[data-mblfplus-views="fluorescence"]'), "with a given kernel the kernels view says only that one was fitted")
            shot(ch, "03a-given")
            ch.click("[data-mblfplus-basis-reset]")
            time.sleep(0.4)
            check(js_state(ch, "const b = m.requestBody().input.basis; return b.kernel === 'auto' && b.lengths === 'auto' && b.n_basis === null;"), "the basis back to the defaults")
            ch.wait("document.querySelector('[data-mblfplus-keep=\"fluorescence\"]')", 90, "the choice again")
            ch.click('[data-mblfplus-keep="fluorescence"]')
            time.sleep(0.4)
            got = js_state(ch, "const b = m.requestBody().input.basis; return [b.kernel, b.lengths, b.n_basis];")
            check(got == [chosen[0], "given", chosen[2]], f"Keep these as given values ({got})")
            ch.click("[data-mblfplus-basis-reset]")
            time.sleep(0.4)
            # the length-scales of 1.1.0, given: the basis stops at its largest number of functions and the page offers the raise
            js_state(ch, "Object.assign(m.P.set.basis, { kernel: 'se', lengths: 'given', em_lengthscale: 30, ex_lengthscale: 20 }); return true;")
            ch.wait("document.querySelector('[data-mblfplus-suggest]')", 90, "the check with the length-scales of 1.1.0")
            check(ch.count("[data-mblfplus-suggest]") >= 1, "the check suggests raising the largest number of basis functions")
            need = ch.eval("(() => { const b = document.querySelector('[data-mblfplus-raise=\"max_basis\"]'); return b ? b.textContent : ''; })()")
            check(ch.count('[data-mblfplus-raise="max_basis"]') == 1, f"the button to raise the EEM basis ({need.strip()})")
            ch.click('[data-mblfplus-raise="max_basis"]')
            time.sleep(0.4)
            raised = js_state(ch, "return m.P.set.basis.max_basis;")
            check(raised and raised > 60, f"the raise fills in the setting ({raised})")
            ch.wait("!document.querySelector('[data-mblfplus-raise=\"max_basis\"]')", 60, "the suggestion goes away after the raise")
            check(ch.count("[data-mblfplus-basis]") >= 3, "the length-scales and the sizes of the basis")
            shot(ch, "03b-raised")
            ch.click("[data-mblfplus-basis-reset]")
            time.sleep(0.4)
            check(seg(ch, "[data-mblfplus-eem-basis]", "Tensor"), "the tensor-product basis")
            ch.wait("document.querySelector('[data-mblfplus-check-table] tbody tr')", 60, "the check with the tensor basis")
            time.sleep(1.0)
            shot(ch, "03c-tensor-basis")

            # ---------------------------------------------------------------- 4 · Model and sampler
            step(ch, 4)
            ch.wait("document.querySelector('[data-mblfplus-settings] [data-mblfplus-kind]')", 30, "the model")
            check(seg(ch, "[data-mblfplus-kind]", "BFP" if a.kind == "bfp" else "MvtBLF+"), "the choice of the model")
            time.sleep(0.4)
            if a.kind == "bfp":
                check(ch.count("[data-mblfplus-link]") == 1 and ch.count("[data-mblfplus-slack]") == 1, "the link and the slack of BFP")
                check(ch.count("[data-mblfplus-deviation]") == 1, "the switch of the deviation h (BFP linked to the absorbance)")
                check(ch.count("[data-mblfplus-bfp]") >= 2, "the settings of BFP")
            check(seg(ch, "[data-mblfplus-preset]", "Quick"), "the quick preset")
            ch.click("[data-mblfplus-noise-fold] summary")
            ch.click("[data-mblfplus-priors-fold] summary")
            ch.click("[data-mblfplus-advanced] summary")
            time.sleep(0.4)
            check(ch.count("[data-mblfplus-prior]") >= 6, "the other priors")
            check(ch.count("[data-mblfplus-noise-prior]") == 12, f"the priors of the measurement error, 6 per measurement ({ch.count('[data-mblfplus-noise-prior]')})")
            check(ch.count("[data-mblfplus-custom]") == 1 and ch.count("[data-mblfplus-adapt]") == 1 and ch.count("[data-mblfplus-loo]") == 1, "Advanced and the leave-one-out switch")
            js_state(ch, "m.P.set.noise_priors.fluorescence.cv = 0.04; return true;")
            shot(ch, "04-model")
            for f in ("[data-mblfplus-noise-fold]", "[data-mblfplus-priors-fold]", "[data-mblfplus-advanced]"):
                ch.click(f"{f} summary")
            # the scan: a tiny one, 1 and 2 classes of the chosen model, 2 chains of 150 + 100 iterations, with the leave-one-out of every fit
            if not a.no_scan:
                js_state(ch, f"Object.assign(m.P.set, {{ custom: true, chains: 2, warmup: 150, draws: 100, keep: 200, slack: {'true' if a.slack else 'false'} }}); Object.assign(m.P.scan.set, {{ kinds: [{a.kind!r}], K_min: 1, K_max: 2, stability: false }}); return true;")
                ch.eval("document.querySelector('[data-mblfplus-scan]').scrollIntoView()")
                ch.wait("!document.querySelector('[data-mblfplus-scan-run]').disabled", 90, "the scan button is enabled")
                check("Compare 2 fits" in ch.text("[data-mblfplus-scan-run]"), "the scan says how many fits it makes")
                shot(ch, "04b-scan-card")
                ch.click("[data-mblfplus-scan-run]")
                ch.wait("document.querySelector('[data-mblfplus-page]').getAttribute('data-busy') === '1' || document.querySelector('[data-mblfplus-scan-table]')", 30, "the scan is running")
                time.sleep(4)
                check("Fit 1 of 2" in ch.text("[data-mblfplus-scan]") or ch.count("[data-mblfplus-scan-table]") == 1, "the progress of the scan names the fit")
                step(ch, 5)
                check(ch.eval("document.querySelector('[data-mblfplus-run]').disabled") and "scan" in ch.text("[data-mblfplus-why]"), "no fit while the scan runs")
                check("Comparing the models" in ch.text("[data-mblfplus-page]"), "the progress of the scan is shown on the other steps")
                step(ch, 4)
                t0 = time.time()
                ch.wait("document.querySelector('[data-mblfplus-scan-table]') || document.querySelector('[data-mblfplus-scan-error]')", LONG, "the table of the scan")
                if ch.count("[data-mblfplus-scan-error]"):
                    shot(ch, "04d-scan-error")
                    raise RuntimeError("the scan failed: " + ch.text("[data-mblfplus-scan-error]"))
                print(f"      (the scan took {time.time() - t0:.0f} s)", flush=True)
                time.sleep(1.5)
                ch.eval("document.querySelector('[data-mblfplus-scan]').scrollIntoView()")
                shot(ch, "04c-scan")
                rows = ch.eval("[...document.querySelectorAll('[data-mblfplus-scan-row]')].map((x) => x.getAttribute('data-mblfplus-scan-row'))")
                check(rows == [f"{a.kind}-1", f"{a.kind}-2"], f"one line per fit ({rows})")
                el = ch.eval("[...document.querySelectorAll('[data-mblfplus-scan-elpd]')].map((x) => x.textContent)")
                check(len(el) == 2 and all("±" in x for x in el), f"the elpd of every fit with its standard error ({el})")
                check(ch.count("[data-mblfplus-scan-chosen]") == 1, "the one-standard-error choice is marked")
                items = ch.eval("[...document.querySelectorAll('[data-mblfplus-scan-check]')].map((x) => x.getAttribute('data-mblfplus-scan-check') + ':' + x.getAttribute('data-status'))")
                check(len(items) >= 6 and any(x.startswith("pareto:") for x in items) and any(x.startswith("feasible:") for x in items), f"the traffic-light checklist ({items})")
                check(len(ch.text("[data-mblfplus-scan-verdict]")) > 30, "the verdict of the scan in words")
                check(ch.count("[data-mblfplus-scan] .js-plotly-plot") == 1, "the chart of the elpd with error bars")
                check(seg(ch, "[data-mblfplus-scan-view]", "elpd"), "the chart shows the elpd itself")
                time.sleep(0.6)
                st = js_state(ch, "const r = await fetch(`/api/addon/mblfplus/scan/${m.P.scan.rid}/export`); return [r.status, !!r.headers.get('x-fluoviz-notes')];")
                check(st == [200, True], f"the table of the scan as CSV with its notes ({st})")
                ch.eval("document.querySelector('[data-mblfplus-scan-table]').scrollIntoView()")
                time.sleep(0.4)
                shot(ch, "04e-scan-table")
                ch.click(f'[data-mblfplus-fit-this="{a.kind}-1"]')
                time.sleep(0.8)
                got = js_state(ch, "return [m.P.set.kind, m.P.set.K, m.P.set.chains, m.P.set.covariates.join(',')];")
                check(got == [a.kind, 1, 2, "meta:dose,meta:site"], f"Fit this one puts the model and the number of classes in the steps ({got})")
                check(at_step(ch) == 5, "Fit this one opens step 5")
                scan_rid = js_state(ch, "return m.P.scan.rid;")
                check(bool(scan_rid) and scan_rid.startswith("mblfplus-scan-"), f"the scan is a result of its own ({scan_rid})")
            # a PARAFAC model of the project made through FluoViz's API (for the comparison in step 6)
            pf = ch.eval("(async () => { const r = await fetch('/api/parafac/fit', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({nfac: 2, n_starts: 2, seed: 1, engine: 'python'})}); "
                         "const j = (await r.json()).job_id; for (let i = 0; i < 600; i++) { const s = await (await fetch('/api/jobs/' + j)).json(); if (s.status !== 'running' && s.status !== 'queued') return s.status; "
                         "await new Promise((ok) => setTimeout(ok, 300)); } return 'timeout'; })()", await_promise=True)
            check(pf == "done", f"a PARAFAC model of the project ({pf})")

            # ---------------------------------------------------------------- 5 · Fit
            step(ch, 5)
            ch.wait("document.querySelector('[data-mblfplus-engine][data-state=\"ready\"]')", 60, "the engine is ready")
            check(ch.count("[data-mblfplus-engine-message]") == 1, "the engine card")
            ch.wait("document.querySelector('[data-mblfplus-summary] tbody tr') && document.querySelector('[data-mblfplus-check] .fp-stat')", 60, "the summary of what will be fitted")
            summ = ch.text("[data-mblfplus-summary]")
            check(all(w in summ for w in ("Measurements", "Covariates", "Domain", "Basis of the EEM", "Kernels and length-scales", "Model", "Measurement error", "Sampling")), "the summary names every choice")
            check("tensor product" in summ and "dose" in summ, f"the summary says the basis and the covariate ({summ[:160]!r})")
            check(ch.count("[data-mblfplus-change]") == 9, "a button back to the step of every choice")
            tr = ch.text('[data-mblfplus-row="A fit may take"]') if ch.count('[data-mblfplus-row="A fit may take"]') else ""
            check("about" in tr and "between" in tr, f"the summary says how long the fit may take ({tr[:120]})")
            check(ch.count("[data-mblfplus-seed]") == 1 and ch.count("[data-mblfplus-title]") == 1, "the seed and the title")
            got = js_state(ch, "const b = m.requestBody(); return [b.input.eem_basis, JSON.stringify(b.input.categories)];")
            check(got == ["tensor", '{"meta:site":{"coding":"reference","reference":"b"}}'], f"the request carries the basis and the category ({got})")
            shot(ch, "05-fit")
            dev = a.kind == "bfp" and not a.no_deviation
            js_state(ch, f"Object.assign(m.P.set, {{ K: 2, n_dark: {a.n_dark}, slack: {'true' if a.slack else 'false'}, deviation: {'true' if dev else 'false'}, custom: true, chains: 2, warmup: 250, draws: 200, keep: 200 }}); return true;")
            ch.wait("!document.querySelector('[data-mblfplus-run]').disabled", 90, "the fit button is enabled")
            ch.click("[data-mblfplus-run]")
            ch.wait("document.querySelector('[data-mblfplus-page]').getAttribute('data-busy') === '1' || document.querySelector('[data-mblfplus-classes]')", 30, "the fit is running")
            check("Fitting the model" in ch.text("[data-mblfplus-fit]"), "the progress bar of the fit")
            check(ch.count("[data-mblfplus-cancel]") == 1, "the Cancel button while the fit runs")
            time.sleep(3)
            shot(ch, "05b-fitting")
            t0 = time.time()
            ch.wait("document.querySelector('[data-mblfplus-classes]') || document.querySelector('[data-mblfplus-fit-error]')", LONG, "the results after the fit")
            if ch.count("[data-mblfplus-fit-error]"):
                shot(ch, "05c-fit-error")
                raise RuntimeError("the fit failed: " + ch.text("[data-mblfplus-fit-error]"))
            print(f"      (the fit took {time.time() - t0:.0f} s)", flush=True)
            check(at_step(ch) == 6, "the results open in step 6 after the fit")
            verdict = js_state(ch, "return m.P.res.p.diagnostics.verdict.level;")
            print(f"      (the convergence verdict of the fit: {verdict})", flush=True)

            # ---------------------------------------------------------------- 6 · Results
            time.sleep(1.5)
            shot(ch, "06-classes")
            labels = tabs_in(ch, "[data-mblfplus-tabs]")
            check(labels == ["Classes", "Scores", "Covariates", "Measurement error", "Samples"], f"the five tabs of the results ({labels})")
            ch.wait("document.querySelector('[data-mblfplus-compare-pick] option')", 30, "the PARAFAC models to compare with")
            ch.click("[data-mblfplus-compare-go]")
            ch.wait("document.querySelector('[data-mblfplus-compare-table] tbody tr') || document.querySelector('[data-mblfplus-compare] .warn')", 120, "the comparison with PARAFAC")
            check(ch.count("[data-mblfplus-compare-table] tbody tr") == 2, f"two pairs of classes and components ({ch.text('[data-mblfplus-compare]')[:200]})")
            check(ch.count("[data-mblfplus-openfluor]") == (1 if a.kind == "bfp" else 0), "the OpenFluor download for BFP only (comparison card)")
            ch.eval("document.querySelector('[data-mblfplus-compare-card]').scrollIntoView()")
            time.sleep(0.5)
            shot(ch, "06b-compare-parafac")
            ch.eval("window.scrollTo(0, 0)")
            n_thumbs = ch.count("[data-mblfplus-class]")
            check(n_thumbs == 2 + a.n_dark, f"one picture per class ({n_thumbs})")
            uw = ch.text("[data-mblfplus-use-words]")
            check("The data use" in uw and "of the 2 fluorescent classes" in uw, f"how many classes the data use ({uw[:90]})")
            check(ch.count("[data-mblfplus-size]") == 1, "the share of the class sizes")
            if a.kind == "bfp" and a.slack:
                v = ch.eval("document.querySelector('[data-mblfplus-slack-verdict]') ? document.querySelector('[data-mblfplus-slack-verdict]').getAttribute('data-mblfplus-slack-verdict') : null")
                check(v in ("one", "group", "undecided") and ch.count("[data-mblfplus-sigma-r]") == 1, f"the slack verdict and its scale ({v})")
            if dev:
                check(ch.count("[data-mblfplus-deviation-chart]") == 1 and ch.count("[data-mblfplus-h-size]") == 1, "the deviation h of the class and its size")
            ch.click('[data-mblfplus-class="1"]')
            ch.wait("document.querySelector('[data-mblfplus-class-detail=\"Class 2\"]')", 10, "the second class")
            if a.kind == "bfp":
                check("Emission and excitation spectra" in ch.text("[data-mblfplus-classes]"), "the spectra of a BFP class")
                check("quantum yield" in ch.text("[data-mblfplus-classes]").lower(), "the apparent quantum yield (linked to the absorbance)")
            check("Absorbance of the class" in ch.text("[data-mblfplus-classes]"), "the absorbance of a class")
            seg(ch, "[data-mblfplus-stat]", "95")
            time.sleep(0.6)
            shot(ch, "06c-class2-q95")
            check(ch.count("[data-mblfplus-caveats] li") >= 3, "the box 'What this cannot tell you'")
            check(tab(ch, "Scores"), "the tab Scores")
            ch.wait("document.querySelector('[data-mblfplus-scores] .js-plotly-plot') && document.querySelector('[data-mblfplus-scores-table] tbody tr')", 30, "the scores")
            check(ch.count("[data-mblfplus-scores-table] tbody tr") == 23 and ch.count("[data-mblfplus-export]") == 1, "the table of the scores and the CSV")
            check("mblfplus_c1" in ch.text("[data-mblfplus-scores]"), "the names of the published variables")
            check(ch.count("[data-mblfplus-corr]") == 1 and ch.count("[data-mblfplus-corr-cell]") == (2 + a.n_dark) ** 2, "the correlation between the classes")
            ctext = ch.text("[data-mblfplus-corr]")
            check("P(> 0)" in ctext and " to " in ctext, "the correlation with its interval and P(> 0)")
            check(ch.count("[data-mblfplus-leftout-link]") == 1, "the link to the samples not in the fit (step 7)")
            time.sleep(0.8)
            shot(ch, "06d-scores")
            ch.eval("document.querySelector('[data-mblfplus-corr]').scrollIntoView()")
            time.sleep(0.5)
            shot(ch, "06e-correlation")
            check(tab(ch, "Covariates"), "the tab Covariates")
            ch.wait("document.querySelector('[data-mblfplus-cov-table] tbody tr')", 30, "the covariate table")
            check(ch.count("[data-mblfplus-feasible]") == 2 + a.n_dark and "to" in ch.text("[data-mblfplus-feasible]"), "the feasible range next to every ratio")
            sets = ch.eval("[...document.querySelectorAll('[data-mblfplus-prior-set]')].map((x) => x.getAttribute('data-mblfplus-prior-set'))")
            check(len(sets) == 2 + a.n_dark and all(s in ("prior", "data", "both") for s in sets), f"what sets each interval: the data, the prior or both ({sets})")
            check("(" in ch.text("[data-mblfplus-feasible]"), "the intervals of the bounds of the feasible range")
            time.sleep(0.8)
            shot(ch, "06f-covariates")
            check(ch.count('[data-mblfplus-category-effects="meta:site"] [data-mblfplus-category-table] tbody tr') == 2 + a.n_dark, "the level a against the reference b, per class")
            ch.click("[data-mblfplus-contrast-go]")
            ch.wait("document.querySelector('[data-mblfplus-contrast-table] tbody tr')", 60, "the comparison of two levels")
            ch.eval("document.querySelector('[data-mblfplus-category-effects]').scrollIntoView()")
            time.sleep(0.5)
            shot(ch, "06g-category")
            check(tab(ch, "Measurement error"), "the tab Measurement error")
            ch.wait("document.querySelectorAll('[data-mblfplus-noise-mode]').length === 2", 30, "the measurement error of both measurements")
            check(ch.count("[data-mblfplus-noise-table] tbody tr") >= 6, "posterior against the prior: floor, coefficient of variation, sharpness, knee")
            time.sleep(0.8)
            shot(ch, "06h-noise")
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
            heads = ch.eval("[...document.querySelectorAll('[data-mblfplus-samples-table] th')].map((x) => x.textContent.trim())")
            check(any("Absorbance against the EEM" in h for h in heads), "the column of the absorbance against its prediction")
            check(any("Held-out log density" in h for h in heads) and any("Pareto k" in h for h in heads), "the leave-one-out columns of the table of the samples")
            shot(ch, "06i-samples")
            by = ch.eval("document.querySelector('[data-mblfplus-surprising]') ? document.querySelector('[data-mblfplus-surprising]').getAttribute('data-by') : null")
            check(by == "loo" and ch.count("[data-mblfplus-surprise-row]") == 10, f"the samples the model finds most surprising, by the leave-one-out ({by})")
            first_s = ch.eval("document.querySelector('[data-mblfplus-surprise-row]').getAttribute('data-mblfplus-surprise-row')")
            ch.click("[data-mblfplus-surprise-row]")
            ch.wait(f"document.querySelector('[data-mblfplus-sample=\"{first_s}\"]')", 60, "the most surprising sample opens")
            ch.eval("document.querySelector('[data-mblfplus-surprising]').scrollIntoView()")
            time.sleep(0.8)
            shot(ch, "06j-surprising")

            # ---------------------------------------------------------------- 7 · Prediction
            ch.click("[data-mblfplus-to-predict]")
            ch.wait("document.querySelector('[data-fpca-panel=\"7\"]')", 20, "step 7 from the sample")
            check(js_state(ch, f"return m.P.pred.sample === {first_s!r} && m.P.pred.target === 'absorbance';"), "the sample and the absorbance are carried to step 7")
            ch.wait("document.querySelector('[data-mblfplus-predicted] .js-plotly-plot')", 120, "the absorbance predicted from the EEM")
            ptxt = ch.text("[data-mblfplus-predicted-text]")
            check("predicts from the EEM" in ptxt and "90 % band" in ptxt, f"the sentence of the prediction ({ptxt[:110]!r})")
            check(ch.count("[data-mblfplus-predicted] .js-plotly-plot") == 2, "the prediction with its band and the residual")
            time.sleep(1.0)
            shot(ch, "07-predict-absorbance")
            check(seg(ch, "[data-mblfplus-predict-target]", "The EEM"), "the EEM from the absorbance")
            ch.wait("document.querySelector('[data-mblfplus-predicted][data-target=\"fluorescence\"] [data-mblfplus-predicted-eem]')", 120, "the EEM predicted from the absorbance")
            check(len(ch.text("[data-mblfplus-predicted-text]")) > 30, "the sentence of the EEM prediction")
            check(seg(ch, "[data-mblfplus-predict-pic]", "Measured - predicted"), "the residual of the EEM prediction")
            time.sleep(1.0)
            shot(ch, "07b-predict-eem")
            check(tab(ch, "Samples not in the fit", "[data-mblfplus-predict-tabs]"), "the tab Samples not in the fit")
            ch.wait("document.querySelector('[data-mblfplus-leftout-table] tbody tr')", 120, "the samples not in the fit")
            lo = ch.eval("[...document.querySelectorAll('[data-mblfplus-leftout-row]')].map((r) => r.getAttribute('data-mblfplus-leftout-row'))")
            check(lo == ["S03"], f"the sample without an absorbance spectrum is scored against the fit ({lo})")
            lt = ch.text("[data-mblfplus-leftout-table]")
            check("no absorbance spectrum" in lt and "fluorescence" in lt and any(w in lt for w in ("Inside", "Unusual", "Outside")), f"why, what it has and how typical it is ({lt[:120]!r})")
            check(ch.count("[data-mblfplus-leftout] .js-plotly-plot") == 1, "the chart of the samples not in the fit")
            time.sleep(0.8)
            shot(ch, "07c-leftout")

            # ---------------------------------------------------------------- 8 · Checks
            step(ch, 8)
            labels = tabs_in(ch, "[data-mblfplus-check-tabs]")
            check(labels == ["Convergence", "Leave-one-out", "Basis", "Stability", "Versions"], f"the five tabs of the checks ({labels})")
            ch.wait("document.querySelector('[data-mblfplus-diagnostics]')", 30, "the convergence")
            check("R-hat" in ch.text("[data-mblfplus-diagnostics]") and ch.text("[data-mblfplus-check-convergence] > [data-mblfplus-verdict]").startswith("Convergence."), "the verdict and the diagnostics")
            check(ch.count("[data-mblfplus-chains-agree]") == 1 and ch.text("[data-mblfplus-chains-agree]").startswith("Chains. The "), f"whether the chains agree ({ch.text('[data-mblfplus-chains-agree]')[:90]!r})")
            if dev:
                check(ch.count("[data-mblfplus-sigma-h]") == 1, "the scale of h against its prior")
            shot(ch, "08-convergence")
            tab(ch, "Leave-one-out", "[data-mblfplus-check-tabs]")
            lt = ch.eval("(document.querySelector('[data-mblfplus-loo-stats]') || {}).textContent || ''")
            check("Pareto k above 0.7" in lt and ch.count("[data-mblfplus-loo-bad]") == 1, f"the leave-one-out in the checks ({lt[:80]!r})")
            shot(ch, "08b-loo")
            tab(ch, "Basis", "[data-mblfplus-check-tabs]")
            check(ch.count("[data-mblfplus-adequacy] tbody tr") == 2, "the basis check of the fit")
            shot(ch, "08c-basis")
            tab(ch, "Stability", "[data-mblfplus-check-tabs]")
            if a.no_scan:
                check(ch.count("[data-mblfplus-stability-none]") == 1, "no scan: the way to it")
            else:
                check(ch.count("[data-mblfplus-stability-verdict]") == 1, "the scan of step 4 in the checks")
            shot(ch, "08d-stability")
            tab(ch, "Versions", "[data-mblfplus-check-tabs]")
            vtxt = ch.text("[data-mblfplus-versions]")
            check("CmdStan" in vtxt and "package mblfplus" in vtxt and "seed" in vtxt, f"the versions ({vtxt[:120]})")
            shot(ch, "08e-versions")

            # ---------------------------------------------------------------- 9 · Use
            step(ch, 9)
            ch.wait("document.querySelector('[data-mblfplus-methods]')", 60, "the methods paragraph")
            names = ch.eval("[...document.querySelectorAll('[data-mblfplus-vars] li')].map((x) => x.getAttribute('data-name'))")
            check("mblfplus_c1" in names and "mblfplus_misfit" in names, f"the variables of the model ({len(names)})")
            check("mblfplus_loo" in names and "mblfplus_pareto_k" in names, "the leave-one-out as variables")
            n_dl = ch.count("[data-mblfplus-download]")
            check(n_dl == (12 if a.kind == "bfp" else 9), f"the downloads ({n_dl})")
            check(ch.count('[data-mblfplus-download="openfluor:txt"]') == (1 if a.kind == "bfp" else 0), "the OpenFluor file among the downloads for BFP only")
            mt = ch.text("[data-mblfplus-methods]")
            check(("BFP" if a.kind == "bfp" else "MvtBLF+") in mt and "CmdStan" in mt and ch.count("[data-mblfplus-references] li") >= 3, "the methods paragraph and its references")
            ch.click("[data-mblfplus-copy]")
            time.sleep(0.6)
            check(ch.count(".toast") >= 1, "the Copy button answers")
            for what in ("scores:csv", "covariates:csv", "draws:zip") + (("openfluor:txt",) if a.kind == "bfp" else ()):
                st = js_state(ch, f"const [w, f] = {what!r}.split(':'); const r = await fetch(`/api/addon/mblfplus/${{m.P.rid}}/export?what=${{w}}&format=${{f}}`); return [r.status, !!r.headers.get('x-fluoviz-notes')];")
                check(st[0] == 200 and (st[1] or what == "openfluor:txt"), f"the download {what} with its notes ({st})")
            time.sleep(0.5)
            shot(ch, "09-use")
            ch.eval("document.querySelector('[data-mblfplus-methods]').scrollIntoView()")
            time.sleep(0.4)
            shot(ch, "09b-use-methods")
            check(ch.count("[data-mblfplus-use] [data-save-model]") == 1 and ch.count("[data-mblfplus-to-models]") == 1, "Save this model and Apply a saved model in step 9")
            ch.eval("document.querySelector('[data-mblfplus-use] [data-save-model]').scrollIntoView({ block: 'center' })")
            time.sleep(0.4)
            ch.click("[data-mblfplus-use] [data-save-model]")
            ch.wait("document.querySelector('[data-save-model-dialog]')", 15, "the dialog Save this model")
            title = ch.eval("document.querySelector('[data-save-model-name]').value")
            check(bool(title), f"the dialog proposes a name ({title!r})")
            shot(ch, "09c-save")
            ch.click("[data-save-model-confirm]")
            ch.wait("!document.querySelector('[data-save-model-dialog]') || document.querySelector('[data-save-model-error]') || document.querySelector('[data-save-model-already]')", 300, "the model is saved")
            err = ch.eval("(document.querySelector('[data-save-model-error]') || {}).textContent || ''")
            check(not err, f"the model was saved ({err[:160]!r})")
            models = ch.eval("(async () => (await (await fetch('/api/models')).json()).models.map((m) => [m.kind, m.title]))()", await_promise=True)
            check(["mblfplus", title] in [list(x) for x in models], f"the saved model of kind mblfplus exists ({models})")
            time.sleep(1.0)
            ch.goto(f"http://127.0.0.1:{port}/#/models")
            ch.wait(f"document.querySelector('[data-ms-card][data-ms-title=\"{title}\"]')", 60, "the saved model in the list")
            ch.click(f'[data-ms-card][data-ms-title="{title}"] [data-ms-use]')
            ch.wait("document.querySelector('[data-ms-about]')", 60, "the description of the saved model")
            about = ch.text("[data-ms-about]")
            words = CONVERGENCE_WORDS.get(verdict, "passed")
            check("non-negative latent classes" in about.lower() and words in about.lower() and "Cautions" in about,
                  f"the description says what the model is, its convergence ({words}) and its cautions ({about[:100]!r})")
            cav = ch.eval("(async () => { const ms = (await (await fetch('/api/models')).json()).models; const m = ms.find((x) => x.kind === 'mblfplus'); const d = await (await fetch('/api/models/' + m.id)).json(); return d.describe.caveats.join(' '); })()", await_promise=True)
            check("feasible set" in cav, "the cautions name the feasible set")
            time.sleep(0.6)
            shot(ch, "12-models-about")
            ch.click("[data-ms-choice=choose] input")
            ch.wait("document.querySelector('[data-ms-pick-row]')", 30, "the list of samples to choose")
            for s_id in ("S00", "S01", "S02", "S04"):
                ch.eval(f"(() => {{ const r = document.querySelector('[data-ms-pick-row][data-ms-sample=\"{s_id}\"] input'); if (r && !r.checked) r.click(); return !!r; }})()")
            time.sleep(0.5)
            ch.wait("(() => { const n = document.querySelector('[data-ms-needs]'); return n && n.dataset.busy === '0'; })()", 90, "the needs of the model are checked")
            ch.click("[data-ms-apply-go]")
            ch.wait("document.querySelector('[data-ms-result] [data-ms-stat=all]') || document.querySelector('[data-ms-apply-error]')", 300, "the model is applied")
            aerr = ch.eval("(document.querySelector('[data-ms-apply-error]') || {}).textContent || ''")
            check(not aerr, f"the application ran ({aerr[:160]!r})")
            n_app = ch.eval("(document.querySelector('[data-ms-stat=all]') || { getAttribute: () => '0' }).getAttribute('data-n')")
            check(str(n_app) == "4", f"the model was applied to the 4 chosen samples ({n_app})")
            time.sleep(1.0)
            shot(ch, "12b-models-applied")
            ch.eval("(() => { const b = [...document.querySelectorAll('[data-ms-result] .tabs button, [data-ms-result] [role=tab]')].find((x) => x.textContent.includes('One sample')); if (b) b.click(); return !!b; })()")
            ch.wait("document.querySelector('[data-ms-one-images]') || document.querySelector('[data-ms-one-text]')", 120, "one sample against the model")
            time.sleep(1.5)
            one = ch.text("[data-ms-one-text]") if ch.count("[data-ms-one-text]") else ""
            check("Scores:" in one, f"one sample: its scores and how typical it is ({one[:100]!r})")
            check(ch.count("[data-ms-one-images]") == 1 and ch.count("[data-ms-one-curves]") == 1, "one sample: its EEM pictures and its absorbance curves")
            shot(ch, "12c-models-one")
            ch.goto(url)
            ch.wait("document.querySelector('[data-mblfplus-page]') && document.querySelector('[data-fpca-panel=\"9\"]')", 60, "back to the page, on step 9")
            ch.wait("document.querySelector('[data-mblfplus-to-cluster]')", 30, "step 9 again")
            ch.eval("(() => { window.__hashes = []; window.addEventListener('hashchange', () => window.__hashes.push(location.hash)); return true; })()")
            ch.click("[data-mblfplus-to-cluster]")
            time.sleep(2.0)
            href = (ch.eval("window.__hashes") or [""])[0]
            note = ch.eval("document.body.innerText")
            check("named in the link" not in note, "the clustering page knows the class scores")
            check(href.startswith("#/cluster") and "mblfplus_logc1" in href, f"the log-scores go to the clustering page ({href[:120]})")
            shot(ch, "09d-cluster")
            ch.goto(url)
            ch.wait("document.querySelector('[data-mblfplus-page]') && document.querySelector('[data-mblfplus-use-settings]')", 60, "back to the page")
            # the settings of the model back into steps 1 to 4
            ch.click("[data-mblfplus-use-settings]")
            time.sleep(0.6)
            check(js_state(ch, f"return m.P.set.covariates.join(',') === 'meta:dose,meta:site' && m.P.set.eem_basis === 'tensor' && m.P.set.categories['meta:site'].reference === 'b' && m.P.set.kind === {a.kind!r};"),
                  "the settings of the model are put back in steps 1 to 4")
            check(at_step(ch) == 4, "and step 4 opens")
            # the choices of the page are kept with the project: after a reload, and after another epoch (another project opened and this one back)
            time.sleep(2.0)
            rid = js_state(ch, "return m.P.rid;")
            js_state(ch, "m.P.set.title = 'kept'; return true;")
            step(ch, 3)
            time.sleep(2.0)
            ch.goto(url + "?reload=1")
            ch.wait("document.querySelector('[data-mblfplus-page]') && document.querySelector('[data-fpca-panel]')", 60, "the page after a reload")
            back = js_state(ch, "return [m.P.rid, m.P.set.kind, m.P.set.title, m.P.step];")
            check(back == [rid, a.kind, "kept", 3], f"the result, the settings and the step come back after a reload ({back})")
            if not a.no_scan:
                step(ch, 4)
                sb = js_state(ch, "await new Promise((r) => setTimeout(r, 1500)); return [m.P.scan.rid, !!document.querySelector('[data-mblfplus-scan-table]')];")
                check(sb == [scan_rid, True], f"the scan comes back after a reload ({sb})")
            ep = ch.eval(f"(async () => {{ const s = await import('/static/js/store.js'); const m = await import('{STATE}'); m.P.rid = null; m.P.set.title = 'not saved'; s.store.epoch++; await new Promise((r) => setTimeout(r, 1500)); return [m.P.rid, m.P.set.title]; }})()", await_promise=True)
            check(ep[0] == rid, f"after another epoch the page reads its choices back from the project ({ep})")
            # the guide, page by page
            ch.goto(f"http://127.0.0.1:{port}/#/help?tab=addon:mblfplus:mblfplus")
            ch.wait("document.querySelector('[data-mblfplus-guide-title]')", 30, "the guide")
            topics = ch.eval("[...document.querySelectorAll('[data-mblfplus-guide] [data-topic]')].map((b) => b.getAttribute('data-topic'))")
            check(len(topics) >= 14 and {"steps", "bfp", "sizes", "scan", "use", "saved", "predict", "grid"} <= set(topics), f"the pages of the guide ({topics})")
            titles = []
            for t in topics:
                ch.click(f'[data-mblfplus-guide] [data-topic="{t}"]')
                time.sleep(0.4)
                titles.append(ch.text("[data-mblfplus-guide-title]"))
                if t in ("steps", "grid", "feasible", "sizes", "bfp", "scan", "use", "saved", "predict"):
                    shot(ch, f"10-guide-{t}")
            check(len(set(titles)) == len(topics), "every page of the guide opens")
            check("feasible set" in " ".join(titles).lower(), "the guide page about the feasible set")
            # a 600 px window: every step and every tab, no sideways scroll
            ch.goto(url)
            ch.wait("document.querySelector('[data-mblfplus-page]') && document.querySelector('[data-fpca-panel]')", 60, "back to the page")
            ch.call("Emulation.setDeviceMetricsOverride", width=600, height=900, deviceScaleFactor=1, mobile=False)
            ch.width = 600
            time.sleep(1.5)
            for n in range(1, 10):
                step(ch, n)
                time.sleep(1.5 if n in (2, 3) else 0.8)
                check(not ch.hscroll(), f"no sideways scroll at 600 px (step {n})")
                shot(ch, f"11-narrow-step{n}")
                if n == 6:
                    for label in ("Scores", "Covariates", "Measurement error", "Samples"):
                        tab(ch, label)
                        time.sleep(1.0)
                        check(not ch.hscroll(), f"no sideways scroll at 600 px (step 6, {label})")
                    tab(ch, "Classes")
                if n == 7:
                    tab(ch, "Samples not in the fit", "[data-mblfplus-predict-tabs]")
                    time.sleep(1.0)
                    check(not ch.hscroll(), "no sideways scroll at 600 px (step 7, samples not in the fit)")
                    tab(ch, "One measurement", "[data-mblfplus-predict-tabs]")
                if n == 8:
                    for label in ("Leave-one-out", "Basis", "Stability", "Versions", "Convergence"):
                        tab(ch, label, "[data-mblfplus-check-tabs]")
                        time.sleep(0.6)
                        check(not ch.hscroll(), f"no sideways scroll at 600 px (step 8, {label})")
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

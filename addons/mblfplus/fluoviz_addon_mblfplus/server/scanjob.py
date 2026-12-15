"""The scan job (``mblfplus-scan``): how many classes, MvtBLF+ or BFP, and how stable (SPEC section 5b).

The data are prepared once; every fit of the plan (``ScanSpec.plan``) runs in the Stan engine as its own engine job, one after the other (``fitting.run``; the leave-one-out
is computed there), with the progress of the whole scan and Cancel between and inside the fits.  Each fit is summarised as soon as it is back and then dropped: the scan keeps
numbers, not draws.  The scan is saved as its own result ``mblfplus-scan-N`` (SPEC 5b says why), with the settings that were scanned in its ``params``."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from fluoviz.server.analysis import result_public, save_result

from ..core import choice as CH
from ..core import engine as E
from ..core import fitting
from ..core import summaries as SM
from ..core.spec import KIND_WORDS, ScanSpec
from . import prep

SCAN_KIND = "mblfplus-scan"


class _Prefixed:
    """A progress whose every message starts with ``prefix`` ("Fit 2 of 6, MvtBLF+ with 2 classes: ...")."""

    def __init__(self, inner, prefix: str):
        self.inner, self.prefix = inner, prefix

    def __call__(self, fraction: float, message: str = "") -> None:
        self.inner(fraction, self.prefix + message)

    def check(self) -> None:
        if hasattr(self.inner, "check"):
            self.inner.check()

    def sub(self, lo: float, hi: float) -> "_Prefixed":
        return _Prefixed(self.inner.sub(lo, hi), self.prefix)


def row_of(fit, meta: dict, kind: str, K: int, n_dark: int, seed: int, seconds: float) -> dict:
    """One line of the scan: what the data use, the leave-one-out, the convergence, the chains, the feasible set and the time."""
    diag = dict(meta.get("diagnostics") or {})
    verdict = SM.verdict(diag)
    chains = CH.chain_agreement(fit)
    if not chains["agree"] and verdict["level"] == "ok":
        verdict = {**verdict, "level": "warn", "text": "The sampler passed with warnings: read the intervals as approximate.", "items": verdict["items"] + [chains["text"]]}
    sz = SM.sizes(fit)
    lo = CH.loo_summary(meta.get("loo"), CH.n_values(fit))
    names = SM.class_names(fit)
    info = meta.get("info") or {}
    return {"key": f"{kind}-{K}", "kind": kind, "K": int(K), "n_dark": int(n_dark), "words": CH.model_words(kind, K, n_dark), "seed": int(seed),
            "use": SM.use_words(fit, sz), "sizes": [{"name": names[z["k"]], "share": z["size_share"], "empty": z["empty"]} for z in sz],
            "loo": lo, "verdict": verdict,
            "diagnostics": {k: diag.get(k) for k in ("max_rhat", "min_ess_bulk", "min_ess_tail", "n_divergent", "n_max_treedepth")},
            "chains": chains, "feasible": CH.feasible_width(fit), "seconds": float(seconds),
            "seconds_sampling": float(info.get("seconds_sampling") or 0.0), "seconds_loo": float((lo or {}).get("seconds") or 0.0),
            "seeds": None, "other_seeds": []}


def run_scan(p, spec: ScanSpec, progress, data_dir: Path) -> dict:
    t0 = time.time()
    sig0 = p.signature()
    progress(0.01, "Preparing the data")
    prepared = prep.get_prepared(p, spec.cfg, progress.sub(0.0, 0.03))
    spec.cfg.check_samples(prepared.N)
    plan = spec.plan()
    n = len(plan)
    rows: dict[str, dict] = {}
    sigs: dict[str, list] = {}
    groups: dict[str, np.ndarray] = {}
    names: dict[str, list] = {}
    for i, (kind, K, j, cfg) in enumerate(plan):
        key = f"{kind}-{K}"
        words = CH.model_words(kind, K, cfg.n_dark) + (f", seed {cfg.seed}" if spec.seeds > 1 else "")
        sub = _Prefixed(progress.sub(0.03 + 0.95 * i / n, 0.03 + 0.95 * (i + 1) / n), f"Fit {i + 1} of {n} ({words}): ")
        sub(0.0, "starting")
        t1 = time.time()
        try:
            fit, meta, _packed = fitting.run(prepared, cfg, data_dir, sub)
        except E.EngineError as exc:
            if j == 0:
                rows[key] = {"key": key, "kind": kind, "K": int(K), "n_dark": int(cfg.n_dark), "words": CH.model_words(kind, K, cfg.n_dark), "seed": int(cfg.seed),
                             "error": str(exc).split(" (Technical detail")[0], "seeds": None, "other_seeds": []}
            elif key in rows:
                rows[key]["other_seeds"].append({"seed": int(cfg.seed), "error": str(exc).split(" (Technical detail")[0]})
            continue
        sec = time.time() - t1
        sub(0.99, "summarising")
        if j == 0 or key not in rows or rows[key].get("error"):
            if key in rows and rows[key].get("error"):
                rows[key]["other_seeds"].append({"seed": rows[key]["seed"], "error": rows[key]["error"]})
            rows[key] = {**row_of(fit, meta, kind, K, cfg.n_dark, cfg.seed, sec), "other_seeds": (rows.get(key) or {}).get("other_seeds", [])}
            sigs[key], groups[key], names[key] = [CH.class_signature(fit)], np.asarray(fit.groups), SM.class_names(fit)
        else:
            lo = CH.loo_summary(meta.get("loo"), CH.n_values(fit)) or {}
            diag = dict(meta.get("diagnostics") or {})
            rows[key]["other_seeds"].append({"seed": int(cfg.seed), "elpd": lo.get("elpd"), "se": lo.get("se"), "verdict": SM.verdict(diag)["level"],
                                             "used": SM.use_words(fit, SM.sizes(fit))["used"], "seconds": sec})
            sigs[key].append(CH.class_signature(fit))
        del fit
    for key, ss in sigs.items():
        if len(ss) > 1:
            rows[key]["seeds"] = CH.seed_stability(ss, groups[key], names[key])
    order = [rows[k] for k in dict.fromkeys(f"{kind}-{K}" for kind, K, _j, _c in plan) if k in rows]
    progress(0.985, "Comparing the models")
    ch = CH.choose([r for r in order if not r.get("error")])
    check = CH.checklist(order, ch, prepared.N)
    for r in order:                                                        # the differences to the best, on every line
        d = next((x for x in ch.get("table") or [] if x["key"] == r["key"]), None)
        r["compare"] = d
    if p.signature() != sig0:
        raise ValueError("The data or the corrections changed while the scan ran, so it was not saved (it would describe data that no longer exist). Scan again.")
    payload = {"version": 1, "rows": order, "choice": ch, "checks": check, "n_samples": prepared.N, "ids": list(prepared.ids),
               "kinds": {k: KIND_WORDS[k] for k in spec.kinds}, "K_range": [spec.K_min, spec.K_max], "seeds": spec.seeds, "seconds": time.time() - t0,
               "data": prepared.public(), "loo": {"max_draws": fitting.LOO_DRAWS, "n_importance": fitting.LOO_IMPORTANCE},
               "sampler": {"chains": spec.cfg.chains, "warmup": spec.cfg.warmup, "draws": spec.cfg.draws}}
    chosen = next((r for r in order if r["key"] == ch.get("chosen")), None)
    title = spec.title or (f"Scan: {' and '.join(CH.KIND_SHORT[k] for k in spec.kinds)}, {spec.K_min} to {spec.K_max} classes"
                           + (f", {spec.seeds} seeds" if spec.seeds > 1 else ""))
    summary = {"kinds": list(spec.kinds), "K_min": spec.K_min, "K_max": spec.K_max, "seeds": spec.seeds, "n_fits": n, "chosen": ch.get("chosen"), "best": ch.get("best"),
               "chosen_kind": chosen["kind"] if chosen else None, "chosen_K": chosen["K"] if chosen else None, "verdict": check["verdict"]["level"]}
    r = save_result(p, SCAN_KIND, title, spec.to_dict(), payload, summary, sample_ids=list(prepared.ids), data_sig=sig0)
    progress(1.0, "Done")
    return {"result": result_public(p, r, with_payload=False), "rid": r.id}

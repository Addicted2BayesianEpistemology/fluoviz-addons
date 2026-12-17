"""How long a fit may take (1.3.0), for the Domain step and the Fit step: rough, and said to be rough.

The time of the sampler grows with the samples, the iterations of a chain (warm-up + kept; the chains run side by side) and, per measurement, its points times the basis
functions plus the classes: the gradient of every iteration projects every sample on the basis of every measurement (``O(N M_d p_d)``) and builds the classes on its points
(``O(N M_d K)``).  ``seconds = overhead + rate * N * sum_d M_d (p_d + K) * iterations`` (1.4.0, audit item 9; up to 1.3.0 the basis was left out, ``rate * N * M * K``,
which underestimated fits with large bases by about p / p_ref).  The ``rate`` comes from the fits of this project (the median over the last ``RECENT`` fits of
the add-on, which carry their time, sizes and sampler in the payload), or else from reference fits of the add-on's test data on a 24-thread desktop computer (``REF_RATE``);
the page shows a range of half to twice the estimate and says which.  The compilation of the model (once per computer, about a minute) is not counted.
"""
from __future__ import annotations

import numpy as np

REF_RATE = 4.3e-6          # seconds per sample x point x (functions + classes) x iteration: the reference of 1.3.0 (6.6e-5 s per value x class x iteration, test data,
                           # 302 EEM points with 31 functions and 31 absorbance wavelengths with 5, K = 2) carried to the new work, 6.6e-5 x 666 / 10183
REF_OVERHEAD = 12.0        # seconds: reading the data, writing them for Stan, the summaries
RECENT = 5
LONG = 2 * 3600             # beyond this the page says a fit will be long (a standard fit of a few hundred points on tens of samples takes an hour or two) ...
VERY_LONG = 12 * 3600      # ... and beyond this that it is longer than is reasonable (more than a night)


def calibration(p) -> dict:
    """``{rate, overhead, source: project | reference, n}`` from the project's earlier fits of the add-on (their seconds, values, classes and iterations), else the reference."""
    from .results import RESULT_KIND
    rates = []
    try:
        res = [r for r in (p.results.values() if hasattr(p.results, "values") else []) if getattr(r, "kind", "") == RESULT_KIND]
    except Exception:                                                            # noqa: BLE001 - a project without results reads as none
        res = []
    for r in res[-RECENT:]:
        try:
            pl = r.payload or {}
            sec, sa, mo = float(pl["seconds"]), pl["sampler"], pl["model"]
            classes = int(mo["K"]) + int(mo.get("n_dark") or 0)
            work = int(pl["data"]["n_samples"]) * sum(int(g["n_points"]) * (int(g.get("n_basis") or 0) + classes) for g in pl["grid"]) * (int(sa["warmup"]) + int(sa["draws"]))
            if work > 0 and sec > REF_OVERHEAD:
                rates.append((sec - REF_OVERHEAD) / work)
        except Exception:                                                        # noqa: BLE001 - an older or damaged payload is skipped
            continue
    if rates:
        return {"rate": float(np.median(rates)), "overhead": REF_OVERHEAD, "source": "project", "n": len(rates)}
    return {"rate": REF_RATE, "overhead": REF_OVERHEAD, "source": "reference", "n": 0}


def seconds(cal: dict, n_samples: int, modes: list, classes: int, iterations: int) -> float:
    """``modes``: ``[(points, functions)]`` per measurement."""
    return float(cal["overhead"] + cal["rate"] * n_samples * sum(int(m) * (int(q) + int(classes)) for m, q in modes) * iterations)


def estimate(p, cfg, n_samples: int, n_eem: int, n_abs: int, p_eem: int | None = None, p_abs: int | None = None) -> dict:
    """The estimate for ``cfg`` with ``n_eem`` + ``n_abs`` points and ``p_eem`` / ``p_abs`` basis functions (None, before the basis is chosen: the number given, else the
    largest number allowed, so the estimate is an upper end): ``{seconds, low, high, values, modes, basis_known, calibration, level: '' | long | very_long}``; the page
    recomputes it from ``calibration`` and ``modes`` when the classes or the sampler change."""
    cal = calibration(p)
    b = cfg.basis
    known = p_eem is not None
    pe = int(p_eem) if p_eem is not None else int(b.get("n_basis") or b.get("max_basis") or 60)
    pa = int(p_abs) if p_abs is not None else int(b.get("n_basis_abs") or b.get("max_basis_abs") or 25)
    modes = [{"name": "fluorescence", "points": int(n_eem), "basis": min(pe, max(int(n_eem), 1))}]
    if int(n_abs):
        modes.append({"name": "absorbance", "points": int(n_abs), "basis": min(pa, max(int(n_abs), 1))})
    s = seconds(cal, n_samples, [(m["points"], m["basis"]) for m in modes], int(cfg.K) + int(cfg.n_dark or 0), int(cfg.warmup) + int(cfg.draws))
    return {"seconds": s, "low": s / 2, "high": 2 * s, "values": int(n_samples) * (int(n_eem) + int(n_abs)), "modes": modes, "basis_known": known, "calibration": cal,
            "level": "very_long" if s > VERY_LONG else "long" if s > LONG else "", "long": LONG, "very_long": VERY_LONG}

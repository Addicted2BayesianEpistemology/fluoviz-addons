"""How long a fit may take (1.3.0), for the Domain step and the Fit step: rough, and said to be rough.

The time of the sampler grows with the values it sees (samples x points of every measurement), the classes, and the iterations of a chain (warm-up + kept); the chains run
side by side.  ``seconds = overhead + rate * values * classes * iterations``.  The ``rate`` comes from the fits of this project (the median over the last ``RECENT`` fits of
the add-on, which carry their time, sizes and sampler in the payload), or else from reference fits of the add-on's test data on a 24-thread desktop computer (``REF_RATE``);
the page shows a range of half to twice the estimate and says which.  The compilation of the model (once per computer, about a minute) is not counted.
"""
from __future__ import annotations

import numpy as np

REF_RATE = 6.6e-5          # seconds per value x class x iteration (reference fits of the test data; SPEC section 8)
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
            values = int(pl["data"]["n_samples"]) * sum(int(g["n_points"]) for g in pl["grid"])
            work = values * (int(mo["K"]) + int(mo.get("n_dark") or 0)) * (int(sa["warmup"]) + int(sa["draws"]))
            if work > 0 and sec > REF_OVERHEAD:
                rates.append((sec - REF_OVERHEAD) / work)
        except Exception:                                                        # noqa: BLE001 - an older or damaged payload is skipped
            continue
    if rates:
        return {"rate": float(np.median(rates)), "overhead": REF_OVERHEAD, "source": "project", "n": len(rates)}
    return {"rate": REF_RATE, "overhead": REF_OVERHEAD, "source": "reference", "n": 0}


def seconds(cal: dict, n_samples: int, n_points: int, classes: int, iterations: int) -> float:
    return float(cal["overhead"] + cal["rate"] * n_samples * n_points * classes * iterations)


def estimate(p, cfg, n_samples: int, n_eem: int, n_abs: int) -> dict:
    """The estimate for ``cfg`` with ``n_eem`` + ``n_abs`` points: ``{seconds, low, high, values, calibration, level: '' | long | very_long}``; the page recomputes it from
    ``calibration`` when the classes or the sampler change."""
    cal = calibration(p)
    pts = int(n_eem) + int(n_abs)
    s = seconds(cal, n_samples, pts, int(cfg.K) + int(cfg.n_dark or 0), int(cfg.warmup) + int(cfg.draws))
    return {"seconds": s, "low": s / 2, "high": 2 * s, "values": int(n_samples) * pts, "calibration": cal,
            "level": "very_long" if s > VERY_LONG else "long" if s > LONG else "", "long": LONG, "very_long": VERY_LONG}

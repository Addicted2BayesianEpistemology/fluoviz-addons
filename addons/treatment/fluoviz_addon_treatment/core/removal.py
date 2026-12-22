"""Removals of paired samples and what a feature's removal is made of.

A linear read-out of a trilinear model sees every component with a weight: the removal of the feature is ``sum_k w_k * eta_k``, where ``eta_k`` is the removal of component ``k`` and ``w_k`` the
share of the component in the signal of the feature BEFORE the step.  The difference between two features is therefore a damped version of the difference between two components
(:func:`contrast_weights`), and it has the opposite sign when the feature named after a component holds less of it than the other one."""
from __future__ import annotations

import numpy as np
from scipy import stats


def removal(before, after) -> np.ndarray:
    """``1 - after / before``; NaN where the signal before is not positive or a value is missing."""
    b, a = np.asarray(before, float), np.asarray(after, float)
    ok = np.isfinite(b) & np.isfinite(a) & (b > 0)
    return np.where(ok, 1 - a / np.where(ok, b, 1.0), np.nan)


def mean_interval(x, level: float = 0.95, method: str = "t", n_boot: int = 4000, seed: int = 0) -> dict:
    """Mean, median and interval of the mean over pairs.  ``t``: Student's t; ``bootstrap``: percentiles of the mean of resampled pairs."""
    v = np.asarray(x, float)
    v = v[np.isfinite(v)]
    n = v.size
    out = {"n": int(n), "mean": float(v.mean()) if n else np.nan, "median": float(np.median(v)) if n else np.nan, "sd": float(v.std(ddof=1)) if n > 1 else np.nan, "lo": np.nan, "hi": np.nan}
    if n < 2:
        return out
    if method == "bootstrap":
        rng = np.random.default_rng(seed)
        m = v[rng.integers(0, n, (n_boot, n))].mean(axis=1)
        out["lo"], out["hi"] = (float(q) for q in np.quantile(m, [(1 - level) / 2, (1 + level) / 2]))
    else:
        half = stats.t.ppf((1 + level) / 2, n - 1) * out["sd"] / np.sqrt(n)
        out["lo"], out["hi"] = out["mean"] - half, out["mean"] + half
    return out


def ratio_interval(before, after, level: float = 0.95) -> dict:
    """The typical removal from the mean of ``log(after / before)`` (the geometric mean of what remains), with Student's interval.  Pairs without two positive signals are left out."""
    b, a = np.asarray(before, float), np.asarray(after, float)
    ok = np.isfinite(b) & np.isfinite(a) & (b > 0) & (a > 0)
    s = mean_interval(np.log(a[ok] / b[ok]), level)
    return {"n": s["n"], "value": float(1 - np.exp(s["mean"])), "lo": float(1 - np.exp(s["hi"])), "hi": float(1 - np.exp(s["lo"]))}


def holm(p) -> np.ndarray:
    """Holm's adjusted p-values (NaN stays NaN and does not count)."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    m = ok.size
    run = 0.0
    for r, i in enumerate(ok[np.argsort(p[ok], kind="stable")]):
        run = max(run, min(1.0, (m - r) * p[i]))
        out[i] = run
    return out


def paired_test(d) -> float:
    """The p-value of Student's t for a mean difference of zero."""
    v = np.asarray(d, float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return np.nan
    sd = v.std(ddof=1)
    if sd <= 1e-15 * max(1.0, np.abs(v).max()):
        return 1.0 if abs(v.mean()) < 1e-12 else 0.0
    return float(2 * stats.t.sf(abs(v.mean()) / (sd / np.sqrt(v.size)), v.size - 1))


def shares(component_signals) -> np.ndarray:
    """``(n, F)`` signals of the components in a feature -> shares that add up to one in every sample (NaN when the model gives the feature no signal)."""
    c = np.asarray(component_signals, float)
    t = c.sum(axis=-1, keepdims=True)
    return np.where(t > 0, c / np.where(t > 0, t, 1.0), np.nan)


def expected_removal(w, eta) -> np.ndarray:
    """``sum_k w_k * eta_k`` per pair; a component without a removal counts only when its share is not zero."""
    w, eta = np.asarray(w, float), np.asarray(eta, float)
    bad = (~np.isfinite(eta) & (w > 1e-6)).any(axis=1) | ~np.isfinite(w).all(axis=1)
    return np.where(bad, np.nan, (np.where(np.isfinite(eta), eta, 0.0) * np.nan_to_num(w)).sum(axis=1))


def contrast_weights(w1, w2, a: int | None = None, b: int | None = None) -> dict:
    """Two features with the median shares ``w1`` and ``w2``.  ``a`` and ``b`` are the components they stand for (their main ones when left out; ``alpha`` is then never negative).  ``alpha``, the damping: the mean of the excess of ``a`` in the first feature and of the
    excess of ``b`` in the second.  With two components the difference of the feature removals is exactly ``alpha`` times the difference of the component removals.  None when both features stand for the
    same component: their difference says little about two components.  ``pairs_factor`` = ``1 / alpha ** 2``: how many times more pairs the features need than the components would."""
    w1, w2 = np.asarray(w1, float), np.asarray(w2, float)
    if not (np.isfinite(w1).all() and np.isfinite(w2).all()):
        return {"a": None, "b": None, "alpha": None, "pairs_factor": None}
    a = int(np.argmax(w1)) if a is None else a
    b = int(np.argmax(w2)) if b is None else b
    if a == b:
        return {"a": a, "b": b, "alpha": None, "pairs_factor": None}
    al = 0.5 * ((w1[a] - w2[a]) + (w2[b] - w1[b]))
    return {"a": a, "b": b, "alpha": float(al), "pairs_factor": float(1 / al ** 2) if abs(al) > 1e-9 else None}

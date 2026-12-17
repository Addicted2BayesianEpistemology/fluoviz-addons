"""Choosing the number of classes and the model, and how stable a fit is (SPEC section 5b).  numpy and scipy only: the package's fit objects (read back from the engine) and
the leave-one-out the engine computed.

* ``loo_summary``: the leave-one-out of one fit in words (elpd, its SE, p_loo, the samples whose Pareto k is above 0.7).
* ``chain_agreement``: do the chains of one fit find the same classes?  The relabelled loadings are averaged chain by chain and compared by their congruence.
* ``class_signature`` / ``match_fits``: the same classes in fits made with other seeds?  Classes are matched by congruence (Hungarian assignment within fluorescent and
  dark classes) and the congruence of every class with its match is reported.
* ``feasible_width``: how far one class can be mixed into another with no change in the fit (the widest feasible shear between two classes of a kind).
* ``choose`` and ``checklist``: the best elpd, the one-standard-error choice and a traffic-light list of what supports it.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .. import vendor  # noqa: F401
import mblfplus as mp
from mblfplus.identification import congruence_features

from . import summaries as SM

K_OK = 0.7                     # Pareto k above this: the leave-one-out of the sample is unreliable (Vehtari et al. 2017, 2024)
PARETO_SHARE = 0.2             # the checklist turns red when more than this share of the samples has a Pareto k above K_OK
SAME = 0.95                    # congruence at or above which two classes are the same shape
SIMILAR = 0.85                 # congruence at or above which they are similar; below: not reproduced
SIGNATURE_DRAWS = 200
KIND_ORDER = {"bfp": 0, "mvtblf_plus": 1}          # at the same number of classes, BFP (a product of two spectra) is the simpler model
KIND_SHORT = {"bfp": "BFP", "mvtblf_plus": "MvtBLF+"}


def model_words(kind: str, K: int, n_dark: int = 0) -> str:
    dark = f" + {n_dark} dark" if n_dark else ""
    return f"{KIND_SHORT.get(kind, kind)} with {K}{dark} class{'es' if K + n_dark != 1 else ''}"


# ----------------------------------------------------------------------------- the leave-one-out of one fit
def n_values(fit) -> np.ndarray:
    """The number of observed values of every sample over all its measurements (N,)."""
    return np.sum([np.isfinite(np.asarray(m.data, float)).sum(axis=0) for m in fit.modes], axis=0).astype(float)


def loo_summary(raw: dict | None, nvals: np.ndarray | None = None) -> dict | None:
    """The engine's leave-one-out (``engine_job.leave_one_out``) with what the page shows: the elpd per measured value of every sample, how many samples have a Pareto k
    above ``K_OK``, and a sentence.  None when it was not computed; ``{"error", "text"}`` when it failed."""
    if not raw:
        return None
    if raw.get("error"):
        return {"error": raw["error"], "text": raw["error"] + " The misfit of every sample is shown instead."}
    pw = np.asarray(raw["pointwise"], float)
    k = np.asarray(raw["pareto_k"], float)
    nv = np.ones_like(pw) if nvals is None else np.maximum(np.asarray(nvals, float), 1.0)
    bad = int(np.sum(k > K_OK))
    n = pw.size
    if bad == 0:
        text = f"The leave-one-out is reliable for all {n} samples (every Pareto k is at most {K_OK})."
    else:
        text = (f"{bad} of the {n} samples {'has' if bad == 1 else 'have'} a Pareto k above {K_OK}: the model changes noticeably without "
                f"{'it' if bad == 1 else 'them'} (influential or unusual), so {'its held-out number is' if bad == 1 else 'their held-out numbers are'} rough and the elpd somewhat optimistic. "
                "Look at them in the Samples tab.")
    # 1.4.0 (audit item 8): the effective size of the importance weights of every held-out sample (median over the posterior draws), the importance draws used
    ess = np.asarray(raw.get("is_ess_median") or [], float)
    used = np.asarray(raw.get("importance_used") or [], float)
    ess_out = {}
    if ess.size:
        low = int(np.sum(ess < float(raw.get("min_is_ess") or 10)))
        ess_out = {"is_ess_median": ess, "is_ess_min": np.asarray(raw.get("is_ess_min") or [], float), "importance_used": used, "n_low_ess": low,
                   "n_raised": int(np.sum(used > float(raw.get("n_importance") or 0)))}
        if low:
            text += (f" For {low} sample{'s' if low != 1 else ''} the integral over the class scores stays rough even with {int(used.max())} importance draws (effective "
                     f"size below {int(raw.get('min_is_ess') or 10)}): {'its' if low == 1 else 'their'} held-out density is biased low, more so with more classes, "
                     "so the comparison leans toward fewer classes.")
        elif ess_out["n_raised"]:
            text += (f" The integral over the class scores needed more importance draws for {ess_out['n_raised']} sample{'s' if ess_out['n_raised'] != 1 else ''} "
                     f"(up to {int(used.max())}); every sample now has an effective size of at least {int(raw.get('min_is_ess') or 10)}.")
    return {"elpd": float(raw["elpd"]), "se": float(raw["se"]), "p_loo": float(raw["p_loo"]), "pointwise": pw, "pareto_k": k, "per_value": pw / nv, "n_values": nv, **ess_out,
            "n_bad": bad, "k_max": float(np.nanmax(k)) if np.isfinite(k).any() else None, "n_draws": int(raw.get("n_draws") or 0),
            "n_importance": int(raw.get("n_importance") or 0), "seconds": float(raw.get("seconds") or 0.0), "text": text}


# ----------------------------------------------------------------------------- classes as unit vectors
def _features(fit, idx=None) -> np.ndarray:
    """The relabelled loadings of every draw as unit vectors per mode (``congruence_features``), (chain, draw, D, P, K)."""
    C, S = fit.draws["lp__"].shape
    idx = np.arange(S) if idx is None else idx
    lam = [np.asarray(fit.loadings(d)[:, idx], float).reshape((C * idx.size,) + fit.loadings(d).shape[2:]) for d in range(1, fit.D + 1)]
    F = congruence_features(lam, fit._grams())
    return F.reshape((C, idx.size) + F.shape[1:])


def _unit(F: np.ndarray) -> np.ndarray:
    """Normalise (..., D, P, K) to unit norm over P in every mode (a class absent from a mode stays zero)."""
    nrm = np.linalg.norm(F, axis=-2, keepdims=True)
    return np.divide(F, nrm, out=np.zeros_like(F), where=nrm > 1e-12)


def congruence(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """(K_a, K_b) congruence between the classes of two signatures (D, P, K): the mean over the modes where both are present of their inner products."""
    num = np.einsum("dpk,dpl->kl", A, B)
    pa = (np.linalg.norm(A, axis=1) > 0).astype(float)
    pb = (np.linalg.norm(B, axis=1) > 0).astype(float)
    cnt = np.einsum("dk,dl->kl", pa, pb)
    return np.divide(num, cnt, out=np.zeros_like(num), where=cnt > 0)


def class_signature(fit) -> np.ndarray:
    """The posterior mean shape of every class as unit vectors (D, P, K), from the relabelled draws."""
    F = _features(fit, fit._index(SIGNATURE_DRAWS))
    return _unit(F.mean(axis=(0, 1)))


def chain_agreement(fit) -> dict:
    """Did the chains find the same classes?  The mean of the relabelled loadings of every chain, compared class by class (the smallest congruence over the pairs of chains).
    A class below ``SAME`` in some pair means the chains sat on different solutions (modes) for it: R-hat is then high, and the class is an average of several shapes."""
    F = _features(fit, fit._index(SIGNATURE_DRAWS))
    C = F.shape[0]
    K = F.shape[-1]
    if C < 2:
        return {"min": [None] * K, "agree": True, "n_chains": int(C), "text": "One chain: the agreement of chains cannot be checked."}
    means = _unit(F.mean(axis=1))                                                     # (C, D, P, K)
    low = np.ones(K)
    for a in range(C):
        for b in range(a + 1, C):
            low = np.minimum(low, np.diag(congruence(means[a], means[b])))
    names = [n.lower() for n in SM.class_names(fit)]
    bad = [names[k] for k in range(K) if low[k] < SAME]
    text = (f"The {C} chains found the same shape for every class (smallest congruence between chains {low.min():.3f})." if not bad else
            f"The chains found different shapes for {', '.join(bad)} (smallest congruence between chains {low.min():.3f}, below {SAME}): they sat on different solutions. "
            "Fit again with more warm-up, or with fewer classes.")
    return {"min": [float(x) for x in low], "agree": not bad, "n_chains": int(C), "text": text}


def match_fits(ref: np.ndarray, other: np.ndarray, groups) -> tuple[np.ndarray, np.ndarray]:
    """Match the classes of ``other`` to those of ``ref`` (signatures (D, P, K)) by congruence, within each group (fluorescent, dark).  Returns ``(perm, cong)``:
    class ``perm[k]`` of ``other`` is matched to class k of ``ref``, with congruence ``cong[k]``."""
    G = congruence(ref, other)
    groups = np.asarray(groups)
    K = G.shape[0]
    perm = np.arange(K)
    for g in np.unique(groups):
        ix = np.flatnonzero(groups == g)
        rows, cols = linear_sum_assignment(-G[np.ix_(ix, ix)])
        perm[ix[rows]] = ix[cols]
    return perm, G[np.arange(K), perm]


def seed_stability(sigs: list[np.ndarray], groups, names: list[str]) -> dict:
    """The classes of fits of one model made with different seeds (their ``class_signature``): every fit is matched to the first; per class the smallest congruence with its
    match over the other fits, and a verdict."""
    fits = sigs
    K = sigs[0].shape[-1]
    low = np.ones(K)
    for s in sigs[1:]:
        _perm, cong = match_fits(sigs[0], s, groups)
        low = np.minimum(low, cong)
    rows = []
    for k in range(K):
        c = float(low[k])
        level = "good" if c >= SAME else "warning" if c >= SIMILAR else "critical"
        words = {"good": f"the same shape in all {len(fits)} fits", "warning": f"a similar but not the same shape in all {len(fits)} fits",
                 "critical": f"not reproduced: another seed gives another shape"}[level]
        rows.append({"k": k, "name": names[k], "min_congruence": c, "level": level, "text": f"{names[k]}: {words} (smallest congruence {c:.3f})."})
    worst = min(r["min_congruence"] for r in rows) if rows else 1.0
    return {"n_fits": len(fits), "classes": rows, "min": float(worst),
            "level": "good" if worst >= SAME else "warning" if worst >= SIMILAR else "critical"}


# ----------------------------------------------------------------------------- the feasible set
def _widest(lower, upper):
    w = np.asarray(upper, float) - np.asarray(lower, float)                         # (S, K, K), zero between kinds and on the diagonal
    w = np.where(np.isfinite(w), w, np.nan)
    per = np.nanmax(w.reshape(w.shape[0], -1), axis=1)
    q = np.nanquantile(per, (0.05, 0.5, 0.95)) if np.isfinite(per).any() else [np.nan] * 3
    return w, q


def feasible_width(fit, max_draws: int = 100) -> dict:
    """The widest feasible shear between two classes of the same kind, per draw (1.4.0: ``core.feasible.feasible_set``, the interval of ``a`` in S_k - a S_l, eta_l + a eta_k
    that makes nothing negative beyond the measurement error, audit item 1; the strict bound of a non-negative factorisation, which the far tails of the strictly positive
    shapes set, as ``strict_*``).  The width is the whole range of ``a``, both directions of the shear (``upper - lower``); the shapes have unit volume, so it is counted in
    unit shapes of the other class.  0 = the classes are unique; its median and 90 % interval over the draws, and the pair where it is widest."""
    from .feasible import feasible_set
    if fit.K < 2:
        return {"median": 0.0, "q05": 0.0, "q95": 0.0, "pair": None, "strict_median": 0.0, "text": "One class: nothing to mix."}
    fs = feasible_set(fit, max_draws=max_draws)
    w, q = _widest(fs["lower"], fs["upper"])
    _ws, qs = _widest(fs["strict_lower"], fs["strict_upper"])
    med = np.nanmedian(w, axis=0)
    k, l = np.unravel_index(int(np.nanargmax(np.where(np.isfinite(med), med, -np.inf))), med.shape)
    return {"median": float(q[1]), "q05": float(q[0]), "q95": float(q[2]), "pair": [int(k), int(l)],
            "strict_median": float(qs[1]), "strict_q05": float(qs[0]), "strict_q95": float(qs[2]),
            "text": f"The shear between class {k + 1} and class {l + 1} (S{k + 1} - a S{l + 1}, both directions) can range over {q[1]:.3g} unit shapes (median over the draws) "
                    f"with nothing negative beyond the measurement error, so with no change the data can see"
                    + (" (more than a whole class: the scores of one class can be near zero in some samples)" if q[1] > 1 else "")
                    + f"; with exact non-negativity everywhere, which the far tails of the shapes decide, it would be {qs[1]:.3g}."}


# ----------------------------------------------------------------------------- choosing
def simplicity(row: dict) -> tuple:
    return (int(row["K"]) + int(row.get("n_dark") or 0), KIND_ORDER.get(row["kind"], 9))


def choose(rows: list[dict]) -> dict:
    """The best elpd and the one-standard-error choice (``mblfplus.diagnostics.one_se_rule``: the simplest model whose elpd is within one paired SE of the best) among the
    fits with a leave-one-out; with the difference of every fit to the best and its SE.  The candidates are ordered from simple to complex (fewer classes first; at the
    same number, BFP before MvtBLF+)."""
    cand = [r for r in rows if r.get("loo") and r["loo"].get("pointwise") is not None]
    if not cand:
        return {"best": None, "chosen": None, "table": [], "text": "No fit has a leave-one-out, so no model can be chosen on the data."}
    order = sorted(cand, key=simplicity)
    pointwise = {i: np.asarray(r["loo"]["pointwise"], float) for i, r in enumerate(order)}
    best, chosen, table = mp.one_se_rule(pointwise)
    diffs = []
    for t in table:
        r = order[t["K"]]
        diffs.append({"key": r["key"], "elpd": t["elpd"], "se": t["se"], "elpd_diff": t["elpd_diff"], "se_diff": t["se_diff"],
                      "within_one_se": bool(-t["elpd_diff"] <= t["se_diff"])})
    b, c = order[best], order[chosen]
    near = [d for d in diffs if d["within_one_se"] and d["key"] != b["key"]]
    text = (f"The highest elpd is that of {b['words']} ({b['loo']['elpd']:.1f} ± {b['loo']['se']:.1f}). "
            + (f"It is also the simplest model within one standard error of the best, so it is the choice." if c["key"] == b["key"] else
               f"{c['words']} is within one standard error of it (difference {[d for d in diffs if d['key'] == c['key']][0]['elpd_diff']:.1f} ± "
               f"{[d for d in diffs if d['key'] == c['key']][0]['se_diff']:.1f}) and simpler, so it is the choice (the one-standard-error rule)."))
    return {"best": b["key"], "chosen": c["key"], "table": diffs, "n_within": len(near) + 1, "text": text}


def _item(cid: str, title: str, status: str, text: str) -> dict:
    return {"id": cid, "title": title, "status": status, "text": text}


def checklist(rows: list[dict], ch: dict, n_samples: int) -> dict:
    """The traffic-light list of the scan (as the PARAFAC page has it): good | warning | critical | unknown per item, and a verdict in words."""
    by = {r["key"]: r for r in rows}
    items = []
    failed = [r for r in rows if r.get("error")]
    done = [r for r in rows if not r.get("error")]
    if failed:
        items.append(_item("failed", "Every fit ran", "critical" if not done else "warning",
                           f"{len(failed)} of {len(rows)} fits failed: " + "; ".join(f"{r['words']} ({r['error']})" for r in failed[:3]) + "."))
    bad = [r for r in done if r["verdict"]["level"] == "bad"]
    warn = [r for r in done if r["verdict"]["level"] == "warn"]
    if not done:
        return {"items": items, "verdict": {"level": "critical", "text": "No fit succeeded, so nothing can be chosen."}}
    c = by.get(ch.get("chosen")) if ch.get("chosen") else None
    b = by.get(ch.get("best")) if ch.get("best") else None
    if bad:
        st = "critical" if c is not None and c in bad else "warning"
        items.append(_item("converged", "The sampler passed its checks", st, f"{', '.join(r['words'] for r in bad)}: the sampler did NOT pass its checks, so "
                           f"{'its' if len(bad) == 1 else 'their'} elpd is not reliable. Fit {'it' if len(bad) == 1 else 'them'} again longer before comparing."))
    elif warn:
        items.append(_item("converged", "The sampler passed its checks", "warning", f"{', '.join(r['words'] for r in warn)}: passed with warnings; read the elpd as approximate."))
    else:
        items.append(_item("converged", "The sampler passed its checks", "good", f"Every fit passed the checks of the sampler."))
    if c is None:
        items.append(_item("choice", "A choice on the data", "unknown", ch.get("text") or "No leave-one-out was computed."))
        return {"items": items, "verdict": {"level": "warning", "text": ch.get("text") or ""}}
    n_within = int(ch.get("n_within") or 1)
    items.append(_item("choice", "The one-standard-error choice", "good" if n_within == 1 else "warning",
                       ch["text"] + (f" {n_within} models are within one standard error of the best: the data hardly tell them apart." if n_within > 1 else "")))
    simpler = [by[d["key"]] for d in ch["table"] if simplicity(by[d["key"]]) < simplicity(c)]
    if simpler:
        nxt = max(simpler, key=simplicity)
        d = np.asarray(nxt["loo"]["pointwise"], float) - np.asarray(c["loo"]["pointwise"], float)
        diff, se = float(d.sum()), float(np.sqrt(d.size * np.var(d, ddof=1))) if d.size > 1 else 0.0
        z = -diff / max(se, 1e-12)
        st = "good" if z >= 2 else "warning"
        items.append(_item("simpler", "The next simpler model is worse", st,
                           f"{nxt['words']} has an elpd lower than {c['words']} by {-diff:.1f} ± {se:.1f} ({z:.1f} standard errors of the paired difference)"
                           + (": clearly worse." if st == "good" else ": the difference is small, so the simpler model is nearly as good; prefer it if its classes are easier to read.")))
    lo = c.get("loo") or {}
    nb = int(lo.get("n_bad") or 0)
    st = "good" if nb == 0 else "warning" if nb <= max(1, PARETO_SHARE * n_samples) else "critical"
    items.append(_item("pareto", "The leave-one-out is reliable", st,
                       f"For {c['words']}: " + (f"every Pareto k is at most {K_OK}." if nb == 0 else
                                                f"{nb} of {n_samples} samples {'has' if nb == 1 else 'have'} a Pareto k above {K_OK} (largest {lo.get('k_max') or 0:.2f}): "
                                                f"{'its held-out number is' if nb == 1 else 'their held-out numbers are'} rough, and the elpd is somewhat optimistic." + (" More than a fifth of the samples: the comparison rests on rough numbers; refitting without groups of samples (K-fold "
                                                   "cross-validation, not in this add-on) would be needed to be sure." if st == "critical" else ""))))
    use = c.get("use") or {}
    over = [r for r in done if (r.get("use") or {}).get("empty")]
    if use.get("empty"):
        items.append(_item("used", "Every class is used", "warning", f"{c['words']}: {use.get('text')}"))
    else:
        txt = f"{c['words']}: every class is clearly used."
        if over:
            txt += " " + " ".join(f"{r['words']}: the data use {r['use']['used']} of {r['use']['K']} fluorescent classes." for r in over[:3])
        items.append(_item("used", "Every class is used", "good", txt))
    ag = c.get("chains") or {}
    items.append(_item("chains", "The chains agree", "good" if ag.get("agree", True) else "critical", ag.get("text") or "Not checked."))
    stab = c.get("seeds")
    if stab:
        names = [x["name"] for x in stab["classes"] if x["level"] != "good"]
        items.append(_item("seeds", "The same classes with other seeds", stab["level"],
                           f"{stab['n_fits']} fits with different seeds: " + (f"every class came back (smallest congruence {stab['min']:.3f})." if not names else
                                                                               " ".join(x["text"] for x in stab["classes"] if x["level"] != "good"))))
    else:
        items.append(_item("seeds", "The same classes with other seeds", "unknown", "Not checked: scan again with Check the stability with more than one seed."))
    fw = c.get("feasible") or {}
    if fw:
        items.append(_item("feasible", "What the leave-one-out cannot decide", "unknown",
                           f"{fw.get('text', '')} The solutions inside the feasible set fit equally well, so no elpd can choose among them: the prior does."))
    levels = [i["status"] for i in items]
    level = "critical" if "critical" in levels else "warning" if "warning" in levels else "good"
    head = f"Choose {c['words']}."
    if level == "critical":
        head = f"{c['words']} has the best support, but a check failed: resolve it before relying on the choice."
    elif level == "warning":
        head = f"{c['words']} is the choice, with reservations (see the amber items)."
    return {"items": items, "verdict": {"level": level, "text": head + " " + ch["text"]}}

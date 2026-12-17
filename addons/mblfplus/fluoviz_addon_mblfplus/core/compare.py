"""Are these the PARAFAC components?  The classes of a fit against the components of a PARAFAC model (or a table of component spectra, such as an OpenFluor model file), by Tucker
congruence, with an interval over the posterior draws (review item 19).  numpy and scipy only.

* **BFP**: every class is an emission spectrum times an excitation spectrum, like a PARAFAC component, so the two spectra are compared as OpenFluor and FluoViz's PARAFAC page
  compare models: the congruence of the emission spectra, that of the excitation spectra, and their product (the similarity the matching maximises).
* **MvtBLF+**: a class is a surface of free shape, so its surface is compared with the surface of every component (the outer product of its emission and excitation spectra) at
  the points of the model.  For a class that is itself a product, the congruence of the surfaces is the product of the congruences of the two spectra; it is therefore stricter
  than asking each spectrum to reach the limit.

The reference spectra are read at the wavelengths of the model: taken as they are when the model's wavelengths are wavelengths of the reference, otherwise interpolated linearly
inside the reference's range; wavelengths outside it are left out (as OpenFluor and ``component_similarity`` compare the overlapping range only).

The congruence is the discretised L2 inner product, so it is taken with quadrature weights (1.4.0, audit item 4): the trapezoid weights of each axis for the spectra, the
model's own weights for the surfaces.  Unweighted, an uneven axis weighs each region by how many points it has: the adaptive placement of the points puts them where the
samples bend, around the peaks, which inflated the congruence (a toy band against a reference with an extra shoulder: 0.954 on an even grid, 0.996 unweighted on points dense at
the peak, 0.957 with the weights).  BFP's excitation spectra are compared on the excitation wavelengths of the EEM only, not on the absorbance-only wavelengths of its axis.

The classes are paired with the components one to one (Hungarian assignment) on the posterior mean of the similarity; the interval of a pair is the 5 % and 95 % quantiles of its
congruence over the draws.  A pair is called ``same`` when the median of its congruence (for BFP the smaller of the emission and excitation congruences) is at least ``SAME``
(0.95, OpenFluor's limit), ``similar`` from ``SIMILAR`` (0.85), ``different`` below.
"""
from __future__ import annotations

import numpy as np

SAME = 0.95
SIMILAR = 0.85
LEVEL = (0.05, 0.5, 0.95)
VERDICT_WORDS = {"same": "the same component", "similar": "similar", "different": "different"}


class CompareError(ValueError):
    """A comparison that cannot be made (plain English)."""


def trapezoid_weights(x: np.ndarray) -> np.ndarray:
    """The trapezoid quadrature weights of the points ``x`` (any order; half the distance between the neighbours, half an interval at the ends), summing to one."""
    x = np.asarray(x, float).reshape(-1)
    if x.size < 2:
        return np.ones(x.size)
    o = np.argsort(x)
    xs = x[o]
    w = np.empty(x.size)
    w[1:-1] = 0.5 * (xs[2:] - xs[:-2])
    w[0], w[-1] = 0.5 * (xs[1] - xs[0]), 0.5 * (xs[-1] - xs[-2])
    out = np.empty(x.size)
    out[o] = w
    s = out.sum()
    return out / s if s > 0 else np.full(x.size, 1.0 / x.size)


def tucker(P: np.ndarray, Q: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Tucker congruence between the columns of ``P`` ``(..., m, a)`` and ``Q`` ``(m, b)``: ``(..., a, b)`` (0 for a column of zeros), with the quadrature weights ``w`` ``(m,)``
    of the points (None: all equal, the plain sum)."""
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)
    w = np.ones(P.shape[-2]) if w is None else np.asarray(w, float).reshape(-1)
    num = np.einsum("...ma,m,mb->...ab", P, w, Q)
    na = np.sqrt(np.einsum("...ma,m,...ma->...a", P, w, P))
    nb = np.sqrt(np.einsum("mb,m,mb->b", Q, w, Q))
    den = na[..., :, None] * nb[None, :]
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


def read_at(L: np.ndarray, ax_from: np.ndarray, ax_to: np.ndarray) -> tuple[np.ndarray, bool]:
    """Loadings ``L`` ``(n_from, F)`` at the wavelengths ``ax_to`` (NaN outside the range of ``ax_from`` or where ``L`` is missing), and whether no interpolation was needed
    (every wavelength of ``ax_to`` inside the range is a wavelength of ``ax_from``)."""
    ax_from, ax_to, L = np.asarray(ax_from, float), np.asarray(ax_to, float), np.asarray(L, float)
    order = np.argsort(ax_from)
    ax_from, L = ax_from[order], L[order]
    ok = np.isfinite(L).all(axis=1)
    a, V = ax_from[ok], L[ok]
    out = np.full((ax_to.size, L.shape[1]), np.nan)
    if a.size < 2:
        return out, False
    inside = (ax_to >= a[0] - 1e-9) & (ax_to <= a[-1] + 1e-9)
    for f in range(L.shape[1]):
        out[inside, f] = np.interp(ax_to[inside], a, V[:, f])
    exact = bool(np.all(np.min(np.abs(ax_to[inside][:, None] - a[None, :]), axis=1) <= 1e-6)) if inside.any() else False
    return out, exact


def _q(x: np.ndarray) -> dict:
    q = np.quantile(np.asarray(x, float), LEVEL)
    return {"q05": float(q[0]), "median": float(q[1]), "q95": float(q[2])}


def verdict(value: float) -> str:
    return "same" if value >= SAME else "similar" if value >= SIMILAR else "different"


def _assign(sim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(-np.asarray(sim, float))
    return r, c


def _summary(pairs: list, names: list, other: list, empty: list, kind: str) -> str:
    good = [p for p in pairs if p["verdict"] in ("same", "similar")]
    real = [p for p in pairs if not p["empty"]]
    parts = [f"{p['class']} and {p['component']} ({VERDICT_WORDS[p['verdict']]}, {p['measure']} {p['value']['median']:.3f}, 90 % interval {p['value']['q05']:.3f} to "
             f"{p['value']['q95']:.3f})" for p in pairs]
    n_same = sum(1 for p in real if p["verdict"] == "same")
    n_sim = sum(1 for p in real if p["verdict"] == "similar")
    head = (f"{n_same} of the {len(real)} classes {'is' if n_same == 1 else 'are'} the same as a component of the reference (at least {SAME}) and {n_sim} "
            f"{'is' if n_sim == 1 else 'are'} similar (at least {SIMILAR}).")
    if not good:
        head = f"No class matches a component of the reference (every congruence below {SIMILAR})."
    tail = " Pairs: " + "; ".join(parts) + "." if parts else ""
    if empty:
        tail += f" {', '.join(empty)} may be empty: {'its' if len(empty) == 1 else 'their'} shape comes from the prior, so {'its' if len(empty) == 1 else 'their'} match means little."
    if kind == "surface":
        tail += (" The classes of MvtBLF+ are compared as whole surfaces with the product of the two spectra of every component; for a class that is a product itself this is "
                 "the product of the two spectral congruences, so it is stricter than the limit applied to each spectrum.")
    return head + tail


def compare_spectra(u: np.ndarray, v: np.ndarray, em: np.ndarray, ex: np.ndarray, B: np.ndarray, C: np.ndarray, em_ref: np.ndarray, ex_ref: np.ndarray, names: list,
                    other: list, empty: list | None = None) -> dict:
    """BFP: emission draws ``u`` ``(S, n_em, K)`` on ``em``, excitation draws ``v`` ``(S, n_ex, K)`` on ``ex``, against the reference emission ``B`` ``(J, F)`` on ``em_ref`` and
    excitation ``C`` ``(I, F)`` on ``ex_ref``."""
    empty = list(empty or [False] * len(names))
    B2, ex_b = read_at(B, em_ref, em)
    C2, ex_c = read_at(C, ex_ref, ex)
    ke, kx = np.isfinite(B2).all(axis=1), np.isfinite(C2).all(axis=1)
    if ke.sum() < 3 or kx.sum() < 3:
        raise CompareError("The wavelengths of the reference and of the model barely overlap (fewer than 3 common emission or excitation wavelengths): they cannot be compared.")
    em, ex = np.asarray(em, float), np.asarray(ex, float)
    te = tucker(np.asarray(u, float)[:, ke], B2[ke], trapezoid_weights(em[ke]))  # (S, K, F)
    tx = tucker(np.asarray(v, float)[:, kx], C2[kx], trapezoid_weights(ex[kx]))
    comb = np.abs(te) * np.abs(tx)
    r, c = _assign(comb.mean(axis=0))
    pairs = []
    for k, f in zip(r, c):
        m = np.minimum(te[:, k, f], tx[:, k, f])
        val = _q(m)
        pairs.append({"k": int(k), "f": int(f), "class": names[k], "component": other[f], "emission": _q(te[:, k, f]), "excitation": _q(tx[:, k, f]),
                      "combined": _q(comb[:, k, f]), "value": val, "measure": "smaller congruence of the two spectra", "verdict": verdict(val["median"]),
                      "empty": bool(empty[k])})
    out = {"kind": "spectra", "names": list(names), "other": list(other), "pairs": pairs,
           "matrix": {"emission": te.mean(axis=0), "excitation": tx.mean(axis=0), "combined": comb.mean(axis=0)},
           "unmatched_classes": [names[k] for k in range(len(names)) if k not in set(r.tolist())],
           "unmatched_components": [other[f] for f in range(len(other)) if f not in set(c.tolist())],
           "grid": _grid_words(em[ke], ex[kx], ex_b and ex_c, int(ke.sum()), int(kx.sum()), np.asarray(em).size, np.asarray(ex).size)}
    out["text"] = _summary(pairs, names, other, [names[k] for k in range(len(names)) if empty[k]], "spectra")
    return out


def compare_surfaces(f: np.ndarray, coords: np.ndarray, B: np.ndarray, C: np.ndarray, em_ref: np.ndarray, ex_ref: np.ndarray, names: list, other: list,
                     empty: list | None = None, weights: np.ndarray | None = None) -> dict:
    """MvtBLF+: class surfaces ``f`` ``(S, M, K)`` at the points ``coords`` ``(M, 2)`` (emission, excitation) against the outer products of the reference spectra, with the
    quadrature weights ``weights`` ``(M,)`` of the points (the model's; None: equal)."""
    empty = list(empty or [False] * len(names))
    coords = np.asarray(coords, float)
    em_u, ie = np.unique(coords[:, 0], return_inverse=True)
    ex_u, ix = np.unique(coords[:, 1], return_inverse=True)
    B2, ex_b = read_at(B, em_ref, em_u)
    C2, ex_c = read_at(C, ex_ref, ex_u)
    R = B2[np.asarray(ie).reshape(-1)] * C2[np.asarray(ix).reshape(-1)]             # (M, F)
    keep = np.isfinite(R).all(axis=1)
    if keep.sum() < 10:
        raise CompareError("The EEM of the reference and that of the model barely overlap (fewer than 10 common points): they cannot be compared.")
    t = tucker(np.asarray(f, float)[:, keep], R[keep], None if weights is None else np.asarray(weights, float)[keep])   # (S, K, F)
    r, c = _assign(np.abs(t).mean(axis=0))
    pairs = []
    for k, j in zip(r, c):
        val = _q(t[:, k, j])
        pairs.append({"k": int(k), "f": int(j), "class": names[k], "component": other[j], "surface": val, "value": val, "measure": "congruence of the surfaces",
                      "verdict": verdict(val["median"]), "empty": bool(empty[k])})
    used_em, used_ex = np.unique(coords[keep, 0]), np.unique(coords[keep, 1])
    out = {"kind": "surface", "names": list(names), "other": list(other), "pairs": pairs, "matrix": {"surface": t.mean(axis=0)},
           "unmatched_classes": [names[k] for k in range(len(names)) if k not in set(r.tolist())],
           "unmatched_components": [other[j] for j in range(len(other)) if j not in set(c.tolist())],
           "grid": _grid_words(used_em, used_ex, ex_b and ex_c, int(used_em.size), int(used_ex.size), em_u.size, ex_u.size, int(keep.sum()), coords.shape[0])}
    out["text"] = _summary(pairs, names, other, [names[k] for k in range(len(names)) if empty[k]], "surface")
    return out


def _grid_words(em, ex, exact: bool, n_em: int, n_ex: int, all_em: int, all_ex: int, n_points: int | None = None, all_points: int | None = None) -> dict:
    em, ex = np.asarray(em, float), np.asarray(ex, float)
    how = ("The reference was read at the wavelengths of the model (they are wavelengths of the reference: nothing was interpolated)" if exact else
           "The reference was interpolated linearly onto the wavelengths of the model")
    text = (f"{how}; compared over {n_em} of the model's {all_em} emission wavelengths ({em.min():g} to {em.max():g} nm) and {n_ex} of its {all_ex} excitation wavelengths "
            f"({ex.min():g} to {ex.max():g} nm)")
    if n_points is not None:
        text += f", {n_points} of its {all_points} EEM points"
    return {"interpolated": not exact, "n_em": n_em, "n_ex": n_ex, "em_range": [float(em.min()), float(em.max())], "ex_range": [float(ex.min()), float(ex.max())],
            "n_points": n_points, "text": text + "."}

"""A frozen non-negative latent class model that reads samples as FluoViz hands them over (``ApplyData``): the saved model, and the projection of the samples a fit left out.

The samples are read exactly like the training samples: the EEM at the points of the model's grid (no averaging), the absorbance cleaned like the training spectra (the clean-up of
the Corrections page, ``absorbance_at``) at the model's wavelengths, both divided by the scale of the training data.  Nothing is estimated from the new samples.  Covariates are read
from the metadata when the model has covariates of the metadata (``meta:`` keys) and the sample has a value (a category is coded like the training samples); otherwise, and when its
level of a category is not one the model was fitted with, the sample is scored with its covariates integrated out over the training samples (``core.frozen``).  numpy / scipy and FluoViz's frozen-model helpers.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fluoviz.analysis.frozen import FrozenError

from ..core import frozen as FZ


@dataclass
class Evaluation:
    n: int
    usable: np.ndarray                 # (n,) at least one mode could be read
    why: list                          # per sample: why it is not usable / notes
    Ys: list                           # per mode (M_d, n) in data units, NaN = not measured
    present: np.ndarray                # (n, D)
    coverage: np.ndarray               # (n,) share of the EEM points measured
    known: np.ndarray                  # (n,) covariates known (True when the model has none)
    scores: np.ndarray                 # (n, K) posterior mean, data units
    lower: np.ndarray
    upper: np.ndarray
    sd: np.ndarray
    cond: np.ndarray                   # (S, n, K) conditional means per draw (rescaled units)
    log_density: np.ndarray            # (n,)
    per_value: np.ndarray              # (n,) log density per measured value
    misfit: dict = field(default_factory=dict)        # mode name -> (n,)
    abs_pred: dict | None = None       # the absorbance predicted from the EEM: mean, lower, upper, sd (M, n)
    abs_surprise: np.ndarray | None = None
    abs_outside: np.ndarray | None = None
    typical: np.ndarray | None = None  # inside | unusual | outside | unknown
    limits: list = field(default_factory=list)        # per sample the reference it was judged against
    cov_why: list = field(default_factory=list)       # per sample why its covariates are unknown (a level the model does not know, a missing value)
    log_scores: np.ndarray | None = None              # (n, K) posterior mean of log eta, data units (1.4.0)
    log_sd: np.ndarray | None = None


def _match(axis_data, values, what: str) -> np.ndarray:
    a = np.asarray(axis_data, float)
    out = np.empty(len(values), int)
    for j, v in enumerate(np.asarray(values, float)):
        k = int(np.argmin(np.abs(a - v))) if a.size else -1
        if k < 0 or abs(a[k] - v) > 1e-6 * max(1.0, abs(v)):
            raise FrozenError(f"The {what} of the samples is not on the wavelength grid of the model (the model needs {v:g} nm). Apply the model through its own data recipe, "
                              "which puts the samples on the model's grid.")
        out[j] = k
    return out


class PlusModel:
    """The frozen model (``core.frozen`` tree) with the reading of ``ApplyData``."""

    def __init__(self, tree: dict):
        try:
            self.scorer = FZ.Scorer(tree)
        except FZ.FrozenModelError as exc:
            raise FrozenError(str(exc)) from None
        self.tree = tree

    @property
    def names(self) -> list[str]:
        return list(self.scorer.names)

    @property
    def K(self) -> int:
        return self.scorer.K

    @property
    def class_names(self) -> list[str]:
        return list(self.tree.get("names") or [f"Class {k + 1}" for k in range(self.K)])

    @property
    def tags(self) -> list[str]:
        nd = int(self.tree.get("n_dark", 0))
        nf = self.K - nd
        return [f"mblfplus_c{k + 1}" for k in range(nf)] + [f"mblfplus_d{k + 1}" for k in range(nd)]

    @property
    def cov(self) -> dict | None:
        return self.tree.get("cov")

    def meta_keys(self) -> list[str]:
        return [k for k in (self.cov or {}).get("keys", []) if k.startswith("meta:")]

    # ------------------------------------------------------------------ reading
    def eem_index(self, data) -> tuple[np.ndarray, np.ndarray]:
        m = self.tree["modes"][self.scorer.mode("fluorescence")]
        c = np.asarray(m["coords"], float)
        return _match(data.em, c[:, 0], "fluorescence (emission)"), _match(data.ex, c[:, 1], "fluorescence (excitation)")

    def read(self, data, min_coverage: float = 0.0) -> tuple[list, np.ndarray, np.ndarray, list]:
        n = data.n
        Ys, present = [], np.zeros((n, self.scorer.D), bool)
        cover = np.zeros(n)
        why: list[list[str]] = [[] for _ in range(n)]
        for d, name in enumerate(self.names):
            m = self.tree["modes"][d]
            M = np.asarray(m["coords"]).shape[0]
            Y = np.full((M, n), np.nan)
            if name == "fluorescence" and data.X is not None:
                X = np.asarray(data.X, float)
                if X.ndim != 3:
                    raise FrozenError("The fluorescence of the samples is not a set of EEMs.")
                ie, ix = self.eem_index(data)
                Y = X[:, ie, ix].T
                Y = np.where(np.isfinite(Y), Y, np.nan)
                cover = np.isfinite(Y).mean(axis=0)
                low = (cover > 0) & (cover < min_coverage - 1e-12)
                for i in np.flatnonzero(low):
                    why[i].append(f"Only {100 * cover[i]:.0f} % of the EEM points of the model were measured (at least {100 * min_coverage:.0f} % are needed): its EEM was left out.")
                Y[:, low] = np.nan
            elif name == "absorbance" and data.A is not None and data.abs_wl is not None:
                A = np.asarray(data.A, float)
                A = np.where(np.isfinite(A), A, np.nan)
                ife = self.tree.get("ife")
                wl = np.asarray(data.abs_wl, float)
                if ife:
                    from fluoviz.core.corrections import absorbance_at
                    A = np.array([absorbance_at(wl, row, wl, ife) if np.isfinite(row).sum() >= 2 else row for row in A], float).reshape(A.shape)
                idx = _match(wl, np.asarray(m["coords"], float)[:, 0], "absorbance")
                Y = A[:, idx].T
                few = np.isfinite(Y).sum(axis=0) < 3
                Y[:, few] = np.nan
            present[:, d] = np.isfinite(Y).any(axis=0)
            Ys.append(Y)
        return Ys, present, cover, why

    def design(self, data, values: dict | None = None) -> tuple[np.ndarray | None, list]:
        """The standardised covariates of the samples ``(n, L)`` (NaN rows = unknown) and per sample the reasons a covariate is unknown: from ``values`` ``{key: values}`` when
        given (the page knows every variable), else from the ``meta:`` columns of the samples (numbers, or the labels of a category; a level the model was not fitted with
        makes the covariates of the sample unknown)."""
        if self.cov is None:
            return None, [[] for _ in range(data.n)]
        n = data.n
        if values is None:
            values = {}
            for k in self.cov["keys"]:
                col = k[5:] if k.startswith("meta:") else None
                if col is not None and col in getattr(data.meta, "columns", []):
                    values[k] = list(data.meta[col].reindex(list(data.ids)))
        return self.scorer.design(values, n)

    # ------------------------------------------------------------------ everything about the samples
    def evaluate(self, data, min_coverage: float = 0.0, values: dict | None = None, full: bool = True) -> Evaluation:
        sc = self.scorer
        Ys, present, cover, why = self.read(data, min_coverage)
        n = data.n
        usable = present.any(axis=1)
        for i in np.flatnonzero(~usable):
            if not why[i]:
                why[i].append("The sample has none of the measurements the model reads (no EEM point and no absorbance spectrum on the model's grid).")
        X, cov_why = self.design(data, values)
        terms = sc.terms(Ys)
        r = sc.scores(terms, present, X)
        nv = FZ.n_values(Ys, present)
        per_value = np.where(usable, r["log_density"] / np.maximum(nv, 1), np.nan)
        ev = Evaluation(n, usable, why, Ys, present, cover, r["known"], r["mean"], r["lower"], r["upper"], r["sd"], r["cond"], r["log_density"], per_value)
        ev.cov_why = cov_why
        ev.log_scores, ev.log_sd = r.get("log_mean"), r.get("log_sd")
        if not full:
            return ev
        for d, name in enumerate(self.names):
            ev.misfit[name] = sc.misfit(d, Ys[d], r["cond"])
        a, f = sc.mode("absorbance"), sc.mode("fluorescence")
        if a is not None and f is not None:
            src = present.copy()
            src[:, a] = False
            pr = sc.predict(a, terms, src, X)
            ev.abs_pred = pr
            ev.abs_surprise, ev.abs_outside = FZ.surprise(Ys[a], pr)
        typ = sc.reference.get("typical") or {}
        ev.limits = [typ.get(FZ.pattern_key(self.names, present[i])) if usable[i] else None for i in range(n)]
        ev.typical = FZ.judge_typical(per_value, ev.limits)
        return ev

    # ------------------------------------------------------------------ pictures of one sample on the grid of the data
    def eem_image(self, data, values: np.ndarray) -> np.ndarray:
        """Values at the EEM points of the model ``(M,)`` -> an image on the grid of the data ``(n_em, n_ex)``: every pixel of the data takes the value of the model point whose cell
        it lies in (the model takes points about ``em_step`` x ``ex_step`` nm apart); NaN outside the points of the model."""
        m = self.tree["modes"][self.scorer.mode("fluorescence")]
        ke, kx = [np.asarray(a, float) for a in m["axes"]]
        index = np.asarray(m["index"], int)
        pid = np.full((ke.size, kx.size), -1)
        pid[index[:, 0], index[:, 1]] = np.arange(index.shape[0])
        em, ex = np.asarray(data.em, float), np.asarray(data.ex, float)

        def near(axis, kept):
            if kept.size == 1:
                return np.zeros(axis.size, int), np.ones(axis.size, bool)
            j = np.abs(axis[:, None] - kept[None, :]).argmin(axis=1)
            half = 0.5 * float(np.median(np.diff(kept)))
            return j, np.abs(axis - kept[j]) <= half + 1e-9
        je, oke = near(em, ke)
        jx, okx = near(ex, kx)
        P = pid[je[:, None], jx[None, :]]
        ok = oke[:, None] & okx[None, :] & (P >= 0)
        vals = np.asarray(values, float)
        out = np.where(ok, vals[np.clip(P, 0, None)], np.nan)
        mask = (data.recipe or {}).get("mask") if isinstance(data.recipe, dict) else None
        if mask is not None and np.asarray(mask).shape == out.shape:
            out[np.asarray(mask, bool)] = np.nan
        return out

"""From FluoViz's functional variables to the modes of the models (SPEC section 2).  numpy only (the vendored packages; no FluoViz import, so it is tested on its own).

* **The grid.** The EEM is taken at grid points about ``em_step`` x ``ex_step`` nm apart (the points of the instrument's grid nearest to that spacing; never averaged: an average
  of k pixels has a k times smaller noise variance and the measurement-error model, made for single pixels, would no longer hold).  The absorbance likewise every ``abs_step`` nm in
  its range (default: the excitation range, where BFP links it to the excitation spectra).
* **The scale.** The models work on the raw, non-negative scale (no centring: a class is a non-negative surface); each mode is divided by one number, the root mean square of its
  data (``FunctionalData.rescale``), which the measurement-error priors know (the floor of the absorbance is in absorbance units).
* **The basis.** A Gaussian-process (squared-exponential) eigenbasis with the quadrature weights of the grid, anisotropic on the EEM (one length-scale per axis: the coordinates are
  divided by them), as many functions as keep ``energy`` of the prior variance, at most ``max_basis``.  Whether it resolves the data down to the noise is checked
  (``mblfplus.basis_adequacy``): a basis smoother than the narrowest band makes the residual look like proportional noise and inflates it.
* **Covariates.** Numbers, centred and divided by their standard deviation (kept, so that effects are given back per unit and between two values of the covariate).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import vendor  # noqa: F401  (puts the vendored packages on sys.path)
from .spec import MAX_PIXELS, SpecError
import mblfplus as mp


def pick_axis(axis: np.ndarray, step: float) -> np.ndarray:
    """Indices of the points of a sorted axis kept for a spacing of about ``step``: the first point, then every point at least ``step`` (less half the grid's own spacing) after the
    last one kept."""
    axis = np.asarray(axis, float)
    if axis.size <= 1:
        return np.arange(axis.size)
    own = float(np.median(np.diff(axis)))
    keep = [0]
    for i in range(1, axis.size):
        if axis[i] - axis[keep[-1]] >= step - 0.5 * own - 1e-9:
            keep.append(i)
    return np.asarray(keep, int)


@dataclass
class ModeInfo:
    """What the page and the summaries need of a mode besides the ``FunctionalData``: the axes kept and where each point sits on them."""
    name: str                          # fluorescence | absorbance
    axes: list                         # [em, ex] (kept wavelengths, nm) | [wl]
    index: np.ndarray                  # (M, d) the position of every point on the kept axes
    units: str
    lengthscales: list
    n_basis: int
    captured: float
    at_cap: bool

    def embed(self, values: np.ndarray) -> np.ndarray:
        """Values at the points ``(..., M)`` -> the kept grid ``(..., n_em, n_ex)`` (NaN where there is no point) | ``(..., n_wl)``."""
        values = np.asarray(values, float)
        shape = tuple(len(a) for a in self.axes)
        out = np.full(values.shape[:-1] + shape, np.nan)
        if len(shape) == 2:
            out[..., self.index[:, 0], self.index[:, 1]] = values
        else:
            out[..., self.index[:, 0]] = values
        return out

    def public(self) -> dict:
        return {"name": self.name, "axes": [np.asarray(a, float).tolist() for a in self.axes], "units": self.units, "lengthscales": self.lengthscales,
                "n_basis": self.n_basis, "captured": self.captured, "at_cap": self.at_cap, "n_points": int(self.index.shape[0])}


@dataclass
class Covariates:
    keys: list
    labels: list
    raw: np.ndarray                    # (N, L) in their own units
    mean: np.ndarray
    sd: np.ndarray

    @property
    def X(self) -> np.ndarray:
        return (self.raw - self.mean) / self.sd

    def public(self) -> dict:
        q = np.nanpercentile(self.raw, [10, 50, 90], axis=0) if self.raw.size else np.zeros((3, 0))
        return {"keys": self.keys, "labels": self.labels, "mean": self.mean.tolist(), "sd": self.sd.tolist(), "p10": q[0].tolist(), "p50": q[1].tolist(), "p90": q[2].tolist(),
                "min": np.nanmin(self.raw, axis=0).tolist(), "max": np.nanmax(self.raw, axis=0).tolist()}


@dataclass
class Prepared:
    ids: list
    modes: list                        # mp.FunctionalData with bases, rescaled
    info: list                         # ModeInfo per mode
    cov: Covariates | None
    notes: list = field(default_factory=list)
    dropped: list = field(default_factory=list)          # [(sample id, why)]
    adequacy: list = field(default_factory=list)

    @property
    def N(self) -> int:
        return len(self.ids)

    def public(self) -> dict:
        return {"n_samples": self.N, "ids": list(self.ids), "modes": [i.public() for i in self.info], "scales": [float(m.scale) for m in self.modes],
                "covariates": None if self.cov is None else self.cov.public(), "notes": list(self.notes), "dropped": [list(d) for d in self.dropped],
                "adequacy": self.adequacy}


def _basis(coords: np.ndarray, weights: np.ndarray, lengthscales, energy: float, max_basis: int):
    scaled = coords / np.asarray(lengthscales, float)[None, :]
    b = mp.GPBasis("squared_exponential", n_basis=int(max_basis), energy=float(energy), weights=weights, lengthscale=1.0).fit(scaled)
    return b.evaluate(scaled), b


def eem_mode(Y: np.ndarray, em: np.ndarray, ex: np.ndarray, gi: tuple, units: str, grid: dict, basis: dict) -> tuple[mp.FunctionalData, ModeInfo, np.ndarray]:
    """The EEM mode from the values at the observed pixels ``Y`` ``(N, m)`` of a domain with axes ``em``, ``ex`` and grid indices ``gi`` of its pixels.  Returns the data, its
    description and the samples that have at least 20 % of the points."""
    ke, kx = pick_axis(em, grid["em_step"]), pick_axis(ex, grid["ex_step"])
    pe, px = {int(i): k for k, i in enumerate(ke)}, {int(i): k for k, i in enumerate(kx)}
    sel = np.flatnonzero(np.isin(gi[0], ke) & np.isin(gi[1], kx))
    if sel.size > MAX_PIXELS:
        raise SpecError(f"With these spacings the EEM has {sel.size} points; the model takes at most {MAX_PIXELS}. Increase the spacing along the emission or the excitation.")
    if sel.size < 20:
        raise SpecError(f"With these spacings the EEM has only {sel.size} points: decrease the spacing.")
    index = np.column_stack([[pe[int(i)] for i in gi[0][sel]], [px[int(j)] for j in gi[1][sel]]])
    coords = np.column_stack([em[gi[0][sel]], ex[gi[1][sel]]])
    data = np.asarray(Y, float)[:, sel].T
    has = np.isfinite(data).mean(axis=0) >= 0.2
    m = mp.FunctionalData(coords, data)
    ls = [float(basis["em_lengthscale"]), float(basis["ex_lengthscale"])]
    B, b = _basis(coords, m.weights, ls, basis["energy"], basis["max_basis"])
    m.set_basis(B)
    info = ModeInfo("fluorescence", [em[ke], ex[kx]], index, units, ls, int(B.shape[1]), float(b.captured_energy),
                    bool(B.shape[1] >= int(basis["max_basis"]) and b.captured_energy < float(basis["energy"]) - 1e-9))
    return m, info, has


def abs_mode(A: np.ndarray, wl: np.ndarray, grid: dict, basis: dict, rng: list) -> tuple[mp.FunctionalData, ModeInfo, np.ndarray]:
    """The absorbance mode from the spectra ``A`` ``(N, n_wl)`` (NaN rows = no spectrum) at the wavelengths ``wl``, in the range ``rng``."""
    wl = np.asarray(wl, float)
    inside = np.flatnonzero((wl >= rng[0] - 1e-9) & (wl <= rng[1] + 1e-9))
    if inside.size < 5:
        raise SpecError(f"The absorbance spectra have {inside.size} wavelengths between {rng[0]:g} and {rng[1]:g} nm: widen the range of the absorbance.")
    k = inside[pick_axis(wl[inside], grid["abs_step"])]
    data = np.asarray(A, float)[:, k].T
    has = np.isfinite(data).sum(axis=0) >= 3
    m = mp.FunctionalData(wl[k][:, None], data)
    ls = [float(basis["abs_lengthscale"])]
    B, b = _basis(wl[k][:, None], m.weights, ls, basis["energy"], basis["max_basis_abs"])
    m.set_basis(B)
    info = ModeInfo("absorbance", [wl[k]], np.arange(k.size)[:, None], "absorbance", ls, int(B.shape[1]), float(b.captured_energy),
                    bool(B.shape[1] >= int(basis["max_basis_abs"]) and b.captured_energy < float(basis["energy"]) - 1e-9))
    return m, info, has


def covariates_from(values: dict, labels: dict, keys: list) -> tuple[Covariates, np.ndarray]:
    """``values`` ``{key: (N,) array}`` (numbers; NaN = missing) -> the covariates and the samples that have all of them."""
    cols = []
    for k in keys:
        v = values[k]
        if not isinstance(v, np.ndarray) or v.dtype.kind not in "fiu":
            raise SpecError(f"The covariate {labels.get(k, k)} is not a number: only numbers can be covariates (code a category as 0 / 1).")
        cols.append(np.asarray(v, float))
    raw = np.column_stack(cols) if cols else np.zeros((0, 0))
    ok = np.isfinite(raw).all(axis=1)
    if ok.sum() < 3:
        raise SpecError("Fewer than 3 samples have every covariate.")
    mean = raw[ok].mean(axis=0)
    sd = raw[ok].std(axis=0)
    flat = [labels.get(k, k) for k, s in zip(keys, sd) if not s > 0]
    if flat:
        raise SpecError(f"The covariate {flat[0]} has the same value in every sample: it cannot explain anything.")
    return Covariates(list(keys), [labels.get(k, k) for k in keys], raw, mean, sd), ok


def finish(ids: list, modes: list, infos: list, keep: np.ndarray, cov: Covariates | None, notes: list, dropped: list) -> Prepared:
    """Keep the samples ``keep``, rescale every mode, check the bases."""
    ids = [s for s, k in zip(ids, keep) if k]
    out = []
    for m in modes:
        sub = m.subset(np.flatnonzero(keep))
        sub.rescale()
        out.append(sub)
    if cov is not None:
        cov = Covariates(cov.keys, cov.labels, cov.raw[keep], cov.mean, cov.sd)
    prep = Prepared(ids, out, infos, cov, list(notes), list(dropped))
    for i in infos:
        if i.at_cap:
            prep.notes.append(f"The basis of the {i.name} reached its largest size ({i.n_basis} functions) and keeps {100 * i.captured:.2f} % of the prior variance: raise the largest "
                              "number of functions or the length-scales.")
    prep.adequacy = [dict(a, name=i.name) for a, i in zip(mp.basis_adequacy(out), infos)]
    return prep

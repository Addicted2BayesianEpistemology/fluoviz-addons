"""From FluoViz's functional variables to the modes of the models (SPEC section 2).  numpy only (the vendored packages; no FluoViz import, so it is tested on its own).

* **The points** (1.3.0, ``core/points.py``, ``eem_selection`` / ``abs_selection``).  All the data, or a share of them evenly spread or placed where the samples bend, on a
  product grid of the instrument's wavelengths; never averaged: an average of k pixels has a k times smaller noise variance and the measurement-error model, made for single
  pixels, would no longer hold.  A request of an earlier version (``steps``) takes the points about ``em_step`` x ``ex_step`` (``abs_step``) nm apart, as before.  The absorbance
  is taken in its range (default: the excitation range, where BFP links it to the excitation spectra).  The kernel is chosen on all the data in the ranges (``steps``: on the
  kept points, as before).
* **The scale.** The models work on the raw, non-negative scale (no centring: a class is a non-negative surface); each mode is divided by one number, the root mean square of its
  data (``FunctionalData.rescale``), which the measurement-error priors know (the floor of the absorbance is in absorbance units).
* **The basis.** A Gaussian-process (Karhunen-Loeve) eigenbasis with the quadrature weights of the grid, a separable kernel with one length-scale per axis on the EEM.
  Since 1.2.0 the kernel (squared exponential, Matern 5/2, Matern 3/2 or exponential) and its length-scales are chosen from the data by maximum marginal likelihood, every
  sample on the points it has, and the number of functions is the smallest that keeps ``energy`` = 1 - delta of the prior variance (the truncation rule of the MvtBLF paper),
  at most ``max_basis``; each choice can be given instead (``core/gpchoice.py``, which builds the bases with FluoViz's Functional PCA code).  Whether it resolves the data down to the noise is checked
  (``mblfplus.basis_adequacy``): a basis smoother than the narrowest band makes the residual look like proportional noise and inflates it.
  Or (``eem_basis = "tensor"``) the tensor-product basis of the same kernel: the eigenfunctions of the kernel along the emission and along the excitation, each on its whole kept
  axis (trapezoidal weights), multiplied in pairs, the pairs of largest prior variance first (on the full rectangle this is exactly the eigenbasis of the separable kernel),
  then rotated into the eigenbasis of that kernel on the points of the domain (``TensorBasis.on_domain``: below the scatter there are no points, and the raw products
  are neither orthogonal nor independent there, which made the sampler mix badly).  No matrix of the size of the grid is decomposed, so the grid may have up to
  ``MAX_PIXELS_TENSOR`` points.
* **Covariates.** Numbers, centred and divided by their standard deviation (kept, so that effects are given back per unit and between two values of the covariate).  A category
  becomes one column per level but one: 0 / 1 indicators against a reference level (``reference``), or sum-to-zero codes (``sum``: 1 for its level, -1 for the last level, 0
  otherwise), every column centred on its mean over the samples and not scaled, so that an effect on the log-scores is the log of the ratio between a level and the reference
  (or the average of the levels).  The coding of the columns (``columns``) is kept, so that new samples are coded the same way (``design_raw``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import vendor  # noqa: F401  (puts the vendored packages on sys.path)
from .spec import EEM_BASES, MAX_DESIGN, MAX_LEVELS, MAX_PIXELS, MAX_PIXELS_TENSOR, MIN_PER_LEVEL, SpecError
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
    needed: int = 0                    # the functions that would keep the share of the prior variance asked for (more than n_basis when the cap stopped the basis)
    basis_kind: str = "gp"             # gp | tensor (the EEM; the absorbance always has the GP basis)
    choice: dict = field(default_factory=dict)   # 1.2.0: what was chosen and how (``gpchoice.choose`` and ``gpchoice.truncation``); {} for a model of an older version
    spectrum: np.ndarray | None = None           # 1.2.0: the cumulative share of the prior variance of the eigenvalues (for the page; not saved with a fit)
    points: dict = field(default_factory=dict)   # 1.3.0: how the points were taken (``core/points.py``): method, asked, share, n_points, n_total, spacing, counts
    choice_data: tuple | None = None             # 1.3.0: the samples, axes and positions the kernel was chosen on (for the page; not saved with a fit)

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
                "n_basis": self.n_basis, "captured": self.captured, "at_cap": self.at_cap, "n_points": int(self.index.shape[0]),
                "needed": int(self.needed or self.n_basis), "basis": self.basis_kind,
                "choice": _plain(self.choice), "points": _plain(self.points)}


def _plain(v):
    """Numbers and lists of a choice as plain Python (the payload is JSON)."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    return v


@dataclass
class Covariates:
    """The covariates of the samples: ``keys`` and ``labels`` per variable, ``raw`` ``(N, L)`` the design columns before standardisation (numbers in their own units, the
    codes of the levels of a category), ``mean`` and ``sd`` per column, ``columns`` per column ``{key, label, kind: numeric | level, ...}`` and ``cats`` per category
    ``{coding, reference, levels, counts, omitted}``."""
    keys: list
    labels: list
    raw: np.ndarray                    # (N, L)
    mean: np.ndarray
    sd: np.ndarray
    columns: list = field(default_factory=list)
    cats: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.columns:
            self.columns = [{"key": k, "label": lab, "kind": "numeric"} for k, lab in zip(self.keys, self.labels)]

    @property
    def X(self) -> np.ndarray:
        return (self.raw - self.mean) / self.sd

    @property
    def L(self) -> int:
        return len(self.columns)

    def numeric_index(self, key: str) -> int:
        return next(j for j, c in enumerate(self.columns) if c["key"] == key and c["kind"] == "numeric")

    def public(self) -> dict:
        with np.errstate(all="ignore"):
            q = np.nanpercentile(self.raw, [10, 50, 90], axis=0) if self.raw.size else np.zeros((3, 0))
            lo = np.nanmin(self.raw, axis=0) if self.raw.size else np.zeros(0)
            hi = np.nanmax(self.raw, axis=0) if self.raw.size else np.zeros(0)
        cols = [dict(c, mean=float(m), sd=float(s)) for c, m, s in zip(self.columns, self.mean, self.sd)]
        return {"keys": list(self.keys), "labels": list(self.labels), "mean": np.asarray(self.mean, float).tolist(), "sd": np.asarray(self.sd, float).tolist(),
                "p10": q[0].tolist(), "p50": q[1].tolist(), "p90": q[2].tolist(), "min": lo.tolist(), "max": hi.tolist(), "columns": cols,
                "categories": {k: dict(v) for k, v in self.cats.items()}}


def columns_of(cov: dict) -> list:
    """The design columns of a public covariates dict (an older one, numbers only, has none: one numeric column per key)."""
    cols = cov.get("columns")
    if cols:
        return [dict(c) for c in cols]
    return [{"key": k, "label": lab, "kind": "numeric", "mean": float(m), "sd": float(s)}
            for k, lab, m, s in zip(cov["keys"], cov["labels"], cov["mean"], cov["sd"])]


def _label(u) -> str:
    """A category value as a level: '' when missing."""
    if u is None or (isinstance(u, float) and not np.isfinite(u)):
        return ""
    if isinstance(u, (float, np.floating)) and float(u).is_integer():
        return str(int(u))
    return str(u).strip()


def code_level(col: dict, lab: str) -> float:
    """The code of a category value in one design column: reference coding 1 for its level, 0 for another known level; sum coding 1 for its level, -1 for the omitted
    (last) level, 0 for another known level; NaN for a value that is not a known level."""
    if lab not in col["levels"]:
        return np.nan
    if col.get("coding") == "sum":
        return 1.0 if lab == col["level"] else -1.0 if lab == col["omitted"] else 0.0
    return 1.0 if lab == col["level"] else 0.0


def design_raw(columns: list, values: dict, n: int) -> tuple[np.ndarray, list]:
    """The design columns (before standardisation) of ``n`` samples from ``{key: values}`` (numbers, or the labels of a category; a key that is missing or None = not
    known), and per sample the reasons a covariate is unknown (``[]`` when every one is known).  A category value that is not one of the levels of the model makes the row
    unknown (NaN), with its reason."""
    raw = np.full((n, len(columns)), np.nan)
    why: list[list[str]] = [[] for _ in range(n)]
    done_cat: set = set()
    for j, c in enumerate(columns):
        v = values.get(c["key"])
        if v is None:
            if c["key"] not in done_cat:
                done_cat.add(c["key"])
                for i in range(n):
                    why[i].append(f"it has no {c['label'].split(' = ')[0]}")
            continue
        if c["kind"] == "numeric":
            x = np.full(n, np.nan)
            for i, u in enumerate(list(v)):
                try:
                    x[i] = float(u) if u is not None else np.nan
                except (TypeError, ValueError):
                    x[i] = np.nan
            raw[:, j] = x
            if c["key"] not in done_cat:
                done_cat.add(c["key"])
                for i in np.flatnonzero(~np.isfinite(x)):
                    why[i].append(f"its {c['label']} is missing")
        else:
            labs = [_label(u) for u in list(v)]
            raw[:, j] = [code_level(c, lab) for lab in labs]
            if c["key"] not in done_cat:
                done_cat.add(c["key"])
                name = c.get("variable") or c["key"]
                for i, lab in enumerate(labs):
                    if not lab:
                        why[i].append(f"its {name} is missing")
                    elif lab not in c["levels"]:
                        why[i].append(f"its {name} is '{lab}', a level the model was not fitted with (it knows {', '.join(c['levels'])})")
    return raw, why


def level_design(cov: dict, key: str, level: str | None) -> np.ndarray:
    """The standardised design ``(L,)`` of a sample of level ``level`` of the category ``key`` (None = the average of the levels: every code of the category 0, which is the
    baseline of the sum coding) whose other covariates are at their mean over the samples of the fit (0 after standardisation)."""
    cols = columns_of(cov)
    x = np.zeros(len(cols))
    found = False
    for j, c in enumerate(cols):
        if c["key"] != key or c["kind"] != "level":
            continue
        found = True
        if level is not None and level not in c["levels"]:
            raise SpecError(f"{c.get('variable') or key} has no level '{level}': its levels are {', '.join(c['levels'])}.")
        code = 0.0 if level is None else code_level(c, level)
        x[j] = (code - float(c["mean"])) / float(c["sd"])
    if not found:
        raise SpecError(f"{key} is not a category covariate of this model.")
    return x


def _levels(labs: list) -> list:
    """The levels of a category in a fixed order: numbers in numeric order, then text in alphabetical order."""
    def key(s):
        try:
            return (0, float(s), "")
        except ValueError:
            return (1, 0.0, s.lower())
    return sorted({s for s in labs if s}, key=key)


def covariates_from(values: dict, labels: dict, keys: list, categories: dict | None = None) -> tuple[Covariates, np.ndarray]:
    """``values`` ``{key: (N,) array of numbers (NaN = missing) | list of labels (None = missing)}`` -> the covariates and the samples that have all of them.  A key whose values
    are not numbers is a category: coded as ``categories[key]`` says (``coding``, ``reference``; default the reference coding against the first level)."""
    categories = categories or {}
    cols, raw_cols, cats = [], [], {}
    n = None
    for k in keys:
        v = values[k]
        lab = labels.get(k, k)
        numeric = isinstance(v, np.ndarray) and v.dtype.kind in "fiu" and k not in categories
        if numeric:
            x = np.asarray(v, float)
            n = x.size
            cols.append({"key": k, "label": lab, "kind": "numeric"})
            raw_cols.append(x)
            continue
        labs = [_label(u) for u in list(v)]
        n = len(labs)
        levels = _levels(labs)
        if len(levels) < 2:
            raise SpecError(f"The covariate {lab} has the same value in every sample: it cannot explain anything.")
        if len(levels) > MAX_LEVELS:
            raise SpecError(f"The covariate {lab} has {len(levels)} levels; a category may have at most {MAX_LEVELS} (each level is one more effect per class). "
                            "Group its levels in the metadata, or leave it out.")
        spec = categories.get(k) or {}
        coding = spec.get("coding") or "reference"
        ref = spec.get("reference")
        if coding == "reference":
            if ref is None:
                ref = levels[0]
            if ref not in levels:
                raise SpecError(f"The reference level '{ref}' of {lab} is not one of its levels ({', '.join(levels)}).")
            shown = [x for x in levels if x != ref]
            omitted = None
        else:
            ref, omitted = None, levels[-1]
            shown = levels[:-1]
        cats[k] = {"coding": coding, "reference": ref, "levels": levels, "omitted": omitted, "label": lab}
        for lev in shown:
            c = {"key": k, "label": f"{lab} = {lev}", "variable": lab, "kind": "level", "level": lev, "levels": levels, "coding": coding, "reference": ref, "omitted": omitted}
            cols.append(c)
            raw_cols.append(np.array([code_level(c, s) for s in labs], float))
    if len(cols) > MAX_DESIGN:
        raise SpecError(f"These covariates make {len(cols)} columns (a category makes one per level but one); at most {MAX_DESIGN} are allowed. Choose fewer covariates or "
                        "categories with fewer levels.")
    raw = np.column_stack(raw_cols) if raw_cols else np.zeros((n or 0, 0))
    ok = np.isfinite(raw).all(axis=1)
    if ok.sum() < 3:
        raise SpecError("Fewer than 3 samples have every covariate.")
    mean = raw[ok].mean(axis=0)
    sd = np.array([raw[ok, j].std() if c["kind"] == "numeric" else 1.0 for j, c in enumerate(cols)])
    flat = [c["label"] for c, s in zip(cols, sd) if c["kind"] == "numeric" and not s > 0]
    if flat:
        raise SpecError(f"The covariate {flat[0]} has the same value in every sample: it cannot explain anything.")
    return Covariates(list(keys), [labels.get(k, k) for k in keys], raw, mean, sd, cols, cats), ok


def check_levels(cov: Covariates) -> None:
    """Every level of every category needs ``MIN_PER_LEVEL`` samples among the samples of the fit (counted here, after every sample that lacks something was left out)."""
    for k, c in cov.cats.items():
        js = [j for j, col in enumerate(cov.columns) if col["key"] == k]
        codes = cov.raw[:, js]
        counts = []
        for lev in c["levels"]:
            target = np.array([code_level(cov.columns[j], lev) for j in js])
            counts.append(int(np.all(np.isclose(codes, target[None, :]), axis=1).sum()))
        c["counts"] = counts
        few = [(lev, m) for lev, m in zip(c["levels"], counts) if m < MIN_PER_LEVEL]
        if few:
            lev, m = few[0]
            raise SpecError(f"The level '{lev}' of {c['label']} has {m} sample{'s' if m != 1 else ''} among the samples of the fit; every level needs at least "
                            f"{MIN_PER_LEVEL}. Group it with another level in the metadata, or leave the covariate out.")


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

    def lacking(self) -> list:
        """The samples that have no value of a mode (``partial`` fits: the samples without an absorbance spectrum), ``[(id, mode name)]``."""
        out = []
        for m, i in zip(self.modes, self.info):
            none = ~np.isfinite(np.asarray(m.data, float)).any(axis=0)
            out += [(s, i.name) for s, z in zip(self.ids, none) if z]
        return out

    def public(self) -> dict:
        return {"n_samples": self.N, "ids": list(self.ids), "lacking": [list(x) for x in self.lacking()], "modes": [i.public() for i in self.info], "scales": [float(m.scale) for m in self.modes],
                "covariates": None if self.cov is None else self.cov.public(), "notes": list(self.notes), "dropped": [list(d) for d in self.dropped],
                "adequacy": self.adequacy}


def _basis_choice(Y, axes, index, basis: dict, mode: str, noise: tuple | None = None) -> dict:
    """The kernel and its length-scales of a mode (``gpchoice.choose``) from the request's ``basis`` (``mode``: ``eem`` | ``abs``); ``noise`` = the absolute floor and the cv
    of the measurement error (1.4.0: the latent scale carries it to the log scale)."""
    from . import gpchoice as G
    if mode == "eem":
        kernel, how, given = basis.get("kernel", "auto"), basis.get("lengths", "auto"), [float(basis["em_lengthscale"]), float(basis["ex_lengthscale"])]
    else:
        kernel, how, given = basis.get("abs_kernel", "auto"), basis.get("abs_lengths", "auto"), [float(basis["abs_lengthscale"])]
    return G.choose(Y, axes, index, kernel=kernel, lengths=given if how == "given" else None, default_lengths=given, scale=basis.get("scale", "data"), noise=noise)


class TensorBasis:
    """The tensor-product basis of a separable squared-exponential kernel on the kept axes of the EEM (see the module text).

    On the full rectangle the products of the eigenfunctions of the two axes are the eigenfunctions of the kernel (``pairs``, ``pool_eigenvalues``).  The EEM has no points
    below the scatter lines, and restricted to the points of the domain those products are neither orthogonal nor independent (several live mostly where there is no
    point), which slows the sampler badly.  ``on_domain`` therefore takes a pool of the leading products at the points, ``F`` ``(M, q)`` with ``F F'`` close to the kernel
    on the points, and rotates it into the eigenbasis of that kernel with the quadrature weights ``w`` of the points: ``W^1/2 F = U s V'``, the basis is ``F V`` (functions
    times the square roots of their eigenvalues ``s^2``, like the GP basis), ordered by ``s^2``, as many as keep ``energy``, at most ``max_basis``.  Nothing of size M x M is
    formed (the cost is M q^2); ``eigenvalues``, ``n_basis`` and ``captured_energy`` are those of the domain after ``on_domain``."""

    POOL = 400

    def __init__(self, em: np.ndarray, ex: np.ndarray, lengthscales, energy: float, max_basis: int, eigen_tol: float = 1e-10, kernel: str = "se",
                 n_basis: int | None = None):
        from . import gpchoice as G
        self.eigen_tol, self.energy, self.max_basis, self.kernel, self.n_requested = eigen_tol, float(energy), int(max_basis), kernel, n_basis
        fe = G.axis_functions(np.asarray(em, float), kernel, float(lengthscales[0]))
        fx = G.axis_functions(np.asarray(ex, float), kernel, float(lengthscales[1]))
        (le, self.phi_em), (lx, self.phi_ex) = fe, fx
        prod = np.outer(le, lx)
        order = np.argsort(prod.ravel(), kind="stable")[::-1]
        ev = prod.ravel()[order]
        usable = int(np.sum(ev > eigen_tol * ev[0]))
        near_all = int(np.searchsorted(np.cumsum(ev) / ev.sum(), 1.0 - 1e-6) + 1)
        q = int(min(usable, max(near_all, 3 * self.max_basis, int(n_basis or 0)), self.POOL))
        self.pool_eigenvalues = ev[:q]
        self.pairs = np.column_stack(np.unravel_index(order[:q], prod.shape)).astype(int)
        self._set(ev, float(ev.sum()))                                                 # the rectangle, until on_domain

    def _set(self, ev: np.ndarray, total: float) -> None:
        """The truncation (``gpchoice.truncation``) of the eigenvalues ``ev`` against the ``total`` prior variance (the trace of the kernel with the weights)."""
        from . import gpchoice as G
        ev = np.asarray(ev, float)
        self.eigenvalues = ev[ev > self.eigen_tol * ev[0]] if ev.size and ev[0] > 0 else ev[:1]
        self.truncation = G.truncation(self.eigenvalues, total, self.energy, self.max_basis, self.n_requested)
        self.spectrum = np.cumsum(self.eigenvalues) / float(total)
        self.n_basis = int(self.truncation["n"])
        self.captured_energy = float(self.truncation["captured"])

    def pool(self, index: np.ndarray) -> np.ndarray:
        """The products of the pool at the points ``index`` ``(M, 2)`` (positions on the kept emission and excitation axes), ``(M, q)``."""
        index = np.asarray(index, int)
        return self.phi_em[index[:, 0]][:, self.pairs[:, 0]] * self.phi_ex[index[:, 1]][:, self.pairs[:, 1]]

    def on_domain(self, index: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """The basis on the points of the domain ``(M, n_basis)`` (see the class text)."""
        F = self.pool(index)
        w = np.sqrt(np.maximum(np.asarray(weights, float).reshape(-1), 0.0))
        _, sv, Vt = np.linalg.svd(w[:, None] * F, full_matrices=False)
        self._set(np.maximum(sv, 0.0) ** 2, float(np.sum(w ** 2)))                    # the trace of W^1/2 K W^1/2 is sum w k(0) (the kernels have unit variance)
        full = F @ Vt.T
        self.reference = full[:, : int(np.sum(sv > self.eigen_tol * sv[0]))] if sv.size and sv[0] > 0 else full   # every function of the pool (1.4.0: the check of the shapes)
        return full[:, : self.n_basis]

    def evaluate(self, index: np.ndarray) -> np.ndarray:
        """The products of the rectangle at the points ``index`` (the leading ``n_basis`` of the pool; before ``on_domain``)."""
        return self.pool(index)[:, : self.n_basis]


def axis_within(axis: np.ndarray, rng, step: float) -> np.ndarray:
    """Indices of the points of a sorted axis inside ``rng`` (``[lo, hi]`` nm; None = the whole axis), about ``step`` nm apart (``pick_axis``)."""
    axis = np.asarray(axis, float)
    inside = np.arange(axis.size) if rng is None else np.flatnonzero((axis >= float(rng[0]) - 1e-9) & (axis <= float(rng[1]) + 1e-9))
    return inside[pick_axis(axis[inside], step)] if inside.size else inside


def kept_axes(em: np.ndarray, ex: np.ndarray, grid: dict, em_range=None, ex_range=None) -> tuple[np.ndarray, np.ndarray]:
    """The positions on the emission and excitation axes of the project kept by the grid and the ranges of the request (a range that keeps fewer than 2
    wavelengths is refused in words; the whole axis is left to the checks of ``eem_mode``)."""
    ke, kx = axis_within(em, em_range, grid["em_step"]), axis_within(ex, ex_range, grid["ex_step"])
    if em_range is not None and ke.size < 2:
        raise SpecError(f"The emission range {em_range[0]:g} to {em_range[1]:g} nm keeps fewer than 2 wavelengths of the EEMs: widen it.")
    if ex_range is not None and kx.size < 2:
        raise SpecError(f"The excitation range {ex_range[0]:g} to {ex_range[1]:g} nm keeps fewer than 2 wavelengths of the EEMs: widen it.")
    return ke, kx


def _too_many(n: int, limit: int, kind: str, how: str) -> str:
    """Why an EEM of ``n`` points cannot have the basis ``kind`` (``how`` says how the points were taken), and what to do."""
    more = (f", or choose the tensor-product basis in step 3, which takes up to {MAX_PIXELS_TENSOR} points" if kind == "gp" and n <= MAX_PIXELS_TENSOR else "")
    fix = "Increase the spacing along the emission or the excitation" if how == "steps" else "Keep a smaller share of the points"
    return f"{'With these spacings' if how == 'steps' else 'With these settings'} the EEM has {n} points; the model takes at most {limit} with this basis. {fix}, or narrow the ranges{more}."


def eem_selection(Y: np.ndarray, em: np.ndarray, ex: np.ndarray, gi: tuple, grid: dict, em_range, ex_range, points: dict | None, noise: tuple) -> dict:
    """The emission and excitation wavelengths the model takes (``core/points.py``, or the spacings of ``grid`` for ``steps`` / None), shared by ``eem_mode`` and the
    Domain step: ``{ke, kx, ie, ix (the positions in the ranges), legacy, how (ModeInfo.points), pick (the bends and densities of the adaptive placement, or None)}``."""
    from . import points as PT
    legacy = points is None or points["eem"] == "steps"
    ie, ix = PT.in_range(em, em_range), PT.in_range(ex, ex_range)
    if legacy:
        ke, kx = kept_axes(em, ex, grid, em_range, ex_range)
        n_total = int((np.isin(gi[0], ie) & np.isin(gi[1], ix)).sum())
        n = int((np.isin(gi[0], ke) & np.isin(gi[1], kx)).sum())
        how = {"method": "steps", "asked": "steps", "steps": [float(grid["em_step"]), float(grid["ex_step"])], "n_points": n, "n_total": n_total,
               "share": n / n_total if n_total else 0.0, "spacing": [PT.spacing(em[ke]), PT.spacing(ex[kx])], "counts": [int(ke.size), int(kx.size)]}
        return {"ke": ke, "kx": kx, "ie": ie, "ix": ix, "legacy": True, "how": how, "pick": None}
    if em_range is not None and ie.size < 2:
        raise SpecError(f"The emission range {em_range[0]:g} to {em_range[1]:g} nm keeps fewer than 2 wavelengths of the EEMs: widen it.")
    if ex_range is not None and ix.size < 2:
        raise SpecError(f"The excitation range {ex_range[0]:g} to {ex_range[1]:g} nm keeps fewer than 2 wavelengths of the EEMs: widen it.")
    Yf = np.asarray(Y, float)
    with np.errstate(all="ignore"):
        pos = Yf[np.isfinite(Yf) & (Yf > 0)]
    floor = noise[0] * (float(np.median(pos)) if pos.size else 1.0)
    pick = PT.select_eem(Yf, em, ex, gi, ie, ix, points["eem"], points["eem_share"], floor, noise[1], noise[2] if len(noise) > 2 else None)
    how = {k: pick[k] for k in ("method", "asked", "n_points", "n_total", "share", "spacing", "counts")}
    return {"ke": pick["ke"], "kx": pick["kx"], "ie": ie, "ix": ix, "legacy": False, "how": how, "pick": pick}


def abs_selection(A: np.ndarray, wl: np.ndarray, grid: dict, rng: list, points: dict | None, noise: tuple) -> dict:
    """The absorbance wavelengths the model takes (as ``eem_selection``): ``{k, inside, legacy, how, pick}``; a range of fewer than 5 wavelengths is refused in words."""
    from . import points as PT
    wl = np.asarray(wl, float)
    inside = np.flatnonzero((wl >= rng[0] - 1e-9) & (wl <= rng[1] + 1e-9))
    if inside.size < 5:
        raise SpecError(f"The absorbance spectra have {inside.size} wavelengths between {rng[0]:g} and {rng[1]:g} nm: widen the range of the absorbance.")
    if points is None or points["abs"] == "steps":
        k = inside[pick_axis(wl[inside], grid["abs_step"])]
        how = {"method": "steps", "asked": "steps", "steps": [float(grid["abs_step"])], "n_points": int(k.size), "n_total": int(inside.size),
               "share": k.size / inside.size, "spacing": [PT.spacing(wl[k])], "counts": [int(k.size)]}
        return {"k": k, "inside": inside, "legacy": True, "how": how, "pick": None}
    pick = PT.select_abs(A, wl, inside, points["abs"], points["abs_share"], noise[0], noise[1], noise[2] if len(noise) > 2 else None)
    how = {"method": pick["method"], "asked": pick["asked"], "n_points": pick["n_points"], "n_total": pick["n_total"], "share": pick["share"],
           "spacing": [pick["spacing"]], "counts": [pick["n_points"]]}
    return {"k": pick["k"], "inside": inside, "legacy": False, "how": how, "pick": pick}


def eem_mode(Y: np.ndarray, em: np.ndarray, ex: np.ndarray, gi: tuple, units: str, grid: dict, basis: dict, kind: str = "gp", em_range=None, ex_range=None,
             points: dict | None = None, noise: tuple = (0.02, 0.03, 0.6), amp: float = 2.0) -> tuple[mp.FunctionalData, ModeInfo, np.ndarray]:
    """The EEM mode from the values at the observed pixels ``Y`` ``(N, m)`` of a domain with axes ``em``, ``ex`` and grid indices ``gi`` of its pixels.  Returns the data, its
    description and the samples that have at least 20 % of the points.  ``kind``: the basis (``gp`` | ``tensor``); ``em_range``, ``ex_range``: the part of the axes kept
    (``[lo, hi]`` nm, None = the whole axis); ``points``: how the points are taken (``Config.points``; None or ``steps`` = the spacings of ``grid``, as before 1.3.0);
    ``noise``: the floor (a share of the median signal) and the cv the adaptive placement weighs the bends by."""
    from . import gpchoice as G
    if kind not in EEM_BASES:
        raise SpecError(f"The basis of the EEM must be one of: {', '.join(EEM_BASES)}.")
    em, ex = np.asarray(em, float), np.asarray(ex, float)
    sel_ = eem_selection(Y, em, ex, gi, grid, em_range, ex_range, points, noise)
    ke, kx, ie, ix, legacy = sel_["ke"], sel_["kx"], sel_["ie"], sel_["ix"], sel_["legacy"]
    pe, px = {int(i): k for k, i in enumerate(ke)}, {int(i): k for k, i in enumerate(kx)}
    sel = np.flatnonzero(np.isin(gi[0], ke) & np.isin(gi[1], kx))
    limit = MAX_PIXELS_TENSOR if kind == "tensor" else MAX_PIXELS
    if sel.size > limit:
        raise SpecError(_too_many(int(sel.size), limit, kind, "steps" if legacy else "points"))
    if sel.size < 20:
        raise SpecError(f"With {'these spacings' if legacy else 'these settings'} the EEM has only {sel.size} points: "
                        f"{'decrease the spacing' if legacy else 'keep a larger share of the points'}.")
    index = np.column_stack([[pe[int(i)] for i in gi[0][sel]], [px[int(j)] for j in gi[1][sel]]]).astype(int)
    coords = np.column_stack([em[gi[0][sel]], ex[gi[1][sel]]])
    data = np.asarray(Y, float)[:, sel].T
    has = np.isfinite(data).mean(axis=0) >= 0.2
    m = mp.FunctionalData(coords, data)
    # the kernel: on the points kept (before 1.3.0), or on all the data in the ranges (the placement decides where the model looks, not what the data are like)
    if legacy:
        c_axes, c_index, c_data = [em[ke], ex[kx]], index, data.T
    else:
        qe, qx = {int(i): k for k, i in enumerate(ie)}, {int(i): k for k, i in enumerate(ix)}
        allp = np.flatnonzero(np.isin(gi[0], ie) & np.isin(gi[1], ix))
        c_axes = [em[ie], ex[ix]]
        c_index = np.column_stack([[qe[int(i)] for i in gi[0][allp]], [qx[int(j)] for j in gi[1][allp]]]).astype(int)
        c_data = np.asarray(Y, float)[:, allp]
    sharp = float(noise[2]) if len(noise) > 2 and noise[2] is not None else 0.6
    with np.errstate(all="ignore"):
        kept_ = np.abs(data[:, has][np.isfinite(data[:, has])]) if has.any() else np.zeros(0)
    floor_fit = float(noise[0]) * (float(np.median(kept_)) if kept_.size else 1.0)  # the floor as the package sets it (a share of the median |value| of the points)
    with np.errstate(all="ignore"):
        all_ = np.abs(c_data[has][np.isfinite(c_data[has])])
    floor_all = float(noise[0]) * (float(np.median(all_)) if all_.size else 1.0)    # the same on all the data in the ranges: the kernel does not depend on the points kept
    ch = _basis_choice(c_data[has], c_axes, c_index, basis, "eem", (floor_all, float(noise[1]), sharp))
    lat = ch.get("scale") == "latent" and basis.get("n_basis") is None             # 1.4.0: enough functions to resolve the samples too (``gpchoice.resolve_count``)
    ls, kern = ch["lengths"], ch["kernel"]
    if kind == "tensor":
        b = TensorBasis(em[ke], ex[kx], ls, basis["energy"], basis["max_basis"], kernel=kern, n_basis=basis.get("n_basis"))
        B = b.on_domain(index, m.weights)
        tr, spec, ref = dict(b.truncation), b.spectrum, b.reference
        if lat:
            res = G.resolve_count(data.T[has], ref, (floor_fit, float(noise[1]), sharp), int(tr["n"]), int(G.MAX_CHECK))
            B2, tr = G.raise_count(ref, spec, tr, res, int(basis["max_basis"]))
            if B2 is not None:
                b = TensorBasis(em[ke], ex[kx], ls, basis["energy"], basis["max_basis"], kernel=kern, n_basis=int(tr["n"]))
                B = b.on_domain(index, m.weights)
    else:
        B, tr = G.kl_points([em[ke], ex[kx]], index, m.weights, kern, ls, basis["energy"], int(basis["max_basis"]), basis.get("n_basis"))
        spec, ref = tr.pop("spectrum"), tr.pop("reference")
        if lat:
            res = G.resolve_count(data.T[has], ref, (floor_fit, float(noise[1]), sharp), int(tr["n"]), int(G.MAX_CHECK))
            B2, tr = G.raise_count(ref, spec, tr, res, int(basis["max_basis"]))
            B = B if B2 is None else B2
    m.set_basis(B)
    how = sel_["how"]
    info = ModeInfo("fluorescence", [em[ke], ex[kx]], index, units, [float(x) for x in ls], int(B.shape[1]), float(tr["captured"]), tr["source"] == "cap",
                    int(tr["needed"]), kind, dict(ch, truncation=tr, noise=G.noise_check(ch, tr, amp)), spec, how, (c_data[has], c_axes, c_index))
    return m, info, has


def abs_mode(A: np.ndarray, wl: np.ndarray, grid: dict, basis: dict, rng: list, points: dict | None = None, noise: tuple = (0.00029, 0.0035, 2.0), amp: float = 2.0
             ) -> tuple[mp.FunctionalData, ModeInfo, np.ndarray]:
    """The absorbance mode from the spectra ``A`` ``(N, n_wl)`` (NaN rows = no spectrum) at the wavelengths ``wl``, in the range ``rng``; ``points`` and ``noise`` as for
    ``eem_mode`` (the floor in absorbance units)."""
    from . import gpchoice as G
    wl = np.asarray(wl, float)
    sel_ = abs_selection(A, wl, grid, rng, points, noise)
    k, inside, legacy = sel_["k"], sel_["inside"], sel_["legacy"]
    data = np.asarray(A, float)[:, k].T
    has = np.isfinite(data).sum(axis=0) >= 3
    m = mp.FunctionalData(wl[k][:, None], data)
    index = np.arange(k.size)[:, None]
    if legacy:
        c_axes, c_index, c_data = [wl[k]], index, data.T
    else:
        c_axes, c_index, c_data = [wl[inside]], np.arange(inside.size)[:, None], np.asarray(A, float)[:, inside]
    ch = _basis_choice(c_data[has], c_axes, c_index, basis, "abs", (float(noise[0]), float(noise[1]), float(noise[2]) if len(noise) > 2 and noise[2] is not None else 2.0))
    ls = [float(x) for x in ch["lengths"]]
    B, tr = G.kl_points([wl[k]], index, m.weights, ch["kernel"], ls, basis.get("energy_abs", basis["energy"]), int(basis["max_basis_abs"]), basis.get("n_basis_abs"))
    spec, ref = tr.pop("spectrum"), tr.pop("reference")
    if ch.get("scale") == "latent" and basis.get("n_basis_abs") is None:          # 1.4.0: enough functions to resolve the samples too
        res = G.resolve_count(data.T[has], ref, (float(noise[0]), float(noise[1]), float(noise[2]) if len(noise) > 2 and noise[2] is not None else 2.0), int(tr["n"]), int(G.MAX_CHECK))
        B2, tr = G.raise_count(ref, spec, tr, res, int(basis["max_basis_abs"]))
        B = B if B2 is None else B2
    m.set_basis(B)
    how = sel_["how"]
    info = ModeInfo("absorbance", [wl[k]], index, "absorbance", ls, int(B.shape[1]), float(tr["captured"]), tr["source"] == "cap", int(tr["needed"]), "gp",
                    dict(ch, truncation=tr, noise=G.noise_check(ch, tr, amp)), spec, how, (c_data[has], c_axes, c_index))
    return m, info, has


def finish(ids: list, modes: list, infos: list, keep: np.ndarray, cov: Covariates | None, notes: list, dropped: list, noise_priors: list | None = None) -> Prepared:
    """Keep the samples ``keep``, rescale every mode, check the bases (against the noise the priors expect: ``noise_priors`` one entry per mode, as the package takes them)."""
    ids = [s for s, k in zip(ids, keep) if k]
    out = []
    for m in modes:
        sub = m.subset(np.flatnonzero(keep))
        sub.rescale()
        out.append(sub)
    if cov is not None:
        cov = Covariates(cov.keys, cov.labels, cov.raw[keep], cov.mean, cov.sd, [dict(c) for c in cov.columns], {k: dict(v) for k, v in cov.cats.items()})
        check_levels(cov)
    prep = Prepared(ids, out, infos, cov, list(notes), list(dropped))
    for i in infos:
        if i.at_cap:
            prep.notes.append(f"The basis of the {i.name} reached its largest size ({i.n_basis} functions) and keeps {100 * i.captured:.2f} % of the prior variance "
                              f"({i.needed} functions would keep the share asked for): raise the largest number of functions or the length-scales.")
        prep.notes += [f"{i.name}: {t}" for t in (i.choice or {}).get("notes", [])]
    prep.adequacy = [dict(a, name=i.name, n_basis=int(i.n_basis), n_points=int(a["M"])) for a, i in zip(mp.basis_adequacy(out, noise_priors), infos)]
    return prep

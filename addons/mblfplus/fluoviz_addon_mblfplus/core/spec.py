"""The settings of a fit, checked in plain English (``Config``).  Pure Python (SPEC section 4).

A request is ``{"model": {...}, "sampler": {...}, "input": {...}, "seed", "allow_few_samples", "title", "replace"}``:

* ``model``: ``kind`` (``mvtblf_plus`` | ``bfp``), ``K`` (fluorescent classes), ``n_dark`` (classes seen in the absorbance only), ``noise`` (``smooth_max`` | ``constant``),
  for BFP ``link`` (``kasha`` | ``free``), ``slack``, ``deviation`` (the deviation h from Kasha's rule, with the absorbance and the link only) and ``bfp`` (``BFP_SETTINGS``:
  the scales and sizes of the slack and of h, the length-scales of the spectra); ``priors`` (``PRIORS``); ``noise_priors`` (``{"fluorescence": {...}, "absorbance": {...}}``,
  the medians and log-scale SDs of the floor, the coefficient of variation and the sharpness, ``NOISE_PRIORS``, the presets of ``mblfplus.NOISE_PRESETS``);
* ``sampler``: ``preset`` (``quick`` | ``standard`` | ``thorough``) or the numbers themselves;
* ``loo``: compute the leave-one-out over the samples after sampling (true / false; null = ``LOO_DEFAULT`` of the preset);
* ``input``: ``absorbance`` (true / false), ``partial`` (true / false: also use the samples that lack the absorbance; their absorbance is missing in the fit and their scores come
  from the EEM alone), ``covariates`` (keys of numeric variables), ``points`` (1.3.0; ``POINTS``: per measurement ``eem`` / ``abs`` = ``auto`` | ``all`` | ``even`` |
  ``adaptive`` and the share kept ``eem_share`` / ``abs_share``: all the data, or a share evenly spread or placed closer where the samples bend, ``core/points.py``;
  taken, never averaged, so that the noise model holds), ``grid`` (before 1.3.0: ``em_step``, ``ex_step``, ``abs_step`` in nm; a request with ``grid`` and no
  ``points`` takes the points about that far apart, as before: ``steps``), ``basis`` (``BASIS``: length-scales per axis, the share of the prior variance, the largest sizes),
  ``abs_range`` (``[lo, hi]`` nm or null = the excitation range), ``em_range`` / ``ex_range`` (``[lo, hi]`` nm or null = the whole axis of the project's EEMs: the part of
  the EEM the model sees), ``min_coverage`` (the share of the samples in which a pixel must be observed to belong to the domain, as on the Functional PCA page),
  ``eem_basis`` (``gp``: the Gaussian-process eigenbasis on the points of the grid, at most ``MAX_PIXELS``
  points; ``tensor``: products of one-dimensional eigenfunctions along the emission and the excitation, at most ``MAX_PIXELS_TENSOR`` points), ``categories``
  (``{key: {"coding": "reference" | "sum", "reference": level | null}}``: how a category among the covariates is coded, ``CODINGS``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

KINDS = ("mvtblf_plus", "bfp")
KIND_WORDS = {"mvtblf_plus": "MvtBLF+ (non-negative classes of free shape)", "bfp": "BFP (Bayesian PARAFAC: each class an emission spectrum times an excitation spectrum)"}
NOISES = ("smooth_max", "constant")
LINKS = ("kasha", "free")
PRESETS = {
    "quick": {"chains": 2, "warmup": 300, "draws": 300},
    "standard": {"chains": 4, "warmup": 1000, "draws": 1000},
    "thorough": {"chains": 4, "warmup": 2000, "draws": 2000},
}
PRIORS = {                       # name: (default, low, high, what)
    "b_tau": (0.02, 1e-5, 100.0, "Rate of the prior of the precisions of each sample's own deviation"),
    "a_tau": (2.0, 0.5, 100.0, "Shape of the prior of the precisions of each sample's own deviation"),
    "sigma_beta": (1.5, 0.05, 10.0, "Prior standard deviation of the covariate effects on the log-scores"),
    "amp_median": (2.0, 0.05, 10.0, "Prior median of the amplitude of the log-surfaces (the dynamic range of a class)"),
    "lkj_eta": (2.0, 0.5, 50.0, "Shape of the LKJ prior of the correlation between the classes (1 = flat; larger = correlations nearer zero)"),
    "b_size": (1.0, 0.01, 100.0, "Scale of the prior of the class sizes (smaller = classes are shrunk towards zero more strongly)"),
    "nu": (3.0, 1.0, 30.0, "Degrees of freedom of the half-t prior of the class sizes (smaller = heavier tails)"),
}
# the measurement-error priors per measurement: log-normal with these medians and log-scale SDs (``mblfplus.NOISE_PRESETS``; a test checks they agree)
NOISE_PRIORS = {
    "fluorescence": {
        "floor_rel": (0.02, 1e-4, 0.5, "Floor, as a share of the median signal"),
        "floor_sd": (0.5, 0.05, 3.0, "Spread of the floor (log scale)"),
        "cv": (0.03, 1e-4, 1.0, "Coefficient of variation"),
        "cv_sd": (0.35, 0.05, 3.0, "Spread of the coefficient of variation (log scale)"),
        "sharp": (0.6, 0.1, 20.0, "Sharpness of the knee"),
        "sharp_sd": (0.5, 0.05, 3.0, "Spread of the sharpness (log scale)"),
    },
    "absorbance": {
        "floor_raw": (0.001 / 12 ** 0.5, 1e-6, 0.1, "Floor (absorbance units)"),
        "floor_sd": (0.7, 0.05, 3.0, "Spread of the floor (log scale)"),
        "cv": (0.0035, 1e-5, 1.0, "Coefficient of variation"),
        "cv_sd": (0.35, 0.05, 3.0, "Spread of the coefficient of variation (log scale)"),
        "sharp": (2.0, 0.1, 20.0, "Sharpness of the knee"),
        "sharp_sd": (0.4, 0.05, 3.0, "Spread of the sharpness (log scale)"),
    },
}
NOISE_WORDS = {"fluorescence": "the fluorescence", "absorbance": "the absorbance"}
BFP_SETTINGS = {                 # name: (default, low, high, what, whole number); None = automatic (a tenth of the range of the axis)
    "slack_scale": (0.25, 0.01, 5.0, "Scale of the prior of the slack of every class", False),
    "slack_n_basis": (5, 2, 12, "Functions per axis of the slack", True),
    "h_scale": (0.25, 0.01, 5.0, "Scale of the prior of the deviation h from Kasha's rule", False),
    "h_n_basis": (8, 2, 20, "Functions of the deviation h", True),
    "emission_lengthscale": (None, 3.0, 500.0, "Length-scale of the emission spectra (nm; empty = a tenth of the range)", False),
    "excitation_lengthscale": (None, 3.0, 500.0, "Length-scale of the excitation spectra (nm; empty = a tenth of the range)", False),
}
GRID = {"em_step": (10.0, 1.0, 50.0), "ex_step": (10.0, 1.0, 50.0), "abs_step": (10.0, 1.0, 50.0)}
# 1.3.0: how the points are taken, per measurement (``core/points.py``); ``steps`` = the spacings of ``grid`` (requests of earlier versions)
POINT_METHODS = {"auto": "Automatic", "all": "All the data", "even": "A share, evenly spread", "adaptive": "A share, more where the samples bend"}
POINT_SHARES = {"eem_share": (0.25, 0.01, 1.0, "The share of the points of the EEM kept"), "abs_share": (0.5, 0.02, 1.0, "The share of the absorbance wavelengths kept")}
POINTS_DEFAULT = {"eem": "auto", "abs": "auto", **{k: v[0] for k, v in POINT_SHARES.items()}}
MIN_COVERAGE = (0.5, 0.05, 1.0)  # the share of the samples in which a pixel must be observed to belong to the domain (the Functional PCA's minimum coverage)
BASIS = {                        # the Gaussian-process basis of the data: length-scales along each axis (nm), the share of the prior variance, the largest sizes
    "em_lengthscale": (30.0, 3.0, 500.0, "The length-scale of the basis along the emission (nm; used when the length-scales are given)"),
    "ex_lengthscale": (20.0, 3.0, 500.0, "The length-scale of the basis along the excitation (nm; used when the length-scales are given)"),
    "abs_lengthscale": (30.0, 3.0, 500.0, "The length-scale of the basis of the absorbance (nm; used when the length-scales are given)"),
    "energy": (0.999, 0.9, 0.99999, "The share of the prior variance the basis of the EEM keeps (1 - delta: delta is the share left out)"),
    "energy_abs": (0.999, 0.9, 0.99999, "The share of the prior variance the basis of the absorbance keeps (1 - delta)"),
    "max_basis": (60, 4, 150, "The largest number of basis functions of the EEM"),
    "max_basis_abs": (25, 3, 80, "The largest number of basis functions of the absorbance"),
}
# 1.2.0: the kernel and its length-scales chosen from the data, per measurement (``core/gpchoice.py``, SPEC section 2): ``kernel`` / ``abs_kernel`` = auto (the candidate
# with the highest maximised marginal likelihood) or one kernel; ``lengths`` / ``abs_lengths`` = auto (fitted by maximum marginal likelihood) or given (the numbers above).
# A request whose basis gives length-scales but none of these keys is a request of an older version: the squared-exponential kernel with the length-scales given.
KERNEL_CHOICES = {"auto": "Chosen from the data", "se": "Squared exponential (infinitely smooth)", "matern52": "Matern 5/2 (twice differentiable)",
                  "matern32": "Matern 3/2 (once differentiable)", "exp": "Exponential (continuous, rough)"}
LENGTH_CHOICES = {"auto": "Fitted to the data", "given": "Given"}
SCALE_CHOICES = {"latent": "The log-shapes of the classes (the model's own scale)", "data": "The samples in their units (before version 1.4.0)"}
BASIS_CHOICES = {                # name: (default, options, what)
    "kernel": ("auto", KERNEL_CHOICES, "The kernel of the EEM"),
    "abs_kernel": ("auto", KERNEL_CHOICES, "The kernel of the absorbance"),
    "lengths": ("auto", LENGTH_CHOICES, "The length-scales of the EEM"),
    "abs_lengths": ("auto", LENGTH_CHOICES, "The length-scale of the absorbance"),
    "scale": ("latent", SCALE_CHOICES, "The scale the kernel is chosen on"),
}
BASIS_COUNTS = {                 # name: (low, high, what); None (the default) = the number the truncation rule gives, at most the largest number
    "n_basis": (2, 150, "The number of basis functions of the EEM"),
    "n_basis_abs": (2, 80, "The number of basis functions of the absorbance"),
}
LEGACY_BASIS = {"kernel": "se", "abs_kernel": "se", "lengths": "given", "abs_lengths": "given", "scale": "data"}
MAX_PIXELS = 2500                # the EEM points the model may get with the GP basis on the grid (the basis needs an eigen-decomposition of a matrix of this size)
# with the tensor-product basis no matrix of the size of the grid is decomposed (two small ones, one per axis); what limits the grid is then the size of the data of the Stan
# program (three arrays of points x basis functions per measurement) and the time of a fit, which grows in proportion to the points (SPEC section 2)
MAX_PIXELS_TENSOR = 8000
EEM_BASES = {"gp": "Gaussian process on the grid", "tensor": "Tensor product (emission x excitation)"}
EEM_BASIS_WORDS = {
    "gp": "The eigenfunctions of a Gaussian process on the points of the grid (at most 2500 points).",
    "tensor": "Products of one-dimensional eigenfunctions along the emission and along the excitation (the same squared-exponential kernel), turned into the eigenbasis "
              "of the kernel on the points of the EEM: no matrix of the size of the grid is decomposed, so the grid may be denser (at most 8000 points); every fit costs "
              "time in proportion to the points.",
}
MIN_SAMPLES = 10
ABSOLUTE_MIN = 5
MAX_K = 8
MAX_DARK = 4
MAX_KEEP = 1000
MAX_COVARIATES = 8
# category covariates: a category becomes one column per level but one (0 / 1 indicators against a reference level, or sum-to-zero codes); the levels and the columns of the
# whole design are limited (each column is one more effect per class), and every level needs samples of its own
CODINGS = {"reference": "0 / 1 indicators against a reference level", "sum": "Sum-to-zero (each level against the average of the levels)"}
MAX_LEVELS = 8
MAX_DESIGN = 12
MIN_PER_LEVEL = 2
SAFE_BASIS = 120                 # the largest EEM basis the page offers in one click (the cost of a fit grows with the number of functions)
# leave-one-out over the samples (PSIS-LOO of the package, run in the engine after sampling): the posterior draws it uses and the importance draws of the score integral
# of every sample and draw (measured on the test data, SPEC section 5b); ``loo: null`` in a request = on for every preset (about 1 % of a quick fit)
LOO_DRAWS = 400
LOO_IMPORTANCE = 32
LOO_DEFAULT = {"quick": True, "standard": True, "thorough": True}


class SpecError(ValueError):
    """A problem the person can fix; the message says what to do."""


def _num(d: dict, key: str, default, lo: float, hi: float, what: str, integer: bool = False):
    v = d.get(key, default)
    if v is None:
        v = default
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise SpecError(f"{what} must be a number.")
    if integer and float(v) != int(v):
        raise SpecError(f"{what} must be a whole number.")
    if not lo <= float(v) <= hi:
        raise SpecError(f"{what} must be between {lo:g} and {hi:g}.")
    return int(v) if integer else float(v)


def _group(raw, name: str, allowed: tuple) -> dict:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise SpecError(f"'{name}' must be a group of settings.")
    bad = sorted(set(raw) - set(allowed))
    if bad:
        raise SpecError(f"Unknown setting '{bad[0]}' in '{name}'. Known settings: {', '.join(allowed)}.")
    return raw


def _noise_priors(raw) -> dict:
    g = _group(raw, "noise_priors", tuple(NOISE_PRIORS))
    out = {}
    for mode, keys in NOISE_PRIORS.items():
        sub = _group(g.get(mode), f"noise_priors.{mode}", tuple(keys))
        out[mode] = {k: _num(sub, k, v[0], v[1], v[2], f"{v[3]} of the measurement error of {NOISE_WORDS[mode]}") for k, v in keys.items()}
    return out


def _bfp(raw) -> dict:
    g = _group(raw, "bfp", tuple(BFP_SETTINGS))
    out = {}
    for k, (default, lo, hi, what, whole) in BFP_SETTINGS.items():
        if default is None and g.get(k) is None:
            out[k] = None
        else:
            out[k] = _num(g, k, default, lo, hi, what, integer=whole)
    return out


def _basis(raw) -> dict:
    """The basis settings: the numbers of ``BASIS``, the choices of ``BASIS_CHOICES`` and the numbers of functions of ``BASIS_COUNTS`` (None = the truncation rule).  A basis
    that gives a length-scale and none of the choices reads as before 1.2.0 (``LEGACY_BASIS``)."""
    bs = _group(raw, "basis", tuple(BASIS) + tuple(BASIS_CHOICES) + tuple(BASIS_COUNTS))
    if "energy" in bs and "energy_abs" not in bs:                                 # (before 1.2.0 one share served both measurements)
        bs = {**bs, "energy_abs": bs["energy"]}
    out = {k: _num(bs, k, v[0], v[1], v[2], v[3], integer=(k == "max_basis" or k == "max_basis_abs")) for k, v in BASIS.items()}
    legacy = any(k in bs for k in ("em_lengthscale", "ex_lengthscale", "abs_lengthscale")) and not any(k in bs for k in BASIS_CHOICES)
    # 1.4.0: a basis group that names any setting but not ``scale`` is a request of an earlier version (its ``to_dict`` wrote every key): the kernel on the data, as then
    before_latent = bool(bs) and "scale" not in bs
    for k, (default, options, what) in BASIS_CHOICES.items():
        if k == "scale":
            out[k] = _choice(bs, k, "data" if (legacy or before_latent) else default, tuple(options), what)
            continue
        out[k] = _choice(bs, k, LEGACY_BASIS[k] if legacy else default, tuple(options), what)
    for k, (lo, hi, what) in BASIS_COUNTS.items():
        out[k] = None if bs.get(k) is None else _num(bs, k, None, lo, hi, what, integer=True)
    return out


def _categories(raw, covariates: list) -> dict:
    """``{key: {"coding": "reference" | "sum", "reference": level | None}}`` for the covariates that are categories (a category without an entry gets the reference coding
    with its first level as the reference, decided when the data are read)."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise SpecError("'categories' must be a group of settings, one per category covariate (for example {\"meta:site\": {\"coding\": \"reference\", \"reference\": \"a\"}}).")
    out = {}
    for k, v in raw.items():
        if k not in covariates:
            raise SpecError(f"The coding of {k} is given, but {k} is not among the covariates.")
        g = _group(v, f"categories.{k}", ("coding", "reference"))
        coding = _choice(g, "coding", "reference", tuple(CODINGS), f"The coding of {k}")
        ref = g.get("reference")
        if ref is not None and not (isinstance(ref, (str, int, float)) and not isinstance(ref, bool)):
            raise SpecError(f"The reference level of {k} must be one of its levels.")
        out[k] = {"coding": coding, "reference": None if ref is None or coding == "sum" else str(ref)}
    return out


def _points(raw, legacy: bool) -> dict:
    """``input.points``; with none and a ``grid`` (a request before 1.3.0), the spacings of the grid (``steps``)."""
    if raw is None:
        return {**POINTS_DEFAULT, "eem": "steps", "abs": "steps"} if legacy else dict(POINTS_DEFAULT)
    g = _group(raw, "points", ("eem", "abs", *POINT_SHARES))
    out = dict(POINTS_DEFAULT)
    for m, what in (("eem", "of the EEM"), ("abs", "of the absorbance")):
        v = g.get(m, POINTS_DEFAULT[m])
        if v not in (*POINT_METHODS, "steps"):
            raise SpecError(f"How the points {what} are taken must be one of: {', '.join(POINT_METHODS)}.")
        out[m] = v
    for k, v in POINT_SHARES.items():
        out[k] = _num(g, k, v[0], v[1], v[2], v[3])
    return out


def _range(v, what: str) -> list | None:
    """``[lo, hi]`` in nm (the lower first) or None (the whole axis)."""
    if v is None:
        return None
    if not (isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v) and v[0] < v[1]):
        raise SpecError(f"{what} must be two wavelengths, the lower first.")
    return [float(v[0]), float(v[1])]


def default_noise_priors() -> dict:
    return {m: {k: v[0] for k, v in keys.items()} for m, keys in NOISE_PRIORS.items()}


def default_bfp() -> dict:
    return {k: v[0] for k, v in BFP_SETTINGS.items()}


def _choice(d: dict, key: str, default: str, allowed: tuple, what: str) -> str:
    v = d.get(key, default)
    if v not in allowed:
        raise SpecError(f"{what} must be one of: {', '.join(allowed)}.")
    return v


def _bool(d: dict, key: str, default: bool, what: str) -> bool:
    v = d.get(key, default)
    if not isinstance(v, bool):
        raise SpecError(f"{what} must be true or false.")
    return v


@dataclass
class Config:
    kind: str = "mvtblf_plus"
    K: int = 2
    n_dark: int = 0
    noise: str = "smooth_max"
    link: str = "kasha"
    slack: bool = False
    deviation: bool = False
    bfp: dict = field(default_factory=default_bfp)
    priors: dict = field(default_factory=lambda: {k: v[0] for k, v in PRIORS.items()})
    noise_priors: dict = field(default_factory=default_noise_priors)
    chains: int = 4
    warmup: int = 1000
    draws: int = 1000
    adapt_delta: float = 0.9
    max_treedepth: int = 10
    keep: int = 400
    seed: int = 1
    allow_few_samples: bool = False
    loo: bool = True
    absorbance: bool = False
    partial: bool = False
    covariates: list = field(default_factory=list)
    grid: dict = field(default_factory=lambda: {k: v[0] for k, v in GRID.items()})
    points: dict = field(default_factory=lambda: dict(POINTS_DEFAULT))
    basis: dict = field(default_factory=lambda: {**{k: v[0] for k, v in BASIS.items()}, **{k: v[0] for k, v in BASIS_CHOICES.items()}, **{k: None for k in BASIS_COUNTS}})
    abs_range: list | None = None
    em_range: list | None = None
    ex_range: list | None = None
    min_coverage: float = 0.5
    eem_basis: str = "gp"
    categories: dict = field(default_factory=dict)
    title: str = ""
    replace: str | None = None

    @classmethod
    def from_dict(cls, b: dict) -> "Config":
        if not isinstance(b, dict):
            raise SpecError("The settings must be sent as a group of named values.")
        top = {"input", "model", "sampler", "seed", "allow_few_samples", "loo", "title", "replace"}
        bad = sorted(set(b) - top)
        if bad:
            raise SpecError(f"Unknown setting '{bad[0]}'. Known settings: {', '.join(sorted(top))}.")
        m = _group(b.get("model"), "model", ("kind", "K", "n_dark", "noise", "link", "slack", "deviation", "bfp", "priors", "noise_priors"))
        s = _group(b.get("sampler"), "sampler", ("preset", "chains", "warmup", "draws", "adapt_delta", "max_treedepth", "keep"))
        i = _group(b.get("input"), "input", ("absorbance", "partial", "covariates", "grid", "points", "basis", "abs_range", "em_range", "ex_range",
                                                 "min_coverage", "eem_basis", "categories"))
        c = cls()
        c.kind = _choice(m, "kind", "mvtblf_plus", KINDS, "The model")
        c.K = _num(m, "K", 2, 1, MAX_K, "The number of fluorescent classes", integer=True)
        c.n_dark = _num(m, "n_dark", 0, 0, MAX_DARK, "The number of dark classes", integer=True)
        c.noise = _choice(m, "noise", "smooth_max", NOISES, "The measurement error")
        c.link = _choice(m, "link", "kasha", LINKS, "The link between the excitation spectra and the absorbance")
        c.slack = _bool(m, "slack", False, "'slack'")
        c.deviation = _bool(m, "deviation", False, "'deviation'")
        c.bfp = _bfp(m.get("bfp"))
        pr = _group(m.get("priors"), "priors", tuple(PRIORS))
        c.priors = {k: _num(pr, k, v[0], v[1], v[2], v[3]) for k, v in PRIORS.items()}
        c.noise_priors = _noise_priors(m.get("noise_priors"))
        preset = s.get("preset")
        if preset is not None and preset not in PRESETS:
            raise SpecError(f"The length of the sampling must be one of: {', '.join(PRESETS)}.")
        base = PRESETS[preset or "standard"]
        c.chains = _num(s, "chains", base["chains"], 1, 8, "The number of chains", integer=True)
        c.warmup = _num(s, "warmup", base["warmup"], 50, 10000, "The warm-up iterations of every chain", integer=True)
        c.draws = _num(s, "draws", base["draws"], 50, 10000, "The kept iterations of every chain", integer=True)
        c.adapt_delta = _num(s, "adapt_delta", 0.9, 0.6, 0.999, "The target acceptance rate (adapt_delta)")
        c.max_treedepth = _num(s, "max_treedepth", 10, 5, 14, "The largest tree depth", integer=True)
        c.keep = _num(s, "keep", 400, 50, MAX_KEEP, "The number of posterior draws kept", integer=True)
        c.seed = _num(b, "seed", 1, 0, 2 ** 31 - 1, "The seed", integer=True)
        c.allow_few_samples = _bool(b, "allow_few_samples", False, "'allow_few_samples'")
        lv = b.get("loo")
        c.loo = LOO_DEFAULT[preset or "standard"] if lv is None else _bool(b, "loo", True, "Whether the leave-one-out is computed ('loo')")
        c.absorbance = _bool(i, "absorbance", False, "Whether the absorbance is used")
        c.partial = _bool(i, "partial", False, "Whether the samples that lack the absorbance are used ('partial')") and c.absorbance
        cov = i.get("covariates") or []
        if not isinstance(cov, list) or not all(isinstance(k, str) and k for k in cov):
            raise SpecError("The covariates must be a list of variable names (for example meta:DOC).")
        if len(cov) > MAX_COVARIATES or len(set(cov)) != len(cov):
            raise SpecError(f"Give at most {MAX_COVARIATES} different covariates.")
        c.covariates = list(cov)
        c.categories = _categories(i.get("categories"), c.covariates)
        c.eem_basis = _choice(i, "eem_basis", "gp", tuple(EEM_BASES), "The basis of the EEM")
        g = _group(i.get("grid"), "grid", tuple(GRID))
        c.grid = {k: _num(g, k, v[0], v[1], v[2], f"The spacing '{k}' (nm)") for k, v in GRID.items()}
        c.points = _points(i.get("points"), i.get("grid") is not None)
        c.basis = _basis(i.get("basis"))
        c.abs_range = _range(i.get("abs_range"), "The range of the absorbance")
        c.em_range = _range(i.get("em_range"), "The range of the emission")
        c.ex_range = _range(i.get("ex_range"), "The range of the excitation")
        c.min_coverage = _num(i, "min_coverage", MIN_COVERAGE[0], MIN_COVERAGE[1], MIN_COVERAGE[2], "The minimum coverage of a pixel")
        if c.n_dark and not c.absorbance:
            raise SpecError("Dark classes are seen in the absorbance only: switch the absorbance on, or set the number of dark classes to 0.")
        if c.kind == "bfp" and c.link == "kasha" and not c.absorbance and c.n_dark == 0:
            c.link = "free"                                                   # (no absorbance: nothing to link to)
        if c.slack and c.kind != "bfp":
            raise SpecError("The slack (a smooth departure from a product of spectra) belongs to BFP only.")
        if c.deviation and not (c.kind == "bfp" and c.absorbance and c.link == "kasha"):
            raise SpecError("The deviation h from Kasha's rule belongs to BFP with the absorbance switched on and the excitation linked to it: switch those on, or switch "
                            "the deviation off.")
        c.title = str(b.get("title") or "")[:120]
        rep = b.get("replace")
        c.replace = str(rep) if rep else None
        return c

    def to_dict(self) -> dict:
        """The replayable request (what ``result.params`` holds)."""
        return {"model": {"kind": self.kind, "K": self.K, "n_dark": self.n_dark, "noise": self.noise, "link": self.link, "slack": self.slack, "deviation": self.deviation,
                          "bfp": dict(self.bfp), "priors": dict(self.priors), "noise_priors": {m: dict(v) for m, v in self.noise_priors.items()}},
                "sampler": {"chains": self.chains, "warmup": self.warmup, "draws": self.draws, "adapt_delta": self.adapt_delta, "max_treedepth": self.max_treedepth, "keep": self.keep},
                "input": {"absorbance": self.absorbance, "partial": self.partial, "covariates": list(self.covariates), **self._points_dict(), "basis": dict(self.basis),
                          "abs_range": self.abs_range, "em_range": self.em_range, "ex_range": self.ex_range, "min_coverage": self.min_coverage, "eem_basis": self.eem_basis,
                          "categories": {k: dict(v) for k, v in self.categories.items()}},
                "seed": self.seed, "allow_few_samples": self.allow_few_samples, "loo": self.loo, "title": self.title}

    def point_noise(self) -> dict:
        """The measurement error the adaptive placement of the points weighs the bends by (``core/points.py``): the medians of the noise priors, ``{"eem": (floor
        as a share of the median signal, cv, sharpness), "abs": (floor in absorbance units, cv, sharpness)}`` (those of ``NOISE_PRIORS`` with the constant noise model)."""
        pr = self.noise_priors if self.noise != "constant" else {m: {k: v[0] for k, v in d.items()} for m, d in NOISE_PRIORS.items()}
        # 1.4.0 (audit item 6): the sharpness too, so that the placement weighs the bends by the smooth maximum the likelihood has; a request of an earlier version
        # (its basis without ``scale``) keeps the k = 2 form it was placed with (sharpness None), so that it gives the same points
        new = self.basis.get("scale") == "latent"
        return {"eem": (float(pr["fluorescence"]["floor_rel"]), float(pr["fluorescence"]["cv"]), float(pr["fluorescence"]["sharp"]) if new else None),
                "abs": (float(pr["absorbance"]["floor_raw"]), float(pr["absorbance"]["cv"]), float(pr["absorbance"]["sharp"]) if new else None)}

    def legacy_points(self) -> bool:
        """The points by the spacings of ``grid`` (a request before 1.3.0)."""
        return "steps" in (self.points["eem"], self.points["abs"])

    def _points_dict(self) -> dict:
        """``points``, and ``grid`` when its spacings are used (so that a request of an earlier version reads back the same)."""
        return {"points": dict(self.points), **({"grid": dict(self.grid)} if self.legacy_points() else {})}

    def input_key(self) -> dict:
        """What the prepared data depend on (the noise priors too: the basis check compares the residual with the noise they expect)."""
        out = {"absorbance": self.absorbance, "partial": self.partial, "covariates": list(self.covariates), **self._points_dict(), "basis": dict(self.basis), "abs_range": self.abs_range,
               "em_range": self.em_range, "ex_range": self.ex_range, "min_coverage": self.min_coverage,
               "noise_priors": self.noise_priors_list() if self.noise != "constant" else None, "eem_basis": self.eem_basis,
               "categories": {k: dict(v) for k, v in sorted(self.categories.items())}}
        if self.basis.get("scale") == "latent":                                     # 1.4.0: the truncation check uses the model's amplitude
            out["amp_median"] = float(self.priors.get("amp_median", 2.0))
        return out

    def noise_priors_list(self, D: int = 2) -> list:
        """The noise priors as the package takes them: one entry per mode (the fluorescence, then the absorbance)."""
        return [dict(self.noise_priors["fluorescence"])] + [dict(self.noise_priors["absorbance"]) for _ in range(D - 1)]

    def check_samples(self, n: int) -> None:
        if n < ABSOLUTE_MIN:
            raise SpecError(f"Only {n} samples can be used: the model needs at least {ABSOLUTE_MIN}.")
        if n < MIN_SAMPLES and not self.allow_few_samples:
            raise SpecError(f"Only {n} samples can be used: with fewer than {MIN_SAMPLES} the classes are hardly identified. Add samples, or switch on "
                            f"'Fit on fewer than {MIN_SAMPLES} samples anyway' (never fewer than {ABSOLUTE_MIN}).")


# ----------------------------------------------------------------------------- the scan: how many classes, which model, how stable (POST /scan)
MAX_SCAN_K = 5                   # the largest number of fluorescent classes a scan fits
MAX_SEEDS = 5
MAX_SCAN_FITS = 20


@dataclass
class ScanSpec:
    """A scan: the request of a fit (``cfg``: everything but the model and the number of classes is shared), the models, the numbers of classes and the seeds."""
    cfg: Config
    kinds: list
    K_min: int
    K_max: int
    seeds: int
    title: str = ""

    @classmethod
    def from_dict(cls, b: dict) -> "ScanSpec":
        if not isinstance(b, dict):
            raise SpecError("The scan must be sent as a group of named values.")
        bad = sorted(set(b) - {"request", "kinds", "K_min", "K_max", "seeds", "title"})
        if bad:
            raise SpecError(f"Unknown setting '{bad[0]}' of the scan. Known settings: request, kinds, K_min, K_max, seeds, title.")
        req = dict(b.get("request") or {})
        req.pop("replace", None)
        req.pop("title", None)
        cfg = Config.from_dict(req)
        kinds = b.get("kinds")
        kinds = [cfg.kind] if kinds is None else kinds
        if not isinstance(kinds, list) or not kinds or not set(kinds) <= set(KINDS) or len(set(kinds)) != len(kinds):
            raise SpecError(f"'kinds' must list one or both models: {', '.join(KINDS)}.")
        hi = min(MAX_SCAN_K, MAX_K)
        k_min = _num(b, "K_min", 1, 1, hi, f"The smallest number of classes of the scan", integer=True)
        k_max = _num(b, "K_max", max(k_min, 3), 1, hi, f"The largest number of classes of the scan", integer=True)
        if k_max < k_min:
            raise SpecError("The largest number of classes of the scan must be at least the smallest.")
        seeds = _num(b, "seeds", 1, 1, MAX_SEEDS, "The number of seeds of every model", integer=True)
        n = len(kinds) * (k_max - k_min + 1) * seeds
        if n > MAX_SCAN_FITS:
            raise SpecError(f"This scan would make {n} fits; at most {MAX_SCAN_FITS} are allowed in one scan. Scan fewer numbers of classes, one model, or fewer seeds.")
        return cls(cfg, [k for k in ("bfp", "mvtblf_plus") if k in kinds], k_min, k_max, seeds, str(b.get("title") or "")[:120])         # the simpler model first

    def plan(self) -> list[tuple[str, int, int, Config]]:
        """``[(kind, K, j, cfg)]``: every fit of the scan, from simple to complex, the seeds of one model one after the other (``j`` = 0 is the first seed).  Each fit has
        the settings of the request with its model and number of classes; MvtBLF+ drops the BFP-only switches; the leave-one-out is always computed."""
        out = []
        for K in range(self.K_min, self.K_max + 1):
            for kind in self.kinds:
                for j in range(self.seeds):
                    d = self.cfg.to_dict()
                    d["model"].update(kind=kind, K=K)
                    if kind != "bfp":
                        d["model"].update(slack=False, deviation=False)
                    d.update(seed=int(self.cfg.seed) + j, loo=True, title="")
                    out.append((kind, K, j, Config.from_dict(d)))
        return out

    def to_dict(self) -> dict:
        return {"request": self.cfg.to_dict(), "kinds": list(self.kinds), "K_min": self.K_min, "K_max": self.K_max, "seeds": self.seeds}

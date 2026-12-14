"""The settings of a fit, checked in plain English (``Config``).  Pure Python (SPEC section 4).

A request is ``{"model": {...}, "sampler": {...}, "input": {...}, "seed", "allow_few_samples", "title", "replace"}``:

* ``model``: ``kind`` (``mvtblf_plus`` | ``bfp``), ``K`` (fluorescent classes), ``n_dark`` (classes seen in the absorbance only), ``noise`` (``smooth_max`` | ``constant``),
  for BFP ``link`` (``kasha`` | ``free``) and ``slack``; ``priors`` (``b_tau``, ``a_tau``, ``sigma_beta``, ``amp_median``);
* ``sampler``: ``preset`` (``quick`` | ``standard`` | ``thorough``) or the numbers themselves;
* ``input``: ``absorbance`` (true / false), ``covariates`` (keys of numeric variables), ``grid`` (``em_step``, ``ex_step``, ``abs_step`` in nm: the data are taken at grid points
  about that far apart, never averaged, so that the noise model holds), ``basis`` (``BASIS``: length-scales per axis, the share of the prior variance, the largest sizes),
  ``abs_range`` (``[lo, hi]`` nm or null = the excitation range).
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
}
GRID = {"em_step": (10.0, 1.0, 50.0), "ex_step": (10.0, 1.0, 50.0), "abs_step": (10.0, 1.0, 50.0)}
BASIS = {                        # the Gaussian-process basis of the data: length-scales along each axis (nm), the share of the prior variance, the largest sizes
    "em_lengthscale": (30.0, 3.0, 500.0, "The length-scale of the basis along the emission (nm)"),
    "ex_lengthscale": (20.0, 3.0, 500.0, "The length-scale of the basis along the excitation (nm)"),
    "abs_lengthscale": (30.0, 3.0, 500.0, "The length-scale of the basis of the absorbance (nm)"),
    "energy": (0.999, 0.9, 0.99999, "The share of the prior variance the basis keeps"),
    "max_basis": (60, 4, 150, "The largest number of basis functions of the EEM"),
    "max_basis_abs": (25, 3, 80, "The largest number of basis functions of the absorbance"),
}
MAX_PIXELS = 2500                # the EEM points the model may get (the basis needs an eigen-decomposition of a matrix of this size)
MIN_SAMPLES = 10
ABSOLUTE_MIN = 5
MAX_K = 8
MAX_DARK = 4
MAX_KEEP = 1000
MAX_COVARIATES = 8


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
    priors: dict = field(default_factory=lambda: {k: v[0] for k, v in PRIORS.items()})
    chains: int = 4
    warmup: int = 1000
    draws: int = 1000
    adapt_delta: float = 0.9
    max_treedepth: int = 10
    keep: int = 400
    seed: int = 1
    allow_few_samples: bool = False
    absorbance: bool = False
    covariates: list = field(default_factory=list)
    grid: dict = field(default_factory=lambda: {k: v[0] for k, v in GRID.items()})
    basis: dict = field(default_factory=lambda: {k: v[0] for k, v in BASIS.items()})
    abs_range: list | None = None
    title: str = ""
    replace: str | None = None

    @classmethod
    def from_dict(cls, b: dict) -> "Config":
        if not isinstance(b, dict):
            raise SpecError("The settings must be sent as a group of named values.")
        top = {"input", "model", "sampler", "seed", "allow_few_samples", "title", "replace"}
        bad = sorted(set(b) - top)
        if bad:
            raise SpecError(f"Unknown setting '{bad[0]}'. Known settings: {', '.join(sorted(top))}.")
        m = _group(b.get("model"), "model", ("kind", "K", "n_dark", "noise", "link", "slack", "priors"))
        s = _group(b.get("sampler"), "sampler", ("preset", "chains", "warmup", "draws", "adapt_delta", "max_treedepth", "keep"))
        i = _group(b.get("input"), "input", ("absorbance", "covariates", "grid", "basis", "abs_range"))
        c = cls()
        c.kind = _choice(m, "kind", "mvtblf_plus", KINDS, "The model")
        c.K = _num(m, "K", 2, 1, MAX_K, "The number of fluorescent classes", integer=True)
        c.n_dark = _num(m, "n_dark", 0, 0, MAX_DARK, "The number of dark classes", integer=True)
        c.noise = _choice(m, "noise", "smooth_max", NOISES, "The measurement error")
        c.link = _choice(m, "link", "kasha", LINKS, "The link between the excitation spectra and the absorbance")
        c.slack = _bool(m, "slack", False, "'slack'")
        pr = _group(m.get("priors"), "priors", tuple(PRIORS))
        c.priors = {k: _num(pr, k, v[0], v[1], v[2], v[3]) for k, v in PRIORS.items()}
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
        c.absorbance = _bool(i, "absorbance", False, "Whether the absorbance is used")
        cov = i.get("covariates") or []
        if not isinstance(cov, list) or not all(isinstance(k, str) and k for k in cov):
            raise SpecError("The covariates must be a list of variable names (for example meta:DOC).")
        if len(cov) > MAX_COVARIATES or len(set(cov)) != len(cov):
            raise SpecError(f"Give at most {MAX_COVARIATES} different covariates.")
        c.covariates = list(cov)
        g = _group(i.get("grid"), "grid", tuple(GRID))
        c.grid = {k: _num(g, k, v[0], v[1], v[2], f"The spacing '{k}' (nm)") for k, v in GRID.items()}
        bs = _group(i.get("basis"), "basis", tuple(BASIS))
        c.basis = {k: _num(bs, k, v[0], v[1], v[2], v[3], integer=(k == "max_basis" or k == "max_basis_abs")) for k, v in BASIS.items()}
        ar = i.get("abs_range")
        if ar is not None:
            if not (isinstance(ar, list) and len(ar) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in ar) and ar[0] < ar[1]):
                raise SpecError("The range of the absorbance must be two wavelengths, the lower first.")
            ar = [float(ar[0]), float(ar[1])]
        c.abs_range = ar
        if c.n_dark and not c.absorbance:
            raise SpecError("Dark classes are seen in the absorbance only: switch the absorbance on, or set the number of dark classes to 0.")
        if c.kind == "bfp" and c.link == "kasha" and not c.absorbance and c.n_dark == 0:
            c.link = "free"                                                   # (no absorbance: nothing to link to)
        if c.slack and c.kind != "bfp":
            raise SpecError("The slack (a smooth departure from a product of spectra) belongs to BFP only.")
        c.title = str(b.get("title") or "")[:120]
        rep = b.get("replace")
        c.replace = str(rep) if rep else None
        return c

    def to_dict(self) -> dict:
        """The replayable request (what ``result.params`` holds)."""
        return {"model": {"kind": self.kind, "K": self.K, "n_dark": self.n_dark, "noise": self.noise, "link": self.link, "slack": self.slack, "priors": dict(self.priors)},
                "sampler": {"chains": self.chains, "warmup": self.warmup, "draws": self.draws, "adapt_delta": self.adapt_delta, "max_treedepth": self.max_treedepth, "keep": self.keep},
                "input": {"absorbance": self.absorbance, "covariates": list(self.covariates), "grid": dict(self.grid), "basis": dict(self.basis), "abs_range": self.abs_range},
                "seed": self.seed, "allow_few_samples": self.allow_few_samples, "title": self.title}

    def input_key(self) -> dict:
        """What the prepared data depend on."""
        return {"absorbance": self.absorbance, "covariates": list(self.covariates), "grid": dict(self.grid), "basis": dict(self.basis), "abs_range": self.abs_range}

    def check_samples(self, n: int) -> None:
        if n < ABSOLUTE_MIN:
            raise SpecError(f"Only {n} samples can be used: the model needs at least {ABSOLUTE_MIN}.")
        if n < MIN_SAMPLES and not self.allow_few_samples:
            raise SpecError(f"Only {n} samples can be used: with fewer than {MIN_SAMPLES} the classes are hardly identified. Add samples, or switch on "
                            f"'Fit on fewer than {MIN_SAMPLES} samples anyway' (never fewer than {ABSOLUTE_MIN}).")

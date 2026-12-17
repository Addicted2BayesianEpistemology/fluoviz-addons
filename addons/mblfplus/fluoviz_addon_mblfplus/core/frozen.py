"""A fitted model reduced to what scoring new samples needs, and the scoring itself (SPEC section 7; review items 14 to 16).  numpy / scipy only, no FluoViz import.

**The frozen model** (``model_tree``) is a plain tree that the saved model stores (``SavedModel.meta["model"]``) and that the page builds again from a fit for the projection of the
samples the fit left out:

* ``class`` and ``settings`` (the package's ``fit.json``), ``layout`` (``is_ref``: the reference mode of every class);
* ``draws``: the posterior draws the score integral needs, thinned evenly per chain to at most ``FROZEN_DRAWS`` in total and stored as float32 (the fit's own draws are float32 in
  the result already, so nothing is lost): ``Lambda`` (the loadings on the data basis), ``tau``, the noise (``sigma0``, ``cv``, ``sharp`` or ``psi2``), ``size``, ``beta``, ``s``,
  ``Corr``, ``lp__``.  Nothing that only the summaries need (the latent coefficients, the log-scores of the training samples, theta) is kept;
* per mode its points (``coords``), basis, quadrature weights, the scale the data were divided by, and the kept axes with the place of every point on them;
* the covariates (keys, labels, the coding of every design column (``columns``: numbers, or the levels of a category), mean and SD of the standardisation, and the covariance of
  the standardised covariates of the training samples);
* ``reference``: what the training samples gave (scores, how typical they are, their misfit and absorbance surprise) and the ``seed`` and number of importance draws.

**Scoring** (``Scorer``) is the package's ``score_posterior`` and ``predict`` (the score integral of ``mblfplus.scores``) written out sample by sample, for three reasons, each tested
against the package: (1) every sample gets a fresh generator seeded with the same seed, so a sample's numbers do not depend on which other samples are scored with it (the freezer
re-scores a few training samples and compares); (2) the Gaussian terms of the modes are computed once per mode and added for every combination of modes, so the scores from all
modes, the prediction of the absorbance from the EEM and the scores from one mode cost one evaluation of the expensive part; (3) a sample whose covariates are unknown is scored with
the covariates integrated out: its log-scores have the mean of the training samples and the covariance Omega + beta Sigma_x beta', Sigma_x the covariance of the standardised
covariates of the training samples (the moments of the population of training samples).
"""
from __future__ import annotations

import numpy as np

from .. import vendor  # noqa: F401
import mblfplus as mp
from mblfplus import diagnostics as dg
from mblfplus.noise import noise_sd
from mblfplus.scores import integrate_scores

FORMAT = 1
FROZEN_DRAWS = 200            # posterior draws kept in a saved model (evenly thinned per chain)
N_IMPORTANCE = 32             # importance draws per posterior draw (as the leave-one-out of the fit: LOO_IMPORTANCE)
SEED = 20261215               # the seed of every score integral (a fixed seed: the same sample always gets the same numbers)
LEVEL = 0.9
KEEP = ("Lambda", "tau", "sigma0", "cv", "sharp", "psi2", "size", "beta", "s", "Corr", "lp__")
MODE_LABEL = {"fluorescence": "EEM", "absorbance": "absorbance spectrum"}


class FrozenModelError(ValueError):
    """A frozen model that cannot be read (plain English)."""


def pattern_key(names: list[str], present) -> str:
    """'fluorescence+absorbance', 'fluorescence', 'absorbance' or '' (the modes a sample has)."""
    return "+".join(n for n, p in zip(names, present) if p)


def thinned(fit, max_draws: int = FROZEN_DRAWS) -> np.ndarray:
    return mp.thin_index(*fit.draws["lp__"].shape, max_draws)


def model_tree(fit, infos, cov, payload: dict, ids: list[str], ife: dict | None = None, max_draws: int = FROZEN_DRAWS) -> dict:
    """The frozen model of a fit (``infos``: the ``ModeInfo`` of its modes; ``cov``: the ``Covariates`` of the prepared data or a dict ``{keys, labels, mean, sd}``;
    ``payload``: the result's payload, for the names, the empty classes, the verdict and the leave-one-out; ``ife``: the clean-up of the absorbance spectra)."""
    idx = thinned(fit, max_draws)
    draws = {k: np.ascontiguousarray(fit.draws[k][:, idx]).astype(np.float32) for k in KEEP if k in fit.draws}
    modes = []
    for m, info in zip(fit.modes, infos):
        modes.append({"name": info.name, "units": str(info.units or ""), "coords": np.asarray(m.coords, float), "basis": np.asarray(m.basis, float),
                      "weights": np.asarray(m.weights, float), "scale": float(m.scale), "axes": [np.asarray(a, float) for a in info.axes],
                      "index": np.asarray(info.index, int)})
    cv = None
    L = int(np.asarray(fit.X).shape[1]) if np.asarray(fit.X).ndim == 2 else 0
    if L:
        from .data import columns_of
        c = cov if isinstance(cov, dict) else cov.public()
        Xt = np.asarray(fit.X, float)
        cv = {"keys": list(c["keys"]), "labels": list(c["labels"]), "mean": np.asarray(c["mean"], float).reshape(L), "sd": np.asarray(c["sd"], float).reshape(L),
              "columns": _jsonable(columns_of(c)), "xbar": Xt.mean(axis=0), "Sx": np.atleast_2d(np.cov(Xt.T)) if Xt.shape[0] > 1 else np.zeros((L, L))}
    classes = payload.get("classes") or []
    diag = payload.get("diagnostics") or {}
    return {"version": FORMAT, "class": type(fit).__name__, "settings": _jsonable(fit._settings()), "is_ref": np.asarray(fit.data_layout["is_ref"], int),
            "K": int(fit.K), "n_dark": int(fit.n_dark), "draws": draws, "modes": modes, "cov": cv, "ife": ife,
            "names": [str(c["name"]) for c in classes] or [f"Class {k + 1}" for k in range(fit.K)], "empty": [bool(c.get("empty")) for c in classes] or [False] * fit.K,
            "kind": str((payload.get("model") or {}).get("kind", "")), "verdict": dict(diag.get("verdict") or {}), "max_rhat": diag.get("max_rhat"),
            "ids": [str(i) for i in ids], "n_draws_fit": int(np.prod(fit.draws["lp__"].shape)), "seed": SEED, "n_importance": N_IMPORTANCE, "reference": {}}


def _jsonable(obj):
    """The package's settings as plain values (lists for arrays)."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def frozen_size(tree: dict) -> int:
    """Bytes of the arrays of a frozen model (what a saved model adds to the file, before compression)."""
    def walk(o):
        if isinstance(o, np.ndarray):
            return o.nbytes
        if isinstance(o, dict):
            return sum(walk(v) for v in o.values())
        if isinstance(o, (list, tuple)):
            return sum(walk(v) for v in o)
        return 0
    return walk(tree)


# ----------------------------------------------------------------------------- the scorer
class Scorer:
    """Scores new samples with a frozen model.  Data enter in the units of the training data (the scale of every mode is applied here); scores leave in the units of the data
    (``eta`` times the scale of the reference mode of the class, as the variables of the fit)."""

    def __init__(self, tree: dict):
        if not isinstance(tree, dict) or int(tree.get("version", 0)) != FORMAT or "draws" not in tree or "modes" not in tree:
            raise FrozenModelError("This model file is damaged or was made by another version of the add-on: its frozen model cannot be read.")
        import bfp
        self.tree = tree
        try:
            cls = {"MvtBLFPlus": mp.MvtBLFPlus, "BFP": bfp.BFP}[tree["class"]]
            model = cls(**dict(tree["settings"]))
            model.draws = {k: np.asarray(v, float) for k, v in tree["draws"].items()}
            model.modes = []
            for m in tree["modes"]:
                fd = mp.FunctionalData(np.asarray(m["coords"], float), np.zeros((np.asarray(m["coords"]).shape[0], 0)), np.asarray(m["weights"], float))
                fd.set_basis(np.asarray(m["basis"], float))
                fd.scale = float(m["scale"])
                model.modes.append(fd)
            L = 0 if tree.get("cov") is None else len(tree["cov"]["keys"])
            model.X = np.zeros((0, L))
            model.data_layout = {"is_ref": np.asarray(tree["is_ref"], int).tolist()}
            model.info = {}
        except (KeyError, TypeError, ValueError) as exc:
            raise FrozenModelError(f"This model file is damaged: the frozen model cannot be rebuilt ({exc}).") from None
        if model.draws["Lambda"].shape[2] != sum(fd.basis.shape[1] for fd in model.modes) or model.draws["Lambda"].shape[3] != int(tree["K"]):
            raise FrozenModelError("This model file is damaged: the loadings do not fit the modes.")
        self.model = model
        self.K, self.L = int(tree["K"]), L
        self.names = [m["name"] for m in tree["modes"]]
        self.seed, self.n_importance = int(tree.get("seed", SEED)), int(tree.get("n_importance", N_IMPORTANCE))
        idx = np.arange(model.draws["lp__"].shape[1])
        self.lam, self.sig2, self.noise, self.cO = model._draw_parameters(idx)
        self.S = self.lam[0].shape[0]
        self.log_size = np.log(model._flat("size", idx))                                   # (S, K)
        self.beta = model._flat("beta", idx) if L else np.zeros((self.S, self.K, 0))       # (S, K, L)
        ref = np.asarray(tree["is_ref"], int)
        sc = np.array([float(m["scale"]) for m in tree["modes"]])
        self.ref_scale = np.array([sc[np.flatnonzero(ref[:, k])[0]] if ref[:, k].any() else sc[0] for k in range(self.K)])
        self._cO_unknown = None

    # -- facts
    @property
    def D(self) -> int:
        return len(self.names)

    @property
    def reference(self) -> dict:
        return self.tree.get("reference") or {}

    def mode(self, name: str) -> int | None:
        return self.names.index(name) if name in self.names else None

    @property
    def n_draws(self) -> int:
        return int(self.S)

    def embed(self, d: int, values: np.ndarray) -> np.ndarray:
        """Values at the points of mode ``d`` ``(..., M)`` -> the kept grid of the fit ``(..., n_em, n_ex)`` | ``(..., n_wl)`` (NaN where there is no point)."""
        m = self.tree["modes"][d]
        values = np.asarray(values, float)
        shape = tuple(len(a) for a in m["axes"])
        out = np.full(values.shape[:-1] + shape, np.nan)
        index = np.asarray(m["index"], int)
        if len(shape) == 2:
            out[..., index[:, 0], index[:, 1]] = values
        else:
            out[..., index[:, 0]] = values
        return out

    # -- the Gaussian part, per mode
    def terms(self, Ys: list) -> list:
        """``Ys``: per mode ``(M_d, n)`` in the units of the data (NaN = not measured) or None.  Returns per mode ``(c, h, H)`` (``(S, n)``, ``(S, n, K)``, ``(S, n, K, K)``) or
        None: the log density of the mode given the scores of a draw is c + h'eta - eta'H eta / 2."""
        out = []
        for d, Y in enumerate(Ys):
            if Y is None:
                out.append(None)
                continue
            Y = np.asarray(Y, float) / float(self.tree["modes"][d]["scale"])
            only = [None] * self.D
            only[d] = Y
            out.append(self.model._gaussian_terms(only, self.lam, self.sig2, self.noise, Y.shape[1]))
        return out

    def _prior(self, X, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The prior of the log-scores of every sample: ``mu`` (S, n, K), the Cholesky factor of its covariance for samples with known and with unknown covariates, and which
        samples have known covariates (n,)."""
        mu = np.broadcast_to(self.log_size[:, None, :], (self.S, n, self.K)).copy()
        known = np.ones(n, bool)
        if self.L:
            cov = self.tree["cov"]
            X = np.full((n, self.L), np.nan) if X is None else np.asarray(X, float).reshape(n, self.L)
            known = np.isfinite(X).all(axis=1)
            Xs = np.where(known[:, None], X, np.asarray(cov["xbar"], float)[None, :])
            mu += np.einsum("skl,nl->snk", self.beta, Xs)
            if self._cO_unknown is None:
                Om = self.model._flat_cov(np.arange(self.model.draws["lp__"].shape[1]))
                Sx = np.asarray(cov["Sx"], float).reshape(self.L, self.L)
                self._cO_unknown = np.linalg.cholesky(Om + np.einsum("skl,lm,sjm->skj", self.beta, Sx, self.beta) + 1e-12 * np.eye(self.K))
        return mu, self._cO_unknown, known

    def standardise(self, raw: np.ndarray) -> np.ndarray:
        """Covariates in their own units ``(n, L)`` (NaN = unknown) -> the standardised design of the model."""
        cov = self.tree["cov"]
        return (np.asarray(raw, float) - np.asarray(cov["mean"], float)) / np.asarray(cov["sd"], float)

    def columns(self) -> list:
        """The design columns of the model (an older frozen model has numbers only)."""
        from .data import columns_of
        return columns_of(self.tree["cov"]) if self.L else []

    def design(self, values: dict, n: int) -> tuple[np.ndarray, list]:
        """The standardised design ``(n, L)`` of ``n`` samples from ``{key: values}`` (numbers, or the labels of a category; None = not known), NaN rows where a covariate is
        unknown, and per sample the reasons (``core.data.design_raw``: a level the model was not fitted with makes the covariates of that sample unknown)."""
        from .data import design_raw
        raw, why = design_raw(self.columns(), values, n)
        return self.standardise(raw), why

    # -- the scores
    def scores(self, terms: list, use: np.ndarray, X=None) -> dict:
        """The scores of ``n`` samples from the modes ``use`` ``(n, D)`` (bool) they have.  Returns ``mean``, ``lower``, ``upper`` (90 %), ``sd`` ``(n, K)`` in the units of the
        data; ``cond`` ``(S, n, K)``: the conditional mean of eta for every draw (rescaled units: what the fitted values need); ``log_density`` (n,): log p(y_i | fit) with the
        scores integrated out (NaN for a sample with no mode); ``known`` (n,): the covariates were known."""
        use = np.asarray(use, bool)
        n = use.shape[0]
        mu, cO_unk, known = self._prior(X, n)
        mean, lower, upper, sd, lmean, lsd = (np.full((n, self.K), np.nan) for _ in range(6))
        cond = np.full((self.S, n, self.K), np.nan)
        logd = np.full(n, np.nan)
        probs = [(1 - LEVEL) / 2, (1 + LEVEL) / 2]
        for i in range(n):
            parts = [t for d, t in enumerate(terms) if t is not None and use[i, d]]
            if not parts:
                continue
            c = sum(t[0][:, i] for t in parts)
            h = sum(t[1][:, i] for t in parts)
            H = sum(t[2][:, i] for t in parts)
            r = integrate_scores(h, H, mu[:, i], self.cO if known[i] else cO_unk, self.n_importance, rng=np.random.default_rng(self.seed))
            cond[:, i] = r["mean"]
            mean[i] = r["mean"].mean(axis=0) * self.ref_scale
            lower[i], upper[i] = np.quantile(r["draw"], probs, axis=0) * self.ref_scale
            sd[i] = r["draw"].std(axis=0) * self.ref_scale
            with np.errstate(divide="ignore"):
                ld = np.log(np.asarray(r["draw"], float) * self.ref_scale)
            lmean[i], lsd[i] = ld.mean(axis=0), ld.std(axis=0)                      # 1.4.0: the log-scores (log-normal in the model)
            logd[i] = dg.log_mean_exp(c + r["log_integral"])
        return {"mean": mean, "lower": lower, "upper": upper, "sd": sd, "cond": cond, "log_density": logd, "known": known, "log_mean": lmean, "log_sd": lsd}

    def fitted(self, d: int, cond: np.ndarray, k: int | None = None) -> np.ndarray:
        """The class part of mode ``d`` (0-based) of every sample, ``mean_s B_d Lambda_d,s eta_s`` with eta_s the conditional mean of a draw, ``(M_d, n)`` in data units; with ``k``
        the part of class ``k`` alone."""
        B = self.model.modes[d].basis
        lam = self.lam[d] if k is None else self.lam[d][:, :, [k]]
        e = np.nan_to_num(cond if k is None else cond[:, :, [k]])
        return B @ np.einsum("spk,snk->pn", lam, e) / self.S * float(self.tree["modes"][d]["scale"])

    def misfit(self, d: int, Y: np.ndarray, cond: np.ndarray) -> np.ndarray:
        """The relative misfit of mode ``d`` (as ``summaries.misfit``): the weighted root mean square of the data minus the class part over that of the data; NaN without data."""
        Y = np.asarray(Y, float)
        F = self.fitted(d, cond)
        ok = np.isfinite(Y)
        w = np.asarray(self.tree["modes"][d]["weights"], float)[:, None] * ok
        den = np.sum(w * np.where(ok, Y, 0) ** 2, axis=0)
        r = np.sqrt(np.sum(w * np.where(ok, Y - F, 0) ** 2, axis=0) / np.maximum(den, 1e-300))
        return np.where(ok.any(axis=0) & np.isfinite(cond).all(axis=(0, 2)), r, np.nan)

    # -- prediction of one mode from the others
    def predict(self, target: int, terms: list, use: np.ndarray, X=None, latent: bool = False) -> dict:
        """The prediction of mode ``target`` (0-based) of ``n`` samples from their modes ``use`` (the target itself is never used), as the package's ``predict``: ``mean``,
        ``lower``, ``upper`` (90 %, one predictive draw per posterior draw; with the measurement error unless ``latent``) and ``sd`` ``(M_T, n)`` in data units; ``ok`` (n,):
        the sample had a source."""
        use = np.asarray(use, bool).copy()
        use[:, target] = False
        n = use.shape[0]
        mu, cO_unk, known = self._prior(X, n)
        B_T = self.model.modes[target].basis
        lam_T, sig_T = self.lam[target], self.sig2[target]
        scale = float(self.tree["modes"][target]["scale"])
        probs = [(1 - LEVEL) / 2, (1 + LEVEL) / 2]
        M = B_T.shape[0]
        mean, lower, upper, sd = (np.full((M, n), np.nan) for _ in range(4))
        ok = np.zeros(n, bool)
        for i in range(n):
            parts = [t for d, t in enumerate(terms) if t is not None and use[i, d]]
            if not parts:
                continue
            ok[i] = True
            h = sum(t[1][:, i] for t in parts)
            H = sum(t[2][:, i] for t in parts)
            rng = np.random.default_rng(self.seed)
            r = integrate_scores(h, H, mu[:, i], self.cO if known[i] else cO_unk, self.n_importance, rng=rng)
            m_T = np.einsum("spk,sk->sp", lam_T, r["mean"]) @ B_T.T
            coef = np.einsum("spk,sk->sp", lam_T, r["draw"]) + np.sqrt(sig_T) * rng.standard_normal(sig_T.shape)
            draw = coef @ B_T.T
            if not latent:
                if self.model.noise == "constant":
                    nsd = np.sqrt(self.noise["psi2"][:, target])[:, None]
                else:
                    nsd = noise_sd(draw, *(self.noise[k][:, target][:, None] for k in ("sigma0", "cv", "sharp")))
                draw = draw + nsd * rng.standard_normal(draw.shape)
            mean[:, i] = m_T.mean(axis=0) * scale
            lower[:, i], upper[:, i] = np.quantile(draw, probs, axis=0) * scale
            sd[:, i] = draw.std(axis=0) * scale
        return {"mean": mean, "lower": lower, "upper": upper, "sd": sd, "ok": ok}


def surprise(measured: np.ndarray, pred: dict) -> tuple[np.ndarray, np.ndarray]:
    """How far measured curves ``(M, n)`` are from their prediction: the root mean square over the points of z = (measured - predicted mean) / predictive SD, and the share of
    the points outside the 90 % predictive band.  About 1 and 0.1 when the measured curve is like the curves the model expects; NaN without a measurement or a prediction."""
    y = np.asarray(measured, float)
    z = (y - pred["mean"]) / np.maximum(pred["sd"], 1e-300)
    ok = np.isfinite(z)
    cnt = ok.sum(axis=0)
    rms = np.sqrt(np.where(ok, z * z, 0).sum(axis=0) / np.maximum(cnt, 1))
    out = ((y < pred["lower"]) | (y > pred["upper"])) & ok
    share = out.sum(axis=0) / np.maximum(cnt, 1)
    has = (cnt >= 3) & np.asarray(pred.get("ok", np.ones(y.shape[1], bool)), bool)
    return np.where(has, rms, np.nan), np.where(has, share, np.nan)


def n_values(Ys: list, use: np.ndarray) -> np.ndarray:
    """The measured values of every sample over the modes it uses (n,)."""
    use = np.asarray(use, bool)
    tot = np.zeros(use.shape[0])
    for d, Y in enumerate(Ys):
        if Y is not None:
            tot += np.where(use[:, d], np.isfinite(np.asarray(Y, float)).sum(axis=0), 0)
    return tot


# ----------------------------------------------------------------------------- how typical a sample is
def typical_limits(values) -> dict:
    """The 1 %, 5 % and 50 % points of the training values of the log density per value (``unusual`` below 5 %, ``outside`` below 1 %)."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size < 3:
        return {"q01": None, "q05": None, "median": None, "n": int(v.size)}
    q = np.quantile(v, [0.01, 0.05, 0.5])
    return {"q01": float(q[0]), "q05": float(q[1]), "median": float(q[2]), "n": int(v.size)}


def judge_typical(value: np.ndarray, limits: list) -> np.ndarray:
    """``inside`` (at least the 5 % point of the training samples), ``unusual`` (between the 1 % and the 5 % points), ``outside`` (below the 1 % point) or ``unknown`` (no value or
    no reference); ``limits`` one dict of ``typical_limits`` (or None) per sample."""
    out = []
    for v, lim in zip(np.asarray(value, float), limits):
        if not lim or lim.get("q05") is None or not np.isfinite(v):
            out.append("unknown")
        elif v < lim["q01"]:
            out.append("outside")
        elif v < lim["q05"]:
            out.append("unusual")
        else:
            out.append("inside")
    return np.asarray(out, dtype=str)


def reference_of(scorer: Scorer, Ys: list, X, loo: dict | None, fit_scores: np.ndarray | None) -> dict:
    """What the training samples give, computed once when the model is frozen (training data ``Ys`` per mode, data units, ``X`` the standardised covariates of the fit):

    * ``scores``: their scores through the frozen model (the reproduction check compares a re-reading through the data recipe with these, tightly);
    * ``fit_scores``: the posterior means the result published (compared within the tolerance of the score integral, ``compare_with_fit``);
    * ``typical``: per combination of modes, the log density per measured value of every training sample and its 1 %, 5 % and 50 % points.  For all the modes of the fit this is
      the leave-one-out of the fit when it was computed (``held_out``: True), otherwise, and for fewer modes, in-sample (a training sample helped to fit the model, so its value is
      a little too good, and a new sample is called unusual a little too often);
    * ``misfit`` (EEM) and ``abs_surprise`` of the training samples, for the words."""
    D = scorer.D
    terms = scorer.terms(Ys)
    full = np.ones((Ys[0].shape[1], D), bool)
    has = np.column_stack([np.isfinite(np.asarray(Y, float)).any(axis=0) for Y in Ys])
    sc = scorer.scores(terms, full & has, X)
    out = {"scores": sc["mean"], "scores_lower": sc["lower"], "scores_upper": sc["upper"], "fit_scores": None if fit_scores is None else np.asarray(fit_scores, float),
           "typical": {}}
    pats = [[True] * D] + ([[True, False], [False, True]] if D == 2 else [])
    for pat in pats:
        key = pattern_key(scorer.names, pat)
        use = has & np.asarray(pat, bool)[None, :]
        if pat == [True] * D:
            r = sc
        else:
            r = scorer.scores(terms, use, X)
        nv = n_values(Ys, use)
        vals = np.where((nv > 0) & use.any(axis=1), r["log_density"] / np.maximum(nv, 1), np.nan)
        held = False
        if pat == [True] * D and loo and not loo.get("error") and loo.get("per_value") is not None:
            vals = np.asarray(loo["per_value"], float)
            held = True
        out["typical"][key] = {"values": vals, "held_out": held, **typical_limits(vals)}
    f = scorer.mode("fluorescence")
    out["misfit"] = scorer.misfit(f, Ys[f], sc["cond"]) if f is not None else None
    a = scorer.mode("absorbance")
    if a is not None and f is not None:
        pr = scorer.predict(a, terms, has, X)
        z, share = surprise(Ys[a], pr)
        out["abs_surprise"], out["abs_outside"] = z, share
    return out


def compare_with_fit(new: np.ndarray, fit: np.ndarray, use: np.ndarray | None = None) -> dict:
    """The scores of training samples through the score integral against the posterior means of the fit, class by class (``use``: the classes to compare; empty classes are left
    out: their scores are near zero and say nothing).  Returns ``{max_log, median_log, ok, words}``: the largest and the median absolute difference of the logarithms.

    Why a tolerance and which one: the fit's posterior mean of eta_i averages the joint draws; the score integral averages, over the same draws, the mean of eta_i given the
    sample's data, with theta integrated out and the measurement-error variance taken at the basis fit of the data (a plug-in), by importance sampling.  For a training sample the
    two estimate the same quantity up to the plug-in, the Monte Carlo error of a few hundred draws, and the importance-sampling error.  The package's own test
    (``test_score_posterior_of_training_samples``) accepts a median absolute log ratio of 0.15; here the median must be below ``MEDIAN_LOG`` = 0.15 and the largest below ``MAX_LOG``
    = 0.5 (a factor of 1.65), which a correct model meets with room (see SPEC section 7) and a wrong grid, scale or class order does not."""
    a, b = np.asarray(new, float), np.asarray(fit, float)
    cols = np.arange(a.shape[1]) if use is None else np.flatnonzero(np.asarray(use, bool))
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.abs(np.log(a[:, cols]) - np.log(b[:, cols]))
    d = d[np.isfinite(d)]
    if not d.size:
        return {"max_log": None, "median_log": None, "ok": True, "words": "No class could be compared."}
    mx, md = float(d.max()), float(np.median(d))
    ok = md < MEDIAN_LOG and mx < MAX_LOG
    return {"max_log": mx, "median_log": md, "ok": ok,
            "words": f"median ratio {np.exp(md):.3f}, largest {np.exp(mx):.3f} (allowed {np.exp(MEDIAN_LOG):.2f} and {np.exp(MAX_LOG):.2f})"}


MEDIAN_LOG = 0.15
MAX_LOG = 0.5


def training_data(fit) -> tuple[list, np.ndarray | None]:
    """The training data of a fit per mode in the units of the data ``(M_d, N)``, and its standardised covariates (None without covariates)."""
    Ys = [np.asarray(m.data, float) * float(m.scale) for m in fit.modes]
    X = np.asarray(fit.X, float)
    return Ys, (X if X.ndim == 2 and X.shape[1] else None)


def abs_check(fit, infos, cov) -> dict | None:
    """Review item 16 for the training samples: the absorbance of every sample predicted from its EEM (and covariates) with the frozen draws, against the measured spectrum.
    ``{"z": (N,), "outside": (N,)}`` (``surprise``); None without the absorbance.  In-sample: the fit saw the sample's absorbance."""
    names = [i.name for i in infos]
    if "absorbance" not in names or "fluorescence" not in names:
        return None
    sc = Scorer(model_tree(fit, infos, cov, {}, [str(k) for k in range(fit.modes[0].N)]))
    Ys, X = training_data(fit)
    f, a = sc.mode("fluorescence"), sc.mode("absorbance")
    terms = sc.terms([Ys[f] if d == f else None for d in range(sc.D)])
    use = np.zeros((Ys[f].shape[1], sc.D), bool)
    use[:, f] = np.isfinite(Ys[f]).any(axis=0)
    pr = sc.predict(a, terms, use, X)
    z, share = surprise(Ys[a], pr)
    return {"z": z, "outside": share}

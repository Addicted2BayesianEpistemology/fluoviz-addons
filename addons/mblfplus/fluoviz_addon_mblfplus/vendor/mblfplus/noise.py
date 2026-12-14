"""The measurement error: a floor below a knee, a proportional noise above it, joined by a smooth maximum.

    sd(mu) = (sigma0^k + (c |mu|)^k)^(1/k),    log sd = logsumexp(k log sigma0, k log(c |mu|)) / k,

mu the noise-free signal of the pixel. It is a softmax, at temperature 1/k, of the two textbook models in log scale:
the floor sigma0 holds below the knee mu* = sigma0 / c, the proportional noise c mu above it, and k says how sharply
one passes into the other (k = 2: variance sigma0^2 + c^2 mu^2; large k: the hard maximum; k < 1: a wide middle
zone with slope between 0 and 1 on log axes). So that the gradient stays finite at mu = 0, |mu| is replaced by
m = sqrt(mu^2 + delta^2), delta = sigma0 / (100 c) (a hundredth of the knee), and the term that delta alone would add
is taken off: sd = (sigma0^k + (c m)^k - (c delta)^k)^(1/k), so that sd(0) = sigma0 exactly.

The priors come from the report "Spectral noise models" (50_fluoVizAppliedWork/05_spectral_noise_models). Fitted to its
three-term curves v = a + b mu + c^2 mu^2 over the signal range of each data type, the smooth maximum stays within 3-4 %
of them in SD, with:

- EEMs (Pontelagoscuro and Milan, raw counts and Raman units): sigma0 = 1.3 to 2.3 % of the median signal, c = 2.1
  to 4.0 %, k = 0.41 to 0.93 (the Poisson zone between floor and proportional is what makes k small);
- absorbance (Hach, three decimals): the floor is the rounding, 0.001 / sqrt(12) = 2.9e-4 AU; c = 0.34 to 0.36 %;
  k = 2 (the report's model sqrt(Delta^2/12 + (cA)^2) is exactly this form).

Each parameter has a log-normal prior centred there, wide enough to hold the spread between the data types.
"""

import numpy as np

ROUNDING_SD = 0.001 / np.sqrt(12.0)

# prior medians and log-scale SDs. floor_rel: the floor as a share of the median |value| of the mode (EEM units vary:
# counts, Raman units); floor_raw: the floor in the raw units of the mode (divided by the mode's scale).
NOISE_PRESETS = {
    "fluorescence": dict(floor_rel=0.02, floor_sd=0.5, cv=0.03, cv_sd=0.35, sharp=0.6, sharp_sd=0.5),
    "absorbance": dict(floor_raw=ROUNDING_SD, floor_sd=0.7, cv=0.0035, cv_sd=0.35, sharp=2.0, sharp_sd=0.4),
}


def noise_sd(mu, sigma0, cv, sharp):
    """The noise SD at signal mu (broadcast); the same arithmetic as the Stan programs."""
    mu, sigma0, cv, sharp = (np.asarray(x, dtype=float) for x in (mu, sigma0, cv, sharp))
    lm = 0.5 * np.log(mu * mu + (0.01 * sigma0 / cv) ** 2)
    a = sharp * np.log(sigma0)
    return np.exp((a + np.log1p(np.exp(sharp * (np.log(cv) + lm) - a) - 0.01 ** sharp)) / sharp)


def resolve_noise_priors(modes, priors=None):
    """Prior medians and log-SDs of (sigma0, cv, sharp) for every mode, in the units of the data.

    priors : None (mode 1 "fluorescence", the others "absorbance"), or a list with one entry per mode: a preset name
        or a dict that overrides some keys of a preset (``preset`` names it, default by position as above).
    Returns dict with floor_loc, floor_sd, cv_loc, cv_sd, sharp_loc, sharp_sd (arrays over modes; *_loc in logs).
    """
    D = len(modes)
    priors = [None] * D if priors is None else list(priors)
    if len(priors) != D:
        raise ValueError("noise_priors needs one entry per mode")
    out = {k: np.zeros(D) for k in ("floor_loc", "floor_sd", "cv_loc", "cv_sd", "sharp_loc", "sharp_sd")}
    for d, (m, pr) in enumerate(zip(modes, priors)):
        default = "fluorescence" if d == 0 else "absorbance"
        if pr is None or isinstance(pr, str):
            spec = dict(NOISE_PRESETS[pr or default])
        else:
            spec = dict(NOISE_PRESETS[pr.get("preset", default)])
            if "floor_raw" in pr or "floor_rel" in pr:          # a floor given one way replaces the other
                spec.pop("floor_raw", None)
                spec.pop("floor_rel", None)
            spec.update({k: v for k, v in pr.items() if k != "preset"})
        if "floor_raw" in spec:
            floor = spec["floor_raw"] / m.scale
        else:
            y = np.abs(m.data[np.isfinite(m.data)])
            floor = spec["floor_rel"] * (np.median(y) if y.size else 1.0)
        out["floor_loc"][d] = np.log(max(floor, 1e-300))
        out["floor_sd"][d] = spec["floor_sd"]
        out["cv_loc"][d] = np.log(spec["cv"])
        out["cv_sd"][d] = spec["cv_sd"]
        out["sharp_loc"][d] = np.log(spec["sharp"])
        out["sharp_sd"][d] = spec["sharp_sd"]
    return out


def basis_adequacy(modes, priors=None, tolerance=1.5):
    """Does the data basis of each mode resolve the data down to the noise? (Checked before a fit.)

    With the measurement error of this module every residual of the basis fit is read as noise, so a basis smoother
    than the narrowest band of the data inflates the proportional noise c_d (the truncation error of the basis is
    proportional to the signal, as c_d is). This compares, per mode, the root mean square of the least-squares
    residual y - B T over the observed points with the noise SD the prior medians give at the fitted signal; for an
    adequate basis their ratio is about sqrt(1 - p / M) (the share of the noise left in the residual).

    modes : FunctionalData with bases; priors : as `resolve_noise_priors`; tolerance : the ratio, relative to the
        expected one, above which the basis is reported as too smooth.
    Returns one dict per mode: ``ratio`` (residual RMS / expected noise SD), ``expected`` (sqrt(1 - p/M)),
    ``relative_residual`` (residual RMS / signal RMS, over the points above the median signal), ``p``, ``M``,
    ``informative`` (False when p is so close to M that the residual says nothing), ``adequate``.
    """
    from .data import mode_summaries
    pri = resolve_noise_priors(modes, priors)
    out = []
    for d, m in enumerate(modes):
        B, Y = m.basis, m.data
        T = mode_summaries(B, Y)[0]
        F = B @ T
        ok = np.isfinite(Y)
        r = np.where(ok, Y - F, 0.0)
        sd = noise_sd(F, np.exp(pri["floor_loc"][d]), np.exp(pri["cv_loc"][d]), np.exp(pri["sharp_loc"][d]))
        ratio = float(np.sqrt(np.sum(r[ok] ** 2) / max(np.sum(sd[ok] ** 2), 1e-300)))
        p, M = B.shape[1], m.M
        expected = float(np.sqrt(max(1.0 - p / M, 0.0)))
        big = ok & (np.abs(F) > np.nanmedian(np.abs(np.where(ok, Y, np.nan))))
        rel = float(np.sqrt(np.sum(r[big] ** 2) / max(np.sum(F[big] ** 2), 1e-300))) if big.any() else float("nan")
        informative = expected >= 0.2
        out.append({"mode": d + 1, "ratio": ratio, "expected": expected, "relative_residual": rel, "p": int(p), "M": int(M),
                    "informative": bool(informative),
                    "adequate": bool((not informative) or ratio <= tolerance * max(expected, 1e-12))})
    return out

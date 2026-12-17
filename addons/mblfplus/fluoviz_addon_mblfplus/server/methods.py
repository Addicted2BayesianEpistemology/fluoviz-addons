"""The methods paragraph of a result (for a report) and its references.  Only published works are cited (the report the models come from is not published yet)."""
from __future__ import annotations

REF_STAN = "B. Carpenter et al. (2017). Stan: a probabilistic programming language. Journal of Statistical Software 76(1)."
REF_NUTS = ("M. D. Hoffman and A. Gelman (2014). The No-U-Turn sampler: adaptively setting path lengths in Hamiltonian Monte Carlo. Journal of Machine Learning Research 15, "
            "1593–1623.")
REF_MGP = "A. Bhattacharya and D. B. Dunson (2011). Sparse Bayesian infinite factor models. Biometrika 98(2), 291–306 (the multiplicative gamma process shrinkage prior)."
REF_LKJ = ("D. Lewandowski, D. Kurowicka and H. Joe (2009). Generating random correlation matrices based on vines and extended onion method. Journal of Multivariate "
           "Analysis 100(9), 1989–2001 (the LKJ prior).")
REF_RHAT = ("A. Vehtari, A. Gelman, D. Simpson, B. Carpenter and P.-C. Bürkner (2021). Rank-normalization, folding, and localization: an improved R-hat. Bayesian Analysis "
            "16(2), 667–718.")
REF_HARSHMAN = ("R. A. Harshman (1970). Foundations of the PARAFAC procedure: models and conditions for an 'explanatory' multi-modal factor analysis. UCLA Working Papers in "
                "Phonetics 16, 1–84.")
REF_BRO = "R. Bro (1997). PARAFAC. Tutorial and applications. Chemometrics and Intelligent Laboratory Systems 38(2), 149–171."
REF_MURPHY = ("K. R. Murphy, C. A. Stedmon, D. Graeber and R. Bro (2013). Fluorescence spectroscopy and multi-way techniques. PARAFAC. Analytical Methods 5, 6557–6566.")
REF_LAKOWICZ = "J. R. Lakowicz (2006). Principles of Fluorescence Spectroscopy, 3rd edition. Springer, New York (Kasha's rule and the Kasha-Vavilov rule)."

REF_DEBOOR = ("C. de Boor (1974). Good approximation by splines with variable knots. II. In: Conference on the Numerical Solution of Differential Equations, Lecture "
              "Notes in Mathematics 363, Springer, Berlin, 12–20 (equidistribution: the best placement of the points for a given number).")
REF_GP = "C. E. Rasmussen and C. K. I. Williams (2006). Gaussian Processes for Machine Learning. MIT Press, Cambridge (the marginal likelihood of a Gaussian process, chapter 5)."
REF_LEONARD = "T. Leonard (1978). Density estimation, stochastic processes and prior information. Journal of the Royal Statistical Society B 40, 113–146."
REF_LENK = "P. J. Lenk (1991). Towards a practicable Bayesian nonparametric density estimator. Biometrika 78, 531–543."
REF_REML = "H. D. Patterson and R. Thompson (1971). Recovery of inter-block information when block sizes are unequal. Biometrika 58, 545–554."


def references(pl: dict) -> list[str]:
    m = pl.get("model") or {}
    out = [REF_STAN, REF_NUTS, REF_MGP, REF_LKJ, REF_RHAT]
    if any(((g.get("choice") or {}).get("kernel_source") == "chosen" or (g.get("choice") or {}).get("lengths_source") == "fitted") for g in pl.get("grid") or []):
        out.append(REF_GP)
        if any((g.get("choice") or {}).get("scale") == "latent" for g in pl.get("grid") or []):
            out += [REF_LEONARD, REF_LENK, REF_REML]
    if any((g.get("points") or {}).get("method") == "adaptive" for g in pl.get("grid") or []):
        out.append(REF_DEBOOR)
    if m.get("kind") == "bfp":
        out += [REF_HARSHMAN, REF_BRO, REF_MURPHY]
        if m.get("link") == "kasha" and len(pl.get("grid") or []) > 1:
            out.append(REF_LAKOWICZ)
    return out


def _f(x, d=3) -> str:
    try:
        return f"{float(x):.{d}g}"
    except (TypeError, ValueError):
        return "?"


KERNEL_NAMES = {"se": "squared-exponential", "matern52": "Matern 5/2", "matern32": "Matern 3/2", "exp": "exponential"}


def _choice_words(ch: dict, ls: str) -> str:
    """How the kernel and the length-scales of a basis were chosen (1.2.0; nothing for a model of an older version)."""
    if not ch:
        return ""
    k, l = ch.get("kernel_source"), ch.get("lengths_source")
    if ch.get("scale") == "latent" and (k == "chosen" or l == "fitted"):
        what = ("the kernel chosen among the squared-exponential, Matern 5/2, Matern 3/2 and exponential kernels, and its length-scales fitted" if k == "chosen" and l == "fitted"
                else "the kernel chosen among the squared-exponential, Matern 5/2, Matern 3/2 and exponential kernels at the given length-scales" if k == "chosen"
                else "the length-scales fitted")
        return (f" ({what}, by maximum marginal likelihood of the logarithms of the samples, which the model writes as normalised exponentials of the process "
                "(Leonard 1978; Lenk 1991): each sample's logarithm taken as a latent log-shape plus a constant of its own, integrated out by restricted maximum "
                "likelihood (Patterson and Thompson 1971), with the measurement error the noise priors expect carried through the logarithm by the delta method and "
                "values below three times it left out)")
    if k == "chosen" and l == "fitted":
        return (" (the kernel chosen among the squared-exponential, Matern 5/2, Matern 3/2 and exponential kernels, and its length-scales fitted, by maximum marginal "
                "likelihood of the samples as they are, each on the points it has)")
    if k == "chosen":
        return " (the kernel chosen among the squared-exponential, Matern 5/2, Matern 3/2 and exponential kernels by maximum marginal likelihood at the given length-scales)"
    if l == "fitted":
        return " (the length-scales fitted by maximum marginal likelihood of the samples as they are, each on the points it has)"
    if k == "default" or l == "default":
        return " (too few samples to fit the kernel: the default kernel and length-scales)"
    return ""


def _points_words(g: dict, gstep: dict) -> str:
    """How the points of a measurement were taken (1.3.0; the spacings of the request for a model of an older version)."""
    pt, two = g.get("points") or {}, g.get("name") == "fluorescence"
    n, method = g.get("n_points"), pt.get("method") or "steps"
    if method == "steps" or not pt:
        if two:
            return f"at {n} points about {_f(gstep.get('em_step', 10))} nm (emission) by {_f(gstep.get('ex_step', 10))} nm (excitation) apart"
        return f"every {_f(gstep.get('abs_step', 10))} nm ({n} wavelengths)"
    sp, c = pt.get("spacing") or [], pt.get("counts") or []
    where = (f"{c[0]} emission by {c[1]} excitation wavelengths, on average {_f(sp[0])} nm by {_f(sp[1])} nm apart" if two and len(c) > 1 and len(sp) > 1
             else f"on average {_f(sp[0] if sp else 0)} nm apart")
    unit = "points of the domain in the ranges" if two else "wavelengths in the range"
    if method == "all":
        return f"at all {n} {unit}" if two else f"at all {n} {unit}"
    share = f"{n} of the {pt.get('n_total')} {unit} ({100 * float(pt.get('share') or 0):.3g} %; {where})"
    if method == "even":
        return f"at {share}, evenly spread"
    return (f"at {share}, placed along each axis by equidistribution of the error of linear interpolation of the samples, weighted by their expected measurement error, "
            "so that the points are closer where the samples bend (de Boor 1974)")


def _rule_words(ch: dict) -> str:
    tr = (ch or {}).get("truncation") or {}
    if tr.get("source") == "rule":
        return (f"; the smallest number leaving out at most {100 * float(tr.get('delta', 0.001)):.2g} % of the eigenvalue sum, the relative prior expected squared "
                "truncation error of the latent functions")
    if tr.get("source") == "given":
        return "; the number of functions given"
    if tr.get("source") == "samples":
        return (f"; more than the {tr.get('rule')} that leave out at most {100 * float(tr.get('delta', 0.001)):.2g} % of the eigenvalue sum of the latent log-shapes: "
                "the fewest with which the projection of every sample on the basis leaves a residual within the measurement error the noise priors expect")
    if tr.get("source") == "cap":
        return f"; stopped at the largest number allowed, {tr.get('needed')} would have left out at most {100 * float(tr.get('delta', 0.001)):.2g} %"
    return ""


def methods_text(r) -> str:
    pl = r.payload or {}
    pr = r.params or {}
    m = pl.get("model") or {}
    grid = pl.get("grid") or []
    data = pl.get("data") or {}
    ver = pl.get("versions") or {}
    s = pl.get("sampler") or {}
    diag = pl.get("diagnostics") or {}
    inp = pr.get("input") or {}
    gstep = inp.get("grid") or {}
    bfp = m.get("kind") == "bfp"
    n = data.get("n_samples", "?")
    what = " and the absorbance spectra" if len(grid) > 1 else ""
    soft = (f"(FluoViz {ver.get('fluoviz') or '?'}, add-on mblfplus {ver.get('addon') or '?'}, packages mblfplus {ver.get('mblfplus') or '?'} and bfp "
            f"{ver.get('bfp') or '?'}, CmdStan {ver.get('cmdstan') or '?'})")
    txt = (f"{'A Bayesian PARAFAC with non-negative classes (BFP)' if bfp else 'A Bayesian model of non-negative latent classes of free shape (MvtBLF+)'} was fitted "
           f"{soft} to the EEMs{what} of {n} samples on their raw, non-negative scale. ")
    parts = []
    for g in grid:
        ls = ", ".join(f"{_f(x)}" for x in g.get("lengthscales") or [])
        ch = g.get("choice") or {}
        kern = KERNEL_NAMES.get(ch.get("kernel") or "se", "squared-exponential")
        how = _choice_words(ch, ls)
        if g.get("name") == "fluorescence":
            kind = (f"a tensor-product basis of one-dimensional {kern} Gaussian-process eigenfunctions along the emission and the excitation"
                    if g.get("basis") == "tensor" else f"a {kern} Gaussian-process eigenbasis (separable kernel)")
            parts.append(f"the EEMs were taken, not averaged, {_points_words(g, gstep)}, with {kind} of length-scales {ls} nm{how} "
                         f"({g.get('n_basis')} functions keeping {100 * float(g.get('captured') or 0):.2f} % of the prior variance{_rule_words(ch)})")
        else:
            parts.append(f"the absorbance spectra were taken {_points_words(g, gstep)}, with a {kern} basis of length-scale "
                         f"{ls} nm{how} ({g.get('n_basis')} functions keeping {100 * float(g.get('captured') or 0):.2f} % of the prior variance{_rule_words(ch)})")
    if parts:
        txt += "As the data of the model, " + "; ".join(parts) + "; every measurement was divided by the root mean square of its data. "
    if bfp:
        txt += ("Every fluorescent class was an emission spectrum times an excitation spectrum, each a log-Gaussian process (the trilinear model of PARAFAC; Harshman 1970, "
                "Bro 1997, Murphy et al. 2013)")
        if m.get("link") == "kasha" and len(grid) > 1:
            txt += (", and the absorbance spectrum of every class was proportional to its excitation spectrum (the Kasha-Vavilov rule; Lakowicz 2006), with an apparent "
                    "quantum yield per class")
        if m.get("slack"):
            txt += f"; a smooth multiplicative slack (half-normal scale {_f((m.get('bfp') or {}).get('slack_scale', 0.25))}) allowed a departure from a product"
        if m.get("deviation"):
            txt += f"; a smooth deviation h from the Kasha-Vavilov rule (half-normal scale {_f((m.get('bfp') or {}).get('h_scale', 0.25))}) was allowed"
        txt += ". "
    else:
        txt += ("Every class was a non-negative surface of free shape over the EEM (a log-Gaussian process on the basis)"
                + (", with a non-negative absorbance spectrum" if len(grid) > 1 else "") + ". ")
    if m.get("n_dark"):
        txt += f"{m['n_dark']} dark class(es) had an absorbance spectrum and no fluorescence. "
    use = pl.get("use") or {}
    pri = m.get("priors") or {}
    txt += (f"Up to {m.get('K')} fluorescent classes were allowed; their sizes had a multiplicative gamma process prior (Bhattacharya and Dunson 2011), which shrinks "
            f"the classes the data do not need: {use.get('text', '').rstrip('.') or 'see the result'}. The scores were log-normal with an LKJ prior (shape "
            f"{_f(pri.get('lkj_eta', 2))}) on the correlation of the classes")
    cov = data.get("covariates")
    if cov:
        cats = cov.get("categories") or {}
        nums = [lab for k, lab in zip(cov.get("keys") or [], cov.get("labels") or []) if k not in cats]
        bits = []
        if nums:
            bits.append(f"the numeric covariates {', '.join(nums)} (standardised; each effect reported as the ratio of the scores between the 10th and the 90th percentile)")
        for k, c in cats.items():
            if c.get("coding") == "sum":
                bits.append(f"the category {c.get('label', k)} with sum-to-zero codes over its levels {', '.join(c.get('levels') or [])} (each level reported against the "
                            "average of the levels)")
            else:
                bits.append(f"the category {c.get('label', k)} as 0 / 1 indicators of its levels against the reference level {c.get('reference')} (each level reported as the "
                            "ratio of the scores to the reference)")
        txt += (", and their logarithms depended linearly on " + "; ".join(bits) + ". Every ratio is given next to the range of that ratio over the solutions the data cannot "
                "tell apart (the feasible set of a non-negative factorisation)")
    txt += ". "
    if m.get("noise") == "constant":
        txt += "The measurement error had one standard deviation per measurement, learned from the data. "
    else:
        txt += ("The standard deviation of the measurement error was the smooth maximum of a floor and a proportional part, sd(mu) = (sigma0^k + (c |mu|)^k)^(1/k), "
                "with its three parameters per measurement learned from the data under log-normal priors")
        npri = m.get("noise_priors") or {}
        fl, ab = npri.get("fluorescence") or {}, npri.get("absorbance") or {}
        if fl:
            txt += (f" (fluorescence: floor {100 * float(fl.get('floor_rel', 0.02)):.2g} % of the median signal, c = {_f(fl.get('cv'))}, k = {_f(fl.get('sharp'))}"
                    + (f"; absorbance: floor {_f(ab.get('floor_raw'))} AU, c = {_f(ab.get('cv'))}, k = {_f(ab.get('sharp'))}" if len(grid) > 1 else "") + ")")
        txt += ". "
    rh = diag.get("max_rhat")
    txt += (f"The posterior was sampled with the No-U-Turn sampler of Stan (Hoffman and Gelman 2014; Carpenter et al. 2017): {s.get('chains')} chains of {s.get('warmup')} "
            f"warm-up and {s.get('draws')} kept iterations (target acceptance {s.get('adapt_delta')}, seed {ver.get('seed', pr.get('seed', '?'))}); {s.get('keep', '?')} draws "
            f"were kept for the summaries. The classes were aligned across draws by the congruence of their loadings. Convergence was checked with the rank-normalised split "
            f"R-hat and the bulk and tail effective sample sizes (Vehtari et al. 2021): largest R-hat {_f(rh, 4)}, {int(diag.get('n_divergent') or 0)} divergent "
            "transitions. All intervals are 90 % credible intervals. ")
    txt += "Other prior settings: " + ", ".join(f"{k} = {_f(v)}" for k, v in pri.items()) + "."
    return txt

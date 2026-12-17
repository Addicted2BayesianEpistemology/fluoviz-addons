# Add-on `mblfplus`: non-negative latent classes (MvtBLF+ and BFP)

## 1. What it is

One page, **Non-negative latent classes** (Experimental methods), that fits the two Bayesian models of the report "Bayesian factor models for EEMs: theory"
to the EEMs of the included samples, on their raw, non-negative scale:

* **MvtBLF+**: every class is a non-negative surface of free shape over the EEM (a log-Gaussian process on a basis), and with the absorbance a non-negative
  spectrum; the scores of the samples are log-normal, with covariates on the log-scores and a correlation between classes.
* **BFP** (Bayesian PARAFAC): every class is an emission spectrum times an excitation spectrum; with the absorbance, the excitation spectrum is linked to the
  class's absorbance (Kasha's rule, `link: "kasha"`; then the class has an apparent quantum yield), or left free; optional **dark classes** (absorbance
  without fluorescence), a **slack** (a smooth departure from a product of spectra, scale sigma_r per class) and, with the Kasha link, a **deviation h** from
  Kasha's rule (`deviation: true`): the absorbance of class k is its excitation spectrum times exp(-h_k) over its yield (`eps_k = v_k e^{-h_k} / phi_k`, as
  bfp.stan; h > 0 = less absorbance than the excitation spectrum says), h_k = sigma_h Phi_h z_h_k a smooth curve over the
  absorbance wavelengths, one per class (not per sample), sigma_h one scale for all classes.

The measurement error is the **smooth maximum** of a floor and a proportional part, sd(mu) = (sigma0^k + (c |mu|)^k)^(1/k), with its three parameters per
measurement learned from the data and log-normal priors set from measured instrument noise (fluorescence: floor 2 % of the median signal, c = 0.03, k = 0.6;
absorbance: floor the rounding of the instrument, 2.9e-4 AU, c = 0.0035, k = 2), or a constant variance. Since 1.1.0 the medians and log-SDs of these
priors can be set per measurement (`model.noise_priors`), defaults equal to `mblfplus.NOISE_PRESETS`.

The numerics are the packages `mblfplus` and `bfp` (the simplified implementation of the report), vendored in `fluoviz_addon_mblfplus/vendor/` unchanged.

## 2. From the project to the models (`core/data.py`, `server/prep.py`)

* The EEMs as the Functional PCA reads them (scatter removed as in the project, no pre-treatment), the pixels observed in at least `min_coverage` of the
  samples (default 0.5, from 0.05 to 1; 1.1.0: a field of the request, set in step 2 of the page). With `em_range` / `ex_range` (1.1.0) only the
  wavelengths inside those ranges are kept before the grid is picked (`core/data.kept_axes`); fewer than 2 wavelengths along an axis is refused in words.
* **The points** (1.3.0, `core/points.py`; `input.points` `{eem, abs, eem_share, abs_share}`): per measurement, `all` (every point of the domain in the
  ranges), `even` (a share, at wavelengths evenly spread along every axis), `adaptive` (the same share, closer where the samples bend), or `auto` (the
  default: all the data up to `AUTO_POINTS` = 500 EEM points / 250 absorbance wavelengths, else `adaptive` with that many). The user gives the share; the
  code works out the counts per axis and the mean spacing in nm and returns them (`points` `{method, asked, n_points, n_total, share, spacing, counts}`,
  also saved in `grid[].points`). The points stay a **product grid** at the domain's pixels (a set of emission x a set of excitation wavelengths) so the
  result images, the tensor basis, saved models and the PARAFAC comparison hold; they are **taken, never averaged** (an average has a smaller noise
  variance and the noise model, made for single pixels, would not hold).
  * `adaptive` is de Boor's equidistribution (de Boor 1974; Carey and Dinh 1985 for the bilinear case): the error of linear interpolation over an
    interval of width h is about h^5 f''^2 / 120, so for a given number of points the total error is smallest with the density rho proportional to
    a^(1/5), a = the mean over the samples (and over the other axis) of f''^2 / sigma^2, sigma^2 = floor^2 + (cv y)^2 the expected measurement error
    (the medians of the noise priors: EEM floor = floor_rel x the median positive signal, cv 0.03; absorbance floor 2.9e-4, cv 0.0035). f'' is a
    second difference over the stride the share would give evenly, minus what the noise alone gives, clipped at 0. A quarter of the density is spread
    evenly (`EVEN_SHARE`), the first and last wavelengths are kept, the wavelengths are the quantiles of the cumulative density. On the EEM the points
    are split between the axes where the error is smallest, n_em / n_ex = (A_em / A_ex)^(1/4), A = (integral of a^(1/5))^5, then the counts are
    scanned to match the share of the domain's points. `/domain` returns the bend and density along every axis (`curves`).
  * **Too many points is shown, not hidden**: the limit of the basis (2500 with the GP basis, 8000 with the tensor-product basis, below) is a
    problem of step 2 that names the remedies; the time of a fit is estimated (`server/cost.py`, below) and shown with a warning beyond 2 h and 12 h.
  * **Requests of earlier versions** (`input.grid` and no `input.points`) read as `steps`: the points of the instrument's grid about `em_step` x
    `ex_step` (and `abs_step`) nm apart, exactly as before, and the kernel is chosen on those points as before, so they give the same basis. Their
    `to_dict` keeps `grid`. A request with `points` writes no `grid`.
* The absorbance (optional) cleaned like the Corrections page, in its range (default: the excitation range), its wavelengths taken as above. A sample
  without a spectrum is left out when the absorbance is used.
* **The kernel is chosen on all the data in the ranges** (1.3.0, with `all`/`even`/`adaptive`/`auto`), whichever points are kept: crowded points
  would otherwise pull the length-scales shorter. The basis is then computed on the kept points with their quadrature weights, so the share of the
  prior variance it keeps does not depend on their density. The semivariogram view uses the same data (`ModeInfo.choice_data`).
* **The time of a fit** (`server/cost.py`): seconds = overhead + rate x samples x points x classes (K + dark) x (warm-up + kept iterations), the
  chains in parallel. The rate is the median over the project's last 5 mblfplus fits (from their `seconds`, sizes and sampler), else a reference
  (6.6e-5 s, overhead 12 s, from QUICK fits of the test data on the fine grid on a 24-thread desktop: 81 points 76 s, 302 points 251 s). The
  answer `{seconds, low, high (x0.5, x2), values, calibration: {rate, overhead, source, n}, level, long, very_long}` is in `/domain` and `/check`;
  the page recomputes it with the classes and sampler of step 4.
* Every mode is divided by the root mean square of its data (the priors know the scale).
* **The basis**: the eigenfunctions of a Gaussian process with the quadrature weights of the grid, a separable kernel with one length-scale per axis,
  as many as keep 99.9 % of the prior variance, at most 60 (EEM) / 25 (absorbance). Up to 1.1.0 the kernel was the squared exponential with given
  length-scales (default 30 nm emission, 20 nm excitation, 30 nm absorbance); since 1.2.0 the data choose it (next item).
* **The basis chosen from the data** (1.2.0; `core/gpchoice.py`), separately for the EEM and the absorbance:
  * **Code reused, not copied.** The kernels (`KERNELS`, `kernel_points`), the eigenproblem (`gp.kl_eigen`, dense, on the points of the mode with the
    model's own quadrature weights; `gp.axis_kl` for the axes of the tensor basis), the domain (`Domain`, `coarsen`) and the start of the search
    (`hyper.variogram_estimate`) are FluoViz's Functional PCA code, the code the add-ons mblf, autoencoders and som build their bases with (FluoViz
    1.3.2, unchanged since). Not reused: `hyper.ml_estimate`, which keeps only the pixels observed in every sample (with a minimum coverage of 0.5 and
    per-sample cut-out regions that can be most of the domain); and the vendored `mblfplus.fit_gp`, which is isotropic and knows two kernels.
  * **Kernel properties by maximum marginal likelihood**, every sample on the points it has: the samples as they are (not centred: the models have no
    mean function, the basis must carry the curves themselves, and the fitted amplitude is then the scale of the latent functions of theorem D.1; centring
    as the Functional PCA does moved the length-scales by a few per cent on the test data) are independent draws `y_i ~ N(0, a K(lengths) + s2 I)` on their observed points. Samples with the same observed points share one eigendecomposition of
    `K` on those points, so for fixed length-scales the amplitude `a` and the noise `s2` are found at once (L-BFGS with the exact gradient); the
    length-scales by Nelder-Mead on their logs (at most 60 evaluations per kernel), between the spacing of the points and twice their extent, from the
    variogram estimate. On a coarse copy of the points (`Domain.coarsen`, at most `TARGET` = 400). At most `MAX_PATTERNS` = 10 groups of samples with
    different observed points (one eigendecomposition each per evaluation); samples in smaller groups are left out of the choice only, said in a note.
    A fitted length-scale at an end of the range searched gets a note.
  * **The kernel** is the candidate of FluoViz's set (`se`, `matern52`, `matern32`, `exp`) with the highest maximised log-likelihood; all have the same
    parameters (the length-scales, `a`, `s2`), so the likelihoods compare directly (as AIC or BIC would). Every candidate is reported with its length-scales
    and its difference to the best.
  * **The number of functions** by the truncation rule of Ursino, Epifani and Trovo ("A Bayesian latent factor approach for multimodal functional data",
    section 3.5 and theorem D.1 of the supplementary material; not yet published, so not cited in the methods paragraph): with the kernel, the grid and
    the weights fixed, the share of the eigenvalue sum left out by `p` functions, `sum_{j>p} xi_j / sum_{j<=r} xi_j`, equals the ratio of the prior expected
    squared truncation error of the latent function (in the weighted norm) to its prior expected squared norm, and no other `p`-dimensional subspace has
    a smaller error. So `p` = the fewest functions that keep at least `1 - delta` of the eigenvalue sum, `delta = 1 - energy` (default 0.001, the paper's
    simulations), one share per measurement (`energy` for the EEM, `energy_abs` for the absorbance; a request of 1.1.0 with one `energy` uses it for
    both); the denominator is the trace of `W^1/2 K W^1/2` (`sum w_j k(0)`, all `r` directions), not the sum of the eigenvalues computed. The paper
    says the rule controls the prior approximation error on the points, not the posterior error of a prediction; the help says it too. `max_basis` still
    caps it (`source: cap`, with `needed`), and the one-click raise is unchanged. A test draws `h = B_r z` and checks the theorem numerically.
  * **The views** (`gpchoice.views`, in `/basis-preview` `views`, drawn by `web/components/PlusBasisViews.js` under What the data chose; the candidates from `/check`): to judge
    the choice by eye, per measurement: the log-likelihood of every candidate against the best; the empirical semivariogram of the samples along every axis
    (FluoViz's `hyper.empirical_variogram` given `[Y; -Y]`, whose mean is zero, so the samples stay uncentred like the likelihood) with `s2 + a (1 - k(h / length))` of
    every fitted candidate; 3 draws `sqrt(a) B z` of the fitted process in the basis used (seed 0) next to the smallest, a middle and the largest sample; the share of the
    prior variance left out against the number of functions (`ModeInfo.spectrum`, kept for the page, not saved with a fit) with delta and the noise level `s2 / a`; every
    sample's RMS residual after the least-squares fit of the basis on its observed points over `s sqrt((m - n) / m)`. A given kernel with given length-scales still has
    its amplitude and noise fitted (one evaluation), so the views and the noise check follow every override. Tests: `test_the_views_of_the_choice` (the semivariogram by
    hand, the draws' scale, the rule on the curve, the residual of a sample in the span of the basis and of one with noise) and `test_the_views_follow_every_override`.
  * **The truncation error against the noise** (`gpchoice.noise_check`; a check, never applied by itself). The same theorem gives the absolute prior
    expected squared error per point, `alpha sum_{j>p} xi_j` (the weights sum to one). With `alpha` estimated by the fitted amplitude `a` and the noise by
    the fitted `s2`, `choice.noise` = `{error_sd, noise_sd, above_noise, delta_noise}`, `delta_noise` = `s2 / a` rounded down to one significant figure
    (at least 1e-5). When the error is above the noise and the rule set the size, `/check` returns a `suggest` entry `{key: energy | energy_abs, value:
    1 - delta_noise, text}` and the sentence of the choice says it; the page offers it in one click, like the raise. Why: the absorbance of the test data
    (noise 2.9e-4 AU, curves of about 0.05 AU) gets a fitted length-scale of 46 nm, and at delta = 0.1 % its 5 functions leave out about 1e-3 AU, so the
    basis check called it too smooth (residual 1.9 times the noise); at the offered 0.004 % it has 7 functions and the check passes (ratio 0.75 against
    0.75 expected). The EEM of the same data is well below its noise (8e-3 against 3.3e-2). The default stays the paper's 0.1 %: the rule is the paper's,
    the comparison with the noise only advises.
  * **Overrides.** `kernel` / `abs_kernel` (`auto` or a kernel), `lengths` / `abs_lengths` (`auto` or `given`: the numbers `em_lengthscale`, ...),
    `n_basis` / `n_basis_abs` (null = the rule, or a number). The kernel alone can be chosen at given length-scales. A request of 1.1.0 (a length-scale
    given and none of the four choices) reads as before: `se`, given.
  * **Small data sets.** Fewer than `MIN_SAMPLES` = 4 samples with data: the given (default) kernel and length-scales, with a note. The caps of the
    numbers of functions stay, so short fitted length-scales cannot make a fit explode.
  * **Cost**: on the test data (24 samples, 302 EEM points) the four kernels take about 1.5 s; the absorbance a fraction of that; the prepared data are
    cached, so `/check`, `/basis-preview` and the fit share it.
  * **Where it shows.** `ModeInfo.choice` = `{kernel, lengths, kernel_source, lengths_source, candidates, n_samples, n_points, left_out, notes,
    truncation: {rule, n, source, captured, left, needed, delta}}`, in `/check` `modes[].choice` with a sentence per mode (`chosen`), in the payload
    (`grid[].choice`; a model of 1.1.0 has none and reads as before), the diagnostics export, the methods paragraph (with Rasmussen and Williams 2006 for the
    marginal likelihood) and the tab Basis of step 8.
  When the cap binds, the check reports how many functions would be `needed` and `/check` returns a `suggest` entry (`{key: max_basis | max_basis_abs,
  value, text}`); the page offers a one-click raise (never automatic; at most 120).
* **The basis chosen on the scale the model uses** (1.4.0; `core/latent.py`, `gpchoice._choose_latent`, `basis.scale` = `latent`, the default). The model never
  draws a class from the process on the data scale: `f_dk = kappa exp(Bl a) / int exp(Bl a)` with `Bl = latent_basis(B)` (centred with the weights, unit prior
  variance) and `amp` (prior median `amp_median` = 2, log-SD 0.5) on the log scale; a sample is `sum_k eta_ik P f_dk`, observed as `B theta`. Up to 1.3.0 the
  choice treated the raw samples as `y_i ~ N(0, a K + s2 I)`: kernel, length-scales, `a`, the views and the truncation check were on the wrong scale. Now:
  * **Estimator** (log-Gaussian / logistic Gaussian process view of a density, Leonard 1978, Lenk 1991): `z_i = log y_i` where `y_i >= MIN_SNR` (3) times its
    measurement error, with the delta-method variance `v = sd^2 / y^2` (`sd` = `mblfplus.noise.noise_sd` at the medians of the noise priors: floor, cv,
    sharpness; the EEM floor is the share of the median |value| of the model's points, as the package sets it). `z_i ~ N(c_i 1, A Kt + s2 I + diag(v_i))`,
    `Kt` the kernel centred with the weights (the latent basis is centred: a constant is the size of a class, not its shape) divided by `nu = 1 - w'Kw`,
    so that `A` is the amplitude of `Bl a` in the units of `amp^2`. Each `c_i` (the size of the sample) is integrated out under a flat prior (REML, Patterson
    and Thompson 1971). Missing points get variance 1e8, so one batched Cholesky serves every sample. Nelder-Mead on the log lengths, `log A`, `log s2`
    (at most 240 evaluations per kernel), from the variogram estimate of `[Z; -Z]` after centring each sample; a coarse copy of at most 150 points, at most
    40 samples spread by size. The kernel with the highest REML log-likelihood is kept. `latent_amp = sqrt(A)` is shown next to the prior's median; not
    passed to the model.
  * **Assumption, said in the help**: a sample is a mixture, and `log sum_k` is a smooth maximum of the class log-shapes: where one class dominates the
    sample's log is that log-shape plus a constant, where they overlap it is a little broader. The length-scales are at worst slightly long. Tests:
    `test_latent_recovers_lengths` simulates log-shapes `amp Bl z` from the prior (se, Matern 5/2, Matern 3/2, a 2-D se), with sizes and the model's noise,
    and recovers the kernel and the length-scales within 15 %.
  * **The number of functions, two roles of one basis.** The latent role: theorem D.1 on the log-shapes, the fewest functions that leave out at most
    `delta` of the eigenvalue sum (unchanged). The observation role, `y ~ B theta`, is linear, so it stays on the data scale: `gpchoice.resolve_count` finds
    the fewest functions with which the least-squares residual of every sample (nested QR, at most 10 patterns of observed points) is within the test of
    `mblfplus.basis_adequacy` (RMS residual over the noise SD the priors give at the fitted values, at most `1.5 sqrt(1 - n / M)`, here times `MARGIN`
    = 0.97 because the check after the domain sees more samples). `n = max(rule, resolve)`, capped by `max_basis` (`source` `samples` or `cap`, with
    `needed`; `truncation.resolve` keeps the curve). A given number of functions is used as given. Why not a check on prior shapes: a simulation of class
    shapes from the prior (amp 2) needed more than 180 functions for the EEM, because the prior lets a class be much sharper than any sample of the test
    data (fitted latent amplitude 1.5 for the EEM, 0.7 for the absorbance); the real samples are what the observation basis must resolve.
  * **The truncation against the noise** (latent): the delta method, `delta f = f delta g`: `amp_median^2 left mean(y^2)` per point against the mean
    measurement-error variance at the same values; `delta_noise = noise^2 / (amp^2 mean(y^2))`, rounded down, in [1e-5, 0.1]. Advisory as before.
  * **Views** on the same scale: the semivariogram of `log y` (a sample's size drops out of the differences) with `s2 + mean v + (A / nu)(1 - k)`; the draws
    are prior class shapes `exp(amp Bl z) / sum w exp(amp Bl z)` with `amp` from its prior (`gpchoice.shape_draws`, non-negative, unit weighted sum),
    next to samples divided by their weighted sum; the residuals stay on the data scale (linear) over the noise the priors give at the fitted values.
  * **Legacy**: a basis group that names any setting but not `scale` (every request and saved model before 1.4.0) reads as `scale: data` and gives the
    1.3.0 basis exactly (the page says so, with a button to choose on the log-shapes). `input_key` includes `amp_median` only for the latent scale.
  * **On the test data** (24 samples; 1.3.0 -> 1.4.0, coarse points): EEM se 47.0 x 37.7 nm, 31 functions -> Matern 5/2 153 x 114 nm, rule 14, 60
    functions to resolve the samples (the cap; `/check` offers 65), adequacy 1.38 -> 1.31; absorbance se 45.7 nm, 5 functions -> se 62.4 nm, rule 4, 7
    functions, adequacy 1.86 (too smooth) -> 0.91. `/check` takes about 2 s instead of about 11 s.
* **The basis of the EEM** (`input.eem_basis`, 1.1.0, review item 25; `core/data.TensorBasis`):
  * `gp` (default): the eigenfunctions above, from the eigendecomposition of an M x M matrix on the points of the grid (hence the 2500-point limit);
  * `tensor`: products of one-dimensional eigenfunctions of the same squared-exponential kernel along the emission and along the excitation (trapezoid weights,
    `mblfplus.GPBasis` on each axis), sorted by the product of their eigenvalues, as many as keep `energy` of the variance, at most `max_basis`, evaluated
    at the points of the grid. The kernel is separable, so on the full rectangle these products are the Karhunen-Loeve basis (B B' equals the kernel;
    tested). The EEM has no points below the scatter lines, and there the products are neither orthogonal nor independent; a first version used them as
    they were and a real BFP fit mixed badly (R-hat 2.8 against 1.2 for the GP basis with the same settings). So a pool of the leading products (at most
    400, enough for all but 1e-6 of the variance) is rotated into the eigenbasis of the kernel on the points with their quadrature weights
    (`W^1/2 F = U s V'`, basis `F V`, eigenvalues `s^2`, cost M q^2): the result is orthogonal on the domain and matches the GP basis on the points (tested:
    B B' agrees within 2 %, the same number of functions). Nothing of size M x M is decomposed, so the grid may be denser: at most
    `MAX_PIXELS_TENSOR` = 8000 points. Since 1.2.0 the one-dimensional eigenfunctions are those of the chosen kernel (`gp.axis_kl`), and the truncation
    on the domain uses the trace of the kernel with the weights as the total (before, the sum of the eigenvalues of the pool, a hair smaller). The limit is set by the Stan data, not the basis: the engine writes three arrays of size D x M x p (the basis, the
    latent basis and the projection) and the pixel-wise likelihood costs time in proportion to M, so 8000 points with 60 functions is about 8 times the
    data and time of a 1000-point fit;
  * the package takes the basis as a matrix (`FunctionalData.set_basis`), so no change to the packages was needed; a saved model stores the matrix, so it
    applies a tensor basis unchanged; `grid[].basis` in the payload names it, and `/check` returns `eem_basis` `{value, label, words, max_points, n_points,
    n_basis}`;
  * **FPCA of the samples is not offered.** In both models a class is the exponential of a latent surface in the span of the basis (`latent_basis`), so the
    basis must describe log-surfaces, not the data. The eigenfunctions of an FPCA of the samples are close to zero wherever the samples have little signal,
    so every class would be held to the same value (a floor) there, whatever its shape; the FPCA has few functions; and it would take whole shapes from
    the data (in the prior and in the likelihood). Since 1.2.0 the GP and tensor bases take a few numbers from the data (the kernel and its length-scales:
    empirical Bayes, as the paper's simulations do), not shapes; given values make them priors that do not see the data, as before.
* **The basis check** (`mblfplus.basis_adequacy`): the residual of the least-squares basis fit against the noise the priors expect. A basis smoother than
  the narrowest band makes the residual look like proportional noise and inflates it; the check says so before the fit and on the result.
* Covariates: numeric variables (metadata, results), centred and divided by their SD; samples without them are left out.
* **Category covariates** (1.1.0, review item 23; `core/data.covariates_from`, `design_raw`, `level_design`): a metadata column that is not numeric (or a
  key listed in `input.categories`) is a category. Its levels are the labels of the included samples (numbers in numeric order, then text); at most
  `MAX_LEVELS` = 8 levels, at least 2, at least `MIN_PER_LEVEL` = 2 samples in every level after the samples are chosen, and at most `MAX_DESIGN` = 12
  design columns in all. Codings:
  * `reference` (default; the reference is the first level unless chosen): one 0 / 1 column per other level;
  * `sum`: one column per level but the last (`omitted`), 1 for the level, -1 for the omitted level, 0 otherwise.

  The level columns are centred but not divided by their SD, so a coefficient is the log of the ratio of the scores of a level to the reference (sum: to the
  average of the levels). The covariates carry `columns` (one entry per design column: `{key, label, kind: numeric | level, level, levels, coding,
  reference, omitted, mean, sd}`) and `categories` (`{key: {label, levels, counts, coding, reference, omitted}}`).

## 3. The Stan engine (`core/engine.py`, `engine_job.py`)

Taken from the add-on mblf: a private conda environment (CmdStan, cmdstanpy, a compiler; about 450 MB) prepared once from the page with FluoViz's
micromamba into the add-on's data folder; every fit runs there in a separate process (`engine_job.py`, which imports only the vendored packages). When this
add-on has no engine and the add-on mblf has one (the same packages), that one is used (`source: "shared"`) and never removed from here.
`FLUOVIZ_MBLFPLUS_ENGINE` names an environment to use instead (tests); `FLUOVIZ_MBLFPLUS_ENGINE_DIR` moves the engine.

The draws are thinned per chain to at most `keep` (default 400) before they leave the engine; the diagnostics are computed on all of them.

## 4. The request (`core/spec.py`)

`{"model": {kind, K, n_dark, noise, link, slack, deviation, priors, noise_priors, bfp}, "sampler": {preset | chains, warmup, draws, adapt_delta,
max_treedepth, keep}, "input": {absorbance, partial, covariates, categories, eem_basis, points (1.3.0), grid (before 1.3.0), basis, abs_range, em_range, ex_range, min_coverage}, "seed",
"allow_few_samples", "loo", "title", "replace"}`, checked in plain English. `em_range`, `ex_range` (1.1.0): `[lo, hi]` nm or null (the whole axis);
`min_coverage` (1.1.0): 0.05 to 1, default 0.5; all three are part of the cache key of the prepared data, and a request of 1.0 without them reads as before. `categories` (1.1.0): `{key: {coding: reference | sum, reference: level | null}}` for keys of `covariates`;
`eem_basis` (1.1.0): `gp` | `tensor`. `basis` (1.2.0): also `kernel`, `abs_kernel` (`auto` | `se` | `matern52` | `matern32` | `exp`), `lengths`,
`abs_lengths` (`auto` | `given`), `n_basis`, `n_basis_abs` (null | a number); `/defaults` gives them as `basis_choices` and `basis_counts` (section 2).
`loo` (1.1.0): compute the leave-one-out after sampling (true / false; null or absent = `LOO_DEFAULT` of the preset, on for all three: section 5b).
Presets: quick (2 chains, 300 + 300), standard (4, 1000 + 1000), thorough (4, 2000 + 2000). Default b_tau = 0.02 (see the package: on the raw scale a
looser prior lets each sample's own deviation absorb a whole class).

* `priors`: a_tau, b_tau, sigma_beta, amp_median and (1.1.0) lkj_eta (LKJ shape of the correlation of the log-scores, 2), b_size (scale of the half-t
  prior, nu degrees of freedom, of the class sizes under the multiplicative gamma process, 1), nu (degrees of freedom of the scores, 3). Older requests without them read with the package defaults.
* `noise_priors`: `{fluorescence: {floor_rel, floor_sd, cv, cv_sd, sharp, sharp_sd}, absorbance: {floor_raw, floor_sd, cv, cv_sd, sharp, sharp_sd}}`, each
  within a range; ignored for the constant noise. Part of the cache key of the prepared data (the basis check uses them).
* `bfp`: slack_scale (0.25), slack_n_basis (5), h_scale (0.25), h_n_basis (8), emission_lengthscale and excitation_lengthscale (null = the package's
  automatic choice). `deviation` needs BFP, the absorbance and `link: "kasha"`.

`GET /defaults` returns every default with its range and words, `safe_basis` (120), `covariates` (numeric metadata, as before), `categories` (1.1.0:
the metadata with levels, `[{key, label, kind, n, levels: [{level, n}], usable, why}]`), `codings`, `max_levels`, `max_design`, `min_per_level`,
`eem_bases` (`[{value, label, words, max_points}]`), and `recommended`: a complete request (MvtBLF+, K = 2, no dark class,
smooth maximum, the absorbance on, no covariates, the quick preset) that the page puts in steps 1 to 4 with "Use the recommended settings" (step 1), and
(1.1.0) `min_coverage` with its range.

## 5. The result `mblfplus-N` (`core/summaries.py`, `server/payload.py`)

* Per class: its mean contribution to every mode (mean over the samples of score x shape, data units) with a 90 % band; its share of the fluorescence;
  for BFP the emission and excitation spectra with bands, the yield (Kasha link), the slack share.
* Class sizes (1.1.0): the draws of `size` give each class its share of the sizes of its kind (fluorescent or dark), `size_share`. A class is flagged
  `empty` when its kind has more than one class and the 5 % quantile of its share is below 1 % (`EMPTY_SHARE`); the page greys it out, the result caveat
  `empty-class` and the class's variable caveat say so, and `use` = `{K, used, n_dark, dark_used, empty, text}` gives the sentence "The data use m of the K
  fluorescent classes". `mean_score` carries its `units`.
* Correlation (1.1.0): `correlation` = `{names, mean, q05, q95, prob_positive}`, K x K over all classes, from the draws of `Corr`.
* Slack (BFP, 1.1.0): per class `sigma_r` (with `prior_scale`) and `slack_verdict` = `{level: one | group | undecided, text}`: "one" when the 95 %
  quantile of the slack share is below 5 % and the median of sigma_r below half its prior scale; "group" when the median of the share is at least 5 % and
  the 5 % quantile of sigma_r at least a quarter of its prior scale (the code's rule, `summaries.slack_verdict`; the help says the same since 1.4.0). The slack
  multiplies the product, `S = u v e^r / Z`. Since 1.4.0 the share is the share of the class's light the slack moves (`summaries.slack_light_share`, half the
  weighted L1 distance between `S` and `u v / Z'`, audit item 7), with the package's share of the log-variance kept as `slack_logvar_share` (the page then offers to fit MvtBLF+ with the same settings); "undecided" otherwise.
* Deviation h (BFP, 1.1.0): per class `deviation` = `{x, q05, median, q95, rms}` (h on the absorbance wavelengths, its root mean square), and
  `deviation` = `{sigma_h, scale, x, classes}` for the whole model.
* Scores of the samples (median, 90 % interval, mean, SD), published as variables `mblfplus_c<k>`, `mblfplus_c<k>_sd`, `mblfplus_d<k>` (dark classes) and
  `mblfplus_misfit` (relative residual of the EEM), each with its caveats; since 1.4.0 also the log-scores `mblfplus_logc<k>` / `mblfplus_logd<k>` with `_sd` (the
  posterior mean and SD of log eta), which the Cluster button of step 9 sends (section 9, item 5).
* Per covariate: the ratio of every class's score between the 10th and the 90th percentile of the covariate, with its interval, the probability that it is
  above one, and the **feasible range** of that ratio (the range of the solutions the data cannot tell apart: `feasible_set`); the relative change per unit.
  Since 1.1.0 the bounds are computed per draw: `feasible_low_band` and `feasible_high_band` (q05, median, q95; `feasible_low` / `feasible_high` stay the
  medians), and `sets` compares intervals: `data` when the ratio's interval reaches below the 5 % quantile of the lower bound and above the 95 % quantile of
  the upper; `prior` when the range reaches clearly beyond the interval on at least one side (95 % quantile of the lower bound below the interval, or 5 %
  quantile of the upper above it) and the interval reaches beyond the range on neither side; `both` otherwise; `unknown` when a number is missing.
  Since 1.1.0 every entry has `kind`: `numeric` (`from`, `to`, `classes`, `per_unit`) or `category` (`coding`, `reference`, `omitted`, `levels`
  `[{level, n}]`, `against` (the reference, or "the average of the levels"), `contrasts` `[{level, against, against_words, classes}]` with every level but
  the reference against it, `classes` = the first contrast, `per_unit` null). Every row of `classes` is computed by `summaries.ratio_rows` from two
  standardised designs: `removals(x_out, x_in)` and `feasible_set(x_out=, x_in=)` of the package with the designs of the two levels (`level_design`), so
  the feasible range of a level is the one of Phase 1. `GET /{rid}/contrast?key=&a=&b=` gives the same rows for any two levels (b empty: against the
  average of the levels) with `{key, a, b, label, against, n_a, n_b, text}`.
* The measurement error: posterior of floor, c and k against their priors, and the SD as a function of the signal with its band.
* Per sample (`/sample/<id>`): the data, the class part, the residual and each class's contribution.
* The sampler checks (R-hat, ESS, divergences, tree depth, E-BFMI) with a verdict ok / warn / bad in words.
* Caveats (FluoViz registry ids): `feasible-range`, `not-identification`, `component-size`, and when they apply `failed-checks`, `basis-truncation`
  (the two new ids are in FluoViz 1.3.3; FluoViz 1.3.2 shows them as plain notes), and the add-on's own `empty-class`. Every chart and EEM of the page
  passes them to its exports (`caveats` / `export-caveats`).
* Variables carry `units` in `var_info` (fluorescent scores: the units of the EEM; dark scores: absorbance; the misfit: a ratio), so the catalogue,
  the plots and the notes files show them.
* `sampler.keep`, `versions` (add-on, FluoViz, mblfplus, bfp, numpy, Python, cmdstanpy, CmdStan, seed; also in the summary) and, for clustering and the
  analysis pages, `component_images` (FluoViz's `component_images_payload`: the posterior mean of every fluorescent class's EEM at unit score, with
  `score_vars` = `mblfplus_c<k>`; not sent to the browser).
* Leave-one-out (1.1.0, review item 13): with `loo` on, the engine computes the package's PSIS-LOO after sampling (`engine_job.leave_one_out`: every sample
  held out whole, its scores integrated by importance sampling; on at most `LOO_DRAWS` = 400 posterior draws with `LOO_IMPORTANCE` = 32 importance draws, before
  the draws are thinned for keeping). `loo` = `{elpd, se, p_loo, pointwise, pareto_k, per_value, n_values, n_bad, k_max, n_draws, n_importance, seconds, text}`
  (`core/choice.loo_summary`; `per_value` = pointwise elpd / the number of observed values of the sample; `n_bad` = samples with Pareto k > 0.7); a failure of
  the LOO keeps the fit and gives `{error, text}`. Variables `mblfplus_loo` (`per_value`, units "log density per measured value (nats; rescaled data)",
  caveats `relative-outlier` and the add-on's `loo-plug-in`) and `mblfplus_pareto_k`; `summary.elpd_loo`, `summary.loo_se`. The tab Samples of step 6 lists
  the ten most surprising samples (lowest `per_value`; without the LOO the ten with the largest misfit, marked in-sample), the tab Leave-one-out of step 8
  elpd, p_loo and how many samples have k > 0.7.
* Chains (1.1.0, review item 12): `chains` = `{min, agree, n_chains, text}` (`core/choice.chain_agreement`): the relabelled loadings are averaged chain by
  chain and compared class by class by their congruence; a class whose smallest congruence between two chains is below 0.95 means the chains sat on
  different solutions. It raises the verdict to at least `warn` and adds the sentence to its items.
* A fit that fails keeps its report: `<engine data>/jobs/failed-<job>.json` (message, traceback, error.json, input.json, status; the last 10 kept),
  logged on `fluoviz.addon.mblfplus`; the job's error is the plain message, the last line of the traceback and the path of the report.

The fit itself is stored in the payload (`fitted`: the package's saved fit as arrays, draws as float32) and read back when the project is opened again.

## 5b. Choosing the number of classes and the model: the scan (1.1.0, review items 11 and 12; `core/spec.ScanSpec`, `core/choice.py`, `server/scanjob.py`)

`POST /scan` (job `mblfplus-scan`, a heavy kind) takes `{"request": <a fit request>, "kinds": ["mvtblf_plus", "bfp"], "K_min", "K_max", "seeds", "title"}`:
K from 1 to `MAX_SCAN_K` = 5, seeds 1 to 5, at most `MAX_SCAN_FITS` = 20 fits. The plan runs from simple to complex (fewer classes first; at the same number
BFP, the narrower model, before MvtBLF+), the seeds of one model one after the other (seed, seed + 1, ...). Every fit has the settings of the request with
its model and number of classes (MvtBLF+ drops the BFP-only switches) and always the leave-one-out.

* The data are prepared once; every fit is its own engine job (`fitting.run`, so the failure reports, Cancel and the progress of a fit are those of a normal
  fit), with the progress of the whole scan ("Fit 2 of 6 (MvtBLF+ with 2 classes): Sampling the posterior: 40 % ..."). A fit that fails is a line with its
  error; the others go on. Each fit is summarised as soon as it is back and dropped: the scan keeps numbers, not draws.
* Per model (the first seed): `use` and the size shares (section 5), `loo` (with the pointwise elpd, for the comparison), the sampler `verdict` and its key
  numbers, `chains`, `feasible` (`choice.feasible_width`: the widest feasible shear between two classes of a kind, median and 90 % interval over the draws:
  the share of the unit shape of one class that can move into another with no change in the fit; 0 = unique), the time (sampling, LOO, total), and with
  seeds > 1 `seeds` (`choice.seed_stability`: every fit matched to the first by the congruence of its posterior mean class shapes, Hungarian assignment within
  fluorescent and dark classes; per class the smallest congruence; good >= 0.95, warning >= 0.85, critical below) and `other_seeds` (elpd, verdict, classes
  used of every other seed).
* `choice` (`choice.choose`): `mblfplus.diagnostics.one_se_rule` on the pointwise elpd of the fits ordered by simplicity: `best` (highest elpd), `chosen` (the
  simplest within one paired SE of the best), per fit `elpd_diff` and `se_diff` to the best, `n_within`, a sentence.
* `checks` (`choice.checklist`, the traffic-light list of the PARAFAC page): items `failed`, `converged`, `choice`, `simpler` (the next simpler model against
  the choice: its paired difference in SEs; good from 2), `pareto` (samples with k > 0.7 for the choice: good none, warning up to 10 %, critical more),
  `used`, `chains`, `seeds` (unknown when not checked), `feasible` (always `unknown`: the solutions inside the feasible set predict equally well, so no elpd can
  choose among them); status good | warning | critical | unknown; `verdict` = `{level, text}`.

**Where the scan is kept.** As its own result, kind `mblfplus-scan` (`api.add_result_kind`, manifest `result_kinds`; id `mblfplus-scan-N`; `params` = the scan
request, so "Scan again with the same settings" replays it; no variables). Why not inside the payload of the open model, as mblf keeps its comparison: a scan
is the step before a model (it is usually run before any fit), compares several models of which the open one need not be one, and fits on its own settings,
not on those of a result. As a result of its own it is saved with the project, is marked outdated by FluoViz when the data change (`data_sig`), is listed,
renamed and deleted with the result bar of FluoViz (a second bar, `kind="mblfplus-scan"`, in the card of step 4), and never mixes with the models in the bar of the
models or in the variable catalogue.

**Costs** (measured on the synthetic data of the tests: 24 samples, 302 EEM points and 16 absorbance wavelengths, MvtBLF+ with 2 classes, the quick preset of
2 chains of 300 + 300 iterations, on a shared 24-core machine under a load of about 17):

| step | time |
|---|---|
| the fit (sampling) | 953 s |
| leave-one-out, 400 draws, 32 importance draws (the setting) | 11.7 s (1.2 % of the fit) |
| leave-one-out, 200 draws, 32 or 64 importance draws | 6.3 s |
| leave-one-out, 100 draws, 16 importance draws | 3.0 s |

The cost grows with the draws and the samples, hardly with the importance draws (32 and 64 cost the same). Against 400 draws and 64 importance draws, 200
draws move the pointwise elpd of a sample by up to 0.37 (the SE of the elpd is 122) and change which samples have k > 0.7 (8 against 4); 400 draws and 32
importance draws move it by 0.04. So `LOO_DRAWS` = 400 and `LOO_IMPORTANCE` = 32, and the leave-one-out is on for every preset (`LOO_DEFAULT`). On these data 4
to 8 of the 24 samples have a Pareto k above 0.7: a whole EEM held out is a large change of the posterior when there are few samples, so the checklist warns
up to a fifth of the samples (`PARETO_SHARE`) and turns red above. A scan costs the sum of its fits: K = 1 to 3 of one model with the quick preset is about
three quick fits (about 45 min on that machine; minutes on an idle one).

`GET /scan/{rid}`: the scan for the page (with `stale_words`); `GET /scan/{rid}/export`: the table as CSV with its notes (what elpd, Pareto k and the shear
are, the choice, the state of the data). The page's card **How many classes, and which model** (at the end of step 4) starts a scan, shows its progress and
Cancel, opens earlier scans, and shows the verdict, the checklist, the chart of the elpd (difference to the best with the paired SE, or the elpd with its SE;
the choice as a star) and the table with **Fit this one** (the scanned settings with that model and number of classes into steps 1 to 4; step 5 opens). Step 8, tab Stability,
shows the open scan next to the open model (its verdict, its checklist and the line of the same model and number of classes).

## 6. Routes (`/api/addon/mblfplus`)

`GET /engine`, `POST /engine/prepare` (job), `DELETE /engine`, `GET /defaults` (with `scan` limits, `loo_default` and `min_coverage`), `POST /domain`,
`POST /check`, `POST /basis-preview` (both 1.1.0, below), `POST /fit` (job),
`POST /scan` (job), `GET /scan/{rid}`, `GET /scan/{rid}/export` (section 5b), `GET /{rid}/contrast` (section 5), `GET` / `POST /{rid}/compare`
(section 6c), `GET /{rid}` (with `stale_words`:
what changed in the data since the fit), `GET /{rid}/sample/{sid}`, `GET /{rid}/methods` (`{text, references}`: the methods paragraph, references to
published work only), `GET /{rid}/export?what=&format=` with its notes (units, caveats of the result and of the variables, state of the data):

| what | formats | content |
|---|---|---|
| scores (default) | csv | per sample and class: median and 90 % interval |
| classes | csv, npz | mean contribution of every class to every measurement, q05 / median / q95 (long CSV; arrays) |
| spectra | csv, npz | BFP only: emission and excitation spectra, yields, slack share and sigma_r, h |
| covariates | csv | ratios, feasible bounds with their intervals, `sets`, change per unit (400 without covariates) |
| noise | csv | floor, c, k against their priors; sd as a function of the signal |
| diagnostics | csv | the checks, the sampler settings, the basis check, the versions |
| samples | npz, csv | data, fitted values and residual of every sample on the model's grid |
| openfluor | txt | BFP only (1.1.0): the posterior median emission and excitation spectra of the fluorescent classes that are not empty, in the OpenFluor model file FluoViz's PARAFAC page writes (`export_openfluor_text`); query fields name, creator, email, doi, reference, unit, fluorometer, description, sources, ecozones; the notes say that the 90 % bands are not in the file (it has no place for them: `what=spectra` has them) and which class is which component |
| draws | zip | the package's saved fit (fit.json, fit.npz), README.txt, versions.json; read back with `MvtBLFPlus.load` / `BFP.load` in Python |

The R package saves and reads only its own .rds files, so the draws zip is read in R with jsonlite and RcppCNPy (or reticulate); the packages were not
changed in 1.1.0.

## 6c. Comparison with PARAFAC and OpenFluor (1.1.0, review item 19; `core/compare.py`, `server/comparison.py`)

`GET /{rid}/compare` lists the PARAFAC models of the project (`parafac`: `[{id, title, nfac, n_em, n_ex, em_range, ex_range, stale}]`), the `kind` of
comparison (`spectra` for BFP, `surface` for MvtBLF+) and the `limits` (`{same: 0.95, similar: 0.85}`). `POST /{rid}/compare` with `{"parafac": rid}` or
`{"table_text": ..., "table_name": ...}` (a pasted OpenFluor model file, the older blocks or the loadings CSV of the PARAFAC page, read by FluoViz's own
`_parse_component_table`) compares the fluorescent classes with the components:

* the reference spectra are read at the wavelengths of the model, as they are when those are wavelengths of the reference (the same grid: FluoViz's PARAFAC
  fits the same EEMs at every instrument wavelength, the add-on takes a subset), otherwise interpolated linearly; wavelengths outside the reference are left
  out. `grid` says which (`{interpolated, n_em, n_ex, em_range, ex_range, n_points, text}`);
* BFP: the Tucker congruence of the emission spectra and of the excitation spectra per posterior draw (200 draws), and their product;
* MvtBLF+: the congruence of the class surface with the outer product of the component's spectra at the points of the model (for a class that is a
  product, the product of the two spectral congruences, so stricter than the limit applied to each);
* pairs one to one by the Hungarian method on the posterior mean of the product (BFP) or of the surface congruence; per pair the median and the 90 %
  interval of each congruence, `value` (BFP: the smaller of the emission and excitation congruences per draw, as OpenFluor asks both to pass; MvtBLF+: the
  surface congruence) and `verdict` from its median: `same` at 0.95 or above, `similar` from 0.85, `different` below; `empty` flags a class that may be
  empty;
* the answer: `{kind, names, other, pairs: [{k, f, class, component, emission, excitation, combined | surface, value, measure, verdict, empty}], matrix,
  unmatched_classes, unmatched_components, grid, text, reference: {source, id, title, n_components, note}, limits}`.

The OpenFluor export is `GET /{rid}/export?what=openfluor` (section 6). NMF results are not compared in this version (section 7).

## 6a. The page (1.1.0: nine steps) and its state

The page is a row of nine steps, like the Functional PCA page and the add-ons mblf, som and autoencoders (FluoViz's `FpcaStepper` and `FpcaFrame`, fed by
the page's own state through `provideFpca(ctx)`, `web/components/PlusState.js`): **1 · What to model** (the measurements, "Use samples that lack the
absorbance", the covariates and categories, the samples used and those left out with the reason; "Use the recommended settings"), **2 · Domain** (the
ranges, the minimum coverage and how the points are taken (1.3.0: all the data, a share evenly spread or where the samples bend, Automatic; the spacing it gives, the time of a fit, the points over the mean EEM and the density along every axis) with the picture of the points against the limit of the basis, `POST /domain`), **3 · Basis** (the
basis of the EEM; 1.2.0: per measurement the kernel, the length-scales and the number of functions, each chosen from the data or given, and "What the
data chose" with the candidates and "Keep these as given values"; "Does the basis resolve the data?" from `POST /check` with the one-click raise, the
first basis functions from `POST /basis-preview`), **4 · Model and sampler** (MvtBLF+ or BFP with the link, the slack, h and the dark classes, the number of classes, the
measurement error and its priors, the other priors, the presets and Advanced, the leave-one-out switch; the scan card of section 5b), **5 · Fit** (the
engine card, "What will be fitted" with a button back to the step of every choice, the seed and the title, Fit / Cancel with the progress; step 6 opens
when the fit ends), **6 · Results** (tabs Classes, Scores, Covariates, Measurement error, Samples; the box "What this cannot tell you"), **7 · Prediction**
(one measurement of a sample from the other, both ways; the samples not in the fit), **8 · Checks** (tabs Convergence, Leave-one-out, Basis, Stability,
Versions) and **9 · Use** (variables, clustering and plots, Save this model, every download with OpenFluor for BFP, the methods paragraph). Steps 6 to 9
show the model open in the result bar; without one they say so and lead to step 5, and an outdated one carries a note. Steps 1 to 4 show their problems
in the step frame (and on the stepper); step 5 lists them with a button to each step and does not fit until they are solved. The interface words are
in `docs/ui.md`, the routes in `docs/api.md`.

The settings, the open result, the scan and the step shown are kept per project in FluoViz's UI state (`PUT /api/state/ui`, key `mblfplus`:
`{set, rid, scan, scanRid, step}`) and read back when the project is opened again; when another project becomes the open one (`store.epoch`), every
answer of the old one is forgotten. A result deleted from the bar is forgotten at once. When the add-on is removed or disabled (`api.on_remove`), its
running fits are cancelled and their engine processes stopped; the add-on needs no restart of FluoViz (`libraries_in_server: false`: it imports nothing
outside FluoViz's environment in the server).

`POST /domain` (body: a fit request; nothing is built but the domain): `{n_samples, units, em, ex, em_full, ex_full, em_step, ex_step, mean, state,
n_pixels_grid, n_domain, n_em, n_ex, em_kept, ex_kept, n_points, limit, limits: {gp, tensor}, eem_basis, min_coverage, notes, problem, absorbance,
points, curves, cost}` (1.3.0: `points` as in section 2, `curves` `{em, ex, bend_em, bend_ex, density_em, density_ex}` with `adaptive` else null; the
absorbance has `points` and `curves` `{wl, bend, density}` too);
`mean` and `state` are images `(n_ex, n_em)` of the instrument's grid (`state`: 0 not in the domain, 1 in the domain but not taken, 2 a point of the
model); `problem` says in words when the points are over the limit of the basis or fewer than 20; `absorbance` = `{available, n, wl, mean, wl_full,
wl_step, range, from_excitation, n_kept, kept, problem}` or null. `POST /basis-preview?n=6` (1 to 12; same prepared data and cache as `/check`):
`{modes: [{name, two_d, axes, n_basis, captured, lengthscales, basis, functions, share, at_cap}]}`, the first `n` basis functions of every measurement
(images `(n_ex, n_em)` on the kept grid for the EEM, curves for the absorbance) with the share of the prior variance each carries; 1.2.0 adds `views` (see the
basis section and `docs/api.md`).

## 6b. Saved models, left-out samples, prediction between modes, samples without the absorbance (1.1.0, review items 14 to 17)

* **Saved models** (`kinds/`, `core/frozen.py`): the result kind `mblfplus` is saveable and the add-on registers the saved-model kind `mblfplus`. The freezer
  (`kinds/freeze.freeze_mblfplus`) builds the frozen model from the fit when the model is saved (it is not kept in the payload): the posterior draws thinned to
  200 (over the chains) as float32 (`Lambda`, `tau`, the noise, `size`, `beta`, `s`, `Corr`; not the scores), the basis and points of every mode, the scale, the
  covariates (keys, mean and SD of the standardisation, the coding of every design column (`columns`, 1.1.0), their mean and covariance over the training
  samples), the clean-up of the absorbance and the convergence
  verdict. About 0.2 to 1 MB on the test data. It then scores the training samples with it (the reference: their scores, their log density per measured value per
  pattern of measurements, their misfit and the absorbance against its prediction) and refuses the save when (a) the scores through the score integral differ
  from the posterior means of the fit by a median ratio above 1.16 or a largest ratio above 1.65 over the classes that may not be empty (the Monte Carlo error of
  200 draws with 32 importance draws is a few per cent; a fit that has not converged shows larger differences), or (b) a few training samples read again through
  FluoViz's data recipe give scores that differ by more than 1e-5 of the largest score (`common.freeze.check_reproduces`). Every number is seeded (seed 20261215, a
  fresh generator per sample: a sample's numbers do not depend on the others).
* **The applier** (`kinds/mblfplus_kind.py`, numpy only): reads a new sample at the points of the model (exact coordinates; another grid is refused with a plain
  message), cleans its absorbance like the training spectra, and integrates its scores over the frozen draws (the package's `score_posterior`, done per sample
  with the same random numbers). Covariates come from the metadata when the sample has them; otherwise the scores come from the measurements alone with the
  covariates averaged over the training samples (wider intervals; said in the reasons). A category is coded like the training samples; a level the model
  was not fitted with makes the covariates of that sample unknown, and the reason names the level and the levels the model knows. Outputs: `mblfplus_c<k>` / `mblfplus_d<k>` with `_sd`, `_lo`, `_hi`, and (1.4.0) `mblfplus_logc<k>` / `mblfplus_logd<k>` with `_sd`;
  `mblfplus_misfit`, `mblfplus_misfit_abs`, `mblfplus_abs_surprise`, `mblfplus_loo` (log density per measured value: a new sample is held out by nature),
  `mblfplus_typical`, `mblfplus_measured`, `flag`, `status`. How typical: `inside` at or above the 5 % point of the training samples with the same measurements,
  `unusual` between the 1 % and 5 % points, `outside` below the 1 % point; the leave-one-out values are the reference when the fit has them (else in-sample,
  said in the caveats). Option `limit`: 99 (only `outside` is "Poorly described") or 95 (`unusual` too). `inspect` shows the sample, what the classes make of it,
  the residual and each fluorescent class's part, and its absorbance with the classes and the prediction from the EEM. `describe` gives the convergence verdict,
  the feasible-set caveat and the rules above. LDA, PLS-DA and cluster models on `res:mblfplus-N:*` are saveable as chains.
* **Known limit**: FluoViz's data recipe needs every chosen sample to have each measurement the model uses, so a model with the absorbance is applied only to
  samples with a spectrum. On the page, the left-out samples without a spectrum are scored from their EEM.
* **Left-out samples** (`server/projection.py`, `GET /{rid}/projection`): the project's samples that are not in the fit (excluded, no absorbance spectrum, a
  missing covariate) scored with the frozen model, with why they were left out, what they have, how typical they are; unavailable when the data changed.
* **Prediction between modes** (`GET /{rid}/sample/{sid}?predict=absorbance|fluorescence`): the measurement predicted from the other one (and the covariates)
  with its 90 % band, the measured one, the residual, the root mean square z and the share outside the band, and a sentence. The fit publishes
  `mblfplus_abs_surprise` for every sample (in-sample; caveats in its `var_info`).
* **Samples without the absorbance** (`input.partial`): kept in the fit with their absorbance missing (the package's Stan data take a missing mode); their
  scores come from the EEM; `/check` lists them in `lacking`; their `mblfplus_misfit_abs` and `mblfplus_abs_surprise` are empty.

## 9. The theory audit (1.4.0)

An independent audit looked for theory carried over from the linear add-ons (NMF, PARAFAC, PCA) that does not hold for this model
(log eta = gamma + beta'x + zeta; f = kappa exp(Bl a) / int exp(Bl a); y ~ N(B theta, sd(mu)^2), sd the smooth maximum). Every finding was checked and fixed;
nothing was removed. Tests: `tests/test_audit.py` (one per item, with the audit's toy cases of items 1, 4 and 6).

1. **The feasible set within the noise** (`core/feasible.py`). The vendored `feasible_set` takes NMF's exact non-negativity, `a <= min_t S_k / S_l`; every shape
   here is exp of a GP sum, strictly positive, so the minimum sits in the far tails below the noise (toy: 0.018, while shears up to 0.05 move no point by
   0.05 noise SD). Now a shear may make the class negative by up to C = 2 SDs of the model's noise (drawn floor, cv, sharpness, at the mean signal) for the
   90 % quantile score of the class; a score may go negative by C over the signal-to-noise norm of the shape in that sample. The strict bounds are kept
   (`strict_*`, the exports' strict columns, `feasible.strict_median` of the scan). Used by `choice.feasible_width` (text: the shear range, both directions)
   and `summaries.ratio_rows` (what sets the interval). The vendored package is unchanged (VENDORED.md).
2. **The BFP yield in the units of the data** (`summaries.raw_yields`): phi' s1 / s2, with its units (fluorescence units per absorbance unit, unit-volume
   spectra); in the page, the spectra export (the unit in the quantity) and the summaries. Saved models carry no yield (nothing to convert there).
3. **BFP texts**: exp(-h) (eps = v e^{-h} / phi), the slack multiplies (S = u v e^r / Z), the slack rule of the code (median share >= 5 % and q05 sigma_r >= a
   quarter of its scale) in the help, the size prior a half-t (nu = 3) under the multiplicative gamma process, the feasible width as a range in both directions.
4. **The comparison** (`core/compare.py`, `server/comparison.py`, `server/exports.openfluor`): Tucker congruence with quadrature weights (trapezoid per axis
   for the spectra, the model's weights for the surfaces; toy: 0.996 unweighted on points crowded at the peak, 0.957 weighted, 0.954 on the 1 nm grid); BFP's
   excitation compared and exported on the excitation wavelengths of the EEM only (`eem_excitation`: the indices `ex_idx` of the fit), not on the absorbance-only
   wavelengths of its axis `mu`.
5. **Log-scores**: published as variables (`payload.log_tag`), in the saved-model outputs (`frozen.scores` returns `log_mean`, `log_sd`), and sent by the
   Cluster button. `component_images` stays on eta: an EEM picture of a direction is linear in eta (the contract `X ~ sum score_k image_k`), not in log eta, so
   the clustering page shows no EEM of a direction of the log-scores.
6. **Point placement with the smooth maximum** (`points.noise_var` with the sharpness; `spec.point_noise` returns it, None for a request of an earlier version,
   which keeps the k = 2 placement it was made with). Toy: at the knee the model's SD is 2.1 times the k = 2 form.
7. **The slack share of the light** (`summaries.slack_light_share`): the total-variation distance between the class and the product of its spectra, both
   with unit volume; the threshold stays 5 %, now of the light moved (about a 13 % light-weighted departure on the log scale). Toy: a slack of RMS 0.3 gave
   0.019 of the log-variance, and is above 5 % of the light. The package's share is kept as `slack_logvar_share` (export).
8. **The leave-one-out** (`engine_job.adaptive_log_likelihood`): the importance draws of a held-out sample are doubled (from 32, up to 512) until the median
   effective size over the posterior draws reaches 10; `loo` carries `is_ess_median`, `is_ess_min`, `importance_used`, and `loo_summary` says how many samples
   were raised and warns when one stays below 10 (its held-out density biased low, more so with more classes).
9. **The time of a fit** (`server/cost.py`): `rate * N * sum_d M_d (p_d + K) * iterations`; `REF_RATE` 4.3e-6 carried from the 1.3.0 reference
   (6.6e-5 x 666 / 10183; not re-measured); before the basis is chosen (the Domain step) the largest number of functions is assumed and the page says so;
   `cost.modes` = `[{name, points, basis}]`, which the page recomputes with.
10. **The two roles of the basis** (with section 2, "The basis chosen on the scale the model uses"): the observation checks (`basis_adequacy`, `residuals`,
    `views().rms` / `expected`, the adequacy warning) stay on the data scale, now with the smooth-max noise at the fitted values; the latent role (kernel,
    length-scales, truncation, draws) is on the log scale; the router's `energy` offer on the latent scale says it carries the log-shape error through the
    exponential. The texts of step 3, the help pages and the methods paragraph name both roles. For a request of an earlier version (scale `data`), the
    data-scale `noise_check` with its single fitted `s2` is kept as it was, so that the old basis and its advice are reproduced.

## 7. Not in this version

* K-fold cross-validation (refitting without groups of samples); the leave-one-out is importance sampling from one fit.
* Stability as an option of a single fit (it is a scan with one model and one number of classes and several seeds).
* Values other than EEM and absorbance as modes.
* A basis from a functional PCA of the samples (section 2 says why).
* Comparison with NMF results.

## 8. Tests

`tests/test_points.py` (1.3.0: the placement, the density following the bend and not the noise, Automatic, the request with `points`, a request of
1.2.0 reading as `steps` with the same points and kernel, `/domain` and `/check` with every way, the kernel the same whichever points are kept, the time
estimate from the reference and from the project's fits); `tests/test_core.py` (grid, modes, basis check, covariates, the settings, what sets the interval, the slack verdict, sizes, correlation, h and the
component images on a fit with made-up draws (`tests/fakefit.py`, with a made-up leave-one-out), the report of a failed fit, stopping the engine, the methods;
1.1.0 items 11 to 13: the `loo` option, the package's LOO run by `engine_job.leave_one_out` on made-up draws, the LOO variables, chains on different
solutions, classes matched across seeds, the feasible shear, the scan request and its plan, the choice and its checklist), `tests/test_api.py`
(the add-on loaded by FluoViz's framework; `/defaults` with `recommended`, `/check` with its suggestion; without Stan, a whole fit job on made-up draws
with every route and export, a failed fit, cancelling the fits; a scan of 8 fake fits saved as its own result, its refusals, the LOO variables of a fit and a fit
without LOO; with `FLUOVIZ_MBLFPLUS_ENGINE`, a quick MvtBLF+ fit with the absorbance and a treatment covariate that removes 60 % of one class (with its LOO),
a BFP fit, and a tiny real scan of MvtBLF+ with 1 and 2 classes), `tests/test_kind_mblfplus.py` (items 14 to 17 without Stan, on made-up draws whose scores
are drawn given the data, `fake_fit(consistent=True)`: the frozen model and its size, the scorer equal to the package's `score_posterior` and `predict`, the
tolerance rule, covariates not known, the typical rule, the applier's outputs, statuses and reasons, inspect, a damaged file and another grid refused),
`tests/test_api_models.py` (through FluoViz's `/api/models` routes: save, apply to the training samples and to another project with and without metadata, the
recipe's refusal of a sample without a spectrum, a stale result refused, an LDA on the scores saved and applied, the left-out samples, the prediction of the
absorbance, a fit with `partial`; with Stan, a quick fit saved and applied and a partial fit), `tests/e2e/flow_mblfplus.py` (the page in a browser, with a tiny
scan and "Fit this one", saving the model and applying it on the Saved models page; since the page in steps, every step and tab at 1300 px and
600 px, the domain with a narrower emission range, the basis preview, the predictions both ways and the samples not in the fit in step 7, the checks in
their tabs, and the convergence of the saved model read in the words of the fit's own verdict). `tests/test_domain_api.py` (1.1.0, the page in steps: the
new request fields, `/domain` against `/check` with and without ranges, the limit of the basis, the minimum coverage, `/basis-preview`),
`tests/test_gpchoice.py` (1.2.0: the kernel and its length-scales recovered from draws of a squared-exponential and a Matern 3/2 process, samples
with gaps counted on their points, every choice given, the defaults with few samples, theorem D.1 checked numerically, a request of 1.1.0 giving the basis of
1.1.0, the tensor basis of any kernel, the routes and the methods), `tests/test_help_mblfplus.py` (every bold label of `docs/ui.md` on the page, every interface word of the guide in it, the nine steps in the stepper, the
contract and the guide) and `tests/test_caveats_mblfplus.py` (every chart and picture of a result carries the caveats).

1.1.0 items 19, 23 and 25: `tests/test_phase4_core.py` (the tensor basis is the eigenbasis of the separable kernel, its cap, a denser grid, a fit on it
frozen and scored; the codings of a category, new samples coded like the training samples with the reason for an unknown level, the effects and contrasts
on made-up draws, a saved model coding the levels; the congruence, pairing, verdicts and grids of `core/compare.py`) and `tests/test_phase4_api.py`
(`/defaults` and `/check` with categories and bases; a BFP fit with a category and the tensor basis, `/contrast`, the exports and methods; `/compare` with a
PARAFAC model fitted through FluoViz's API and with the OpenFluor export pasted back; MvtBLF+ surfaces; a saved model applied to samples with an unknown
level; a scan that carries the categories and the basis; with Stan, the same BFP fit compared with PARAFAC and exported to OpenFluor). The browser flow
checks a category chosen, the tensor basis, the comparison panel and the level contrast.

    FLUOVIZ_MBLFPLUS_ENGINE=<env> bash <FluoViz>/scripts/run_tests.sh <this folder>/tests -q -p no:cacheprovider

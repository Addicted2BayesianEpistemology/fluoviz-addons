# Non-negative latent classes add-on: the API (`/api/addon/mblfplus`)

Errors are plain-English 400 / 404 (`{"error": {"message"}}`).  Jobs return `{job_id}` (FluoViz's job runner; kinds `mblfplus-engine`, `mblfplus-fit`, `mblfplus-scan`).  Large arrays arrive as FluoViz's encoded typed arrays (`.shape`), small ones as lists.  EEM images are `(n_ex, n_em)` float32 (NaN = nothing).  What the numbers mean: `SPEC.md` (sections cited); the words of the page: `docs/ui.md`.

## 1. The request of a fit, a check, the domain or the basis preview (`core/spec.py`, SPEC section 4)

```json
{"model": {"kind": "mvtblf_plus" | "bfp", "K": 2, "n_dark": 0, "noise": "smooth_max" | "constant", "link": "kasha" | "free", "slack": false, "deviation": false,
           "priors": {"a_tau", "b_tau", "sigma_beta", "amp_median", "lkj_eta", "b_size", "nu"},
           "noise_priors": {"fluorescence": {"floor_rel", "floor_sd", "cv", "cv_sd", "sharp", "sharp_sd"}, "absorbance": {"floor_raw", "floor_sd", "cv", "cv_sd", "sharp", "sharp_sd"}},
           "bfp": {"slack_scale", "slack_n_basis", "h_scale", "h_n_basis", "emission_lengthscale", "excitation_lengthscale"}},
 "sampler": {"preset": "quick" | "standard" | "thorough"} | {"chains", "warmup", "draws", "adapt_delta", "max_treedepth", "keep"},
 "input": {"absorbance": true, "partial": false, "covariates": ["meta:dose", "meta:site"], "categories": {"meta:site": {"coding": "reference" | "sum", "reference": "b"}},
           "eem_basis": "gp" | "tensor", "points": {"eem": "auto" | "all" | "even" | "adaptive", "abs": ..., "eem_share": 0.25, "abs_share": 0.5}, "basis": {"em_lengthscale", "ex_lengthscale", "abs_lengthscale", "energy", "energy_abs", "max_basis", "max_basis_abs",
                                                                                                     "kernel", "abs_kernel", "lengths", "abs_lengths", "n_basis", "n_basis_abs"},
           "abs_range": [250, 400] | null, "em_range": [lo, hi] | null, "ex_range": [lo, hi] | null, "min_coverage": 0.5},
 "seed": 1, "allow_few_samples": false, "loo": true, "title": "", "replace": null}
```

`points` (1.3.0) says which points of the domain the model takes, per measurement: `all`, `even` (a share evenly spread), `adaptive` (a share placed closer where the samples bend, de Boor's equidistribution), `auto` (all the data up to 500 EEM points / 250 absorbance wavelengths, else `adaptive` with that many).  The share is used by `even` and `adaptive` only (EEM 0.01 to 1, absorbance 0.02 to 1).  A request of an earlier version has `grid` `{em_step, ex_step, abs_step}` (nm) and no `points`: it reads as `steps` and gives the same points and basis as before; `steps` is also accepted in `points` with `grid`.

`em_range`, `ex_range` and `min_coverage` are new in the page in steps (1.1.0): the part of the EEM kept before the grid is picked, and the share of the samples a pixel must be observed in to belong to the domain (0.05 to 1).  A request without them reads as before (the whole axes, 0.5).  Unknown keys are refused; every number is checked against its range in words.

The basis (1.2.0, SPEC section 2): `kernel` / `abs_kernel` = `auto` (default: the candidate with the highest maximised marginal likelihood) | `se` | `matern52` | `matern32` | `exp`;
`lengths` / `abs_lengths` = `auto` (default: fitted by maximum marginal likelihood) | `given` (then `em_lengthscale`, `ex_lengthscale`, `abs_lengthscale` in nm are used);
`n_basis` / `n_basis_abs` = null (default: the truncation rule, the fewest functions that keep `energy` = 1 - delta of the prior variance (`energy_abs` for the absorbance, which a request with `energy` alone takes from it), at most `max_basis` /
`max_basis_abs`) or a whole number (exactly that many); `scale` = `latent` (default, 1.4.0: the kernel is chosen on the logarithms of the samples, the scale of the
classes' log-shapes, and the rule's number is raised to the fewest functions that resolve the samples down to their measurement error) | `data` (as up to 1.3.0: the
samples as draws of the process on the data scale).  A basis that names any setting but not `scale` is a request of an earlier version and reads as `data`, so it gives the same basis.  `/check` `modes[].choice` then has `scale`, `latent_amp`, and `truncation.source` may be `samples` (with `truncation.resolve`: `{n, counts, ratio, limit}`); `/basis-preview` `views` has `scale` and `amp`, and on the latent scale `draws` are class shapes with unit weighted sum and `samples` are divided by theirs.

1.4.0 (the theory audit, SPEC section 9): `cost` (in `/domain` and `/check`) has `modes` `[{name, points, basis}]` and `basis_known` (the work is samples x points x
(functions + classes) x iterations); the result's variables add `mblfplus_logc<k>` / `mblfplus_logd<k>` with `_sd`; `loo` adds `is_ess_median`, `is_ess_min`,
`importance_used`, `n_low_ess`, `n_raised`; a class of BFP has `yield.units` and `slack_logvar_share` next to `slack_share` (now the share of the light the
slack moves); covariate rows add `strict_low` / `strict_high` and the scan's `feasible` adds `strict_median` (exact non-negativity, next to the bounds within the noise).  A basis that gives a length-scale and none of `kernel`, `abs_kernel`, `lengths`, `abs_lengths` is a request of
1.1.0 and reads as it did: the squared-exponential kernel with the length-scales given.

## 2. Routes

| route | what |
|---|---|
| `GET /engine` | `{state: ready \| missing \| unavailable, message, source: private \| shared \| given, size_mb, download_mb}` |
| `POST /engine/prepare` (job) | prepares the private engine (about 450 MB, once) |
| `DELETE /engine` | removes it (never one shared with mblf or given by the set-up) |
| `GET /defaults` | `{n_samples, absorbance: {available, n}, covariates, categories, codings, max_levels, max_design, min_per_level, kinds, presets, priors, noise_priors, bfp, grid, min_coverage, basis, safe_basis, eem_bases, max_K, max_dark, scan, loo_default, engine, recommended, basis_choices, basis_counts}`: every setting with `{default, min, max, label}`; `basis_choices` `{kernel, abs_kernel, lengths, abs_lengths}` each `{default, label, options: [{value, label}]}`, `basis_counts` `{n_basis, n_basis_abs}` each `{default: null, min, max, label}`; 1.3.0 `points` `{methods: [{value, label}], defaults, auto_points: {eem, abs}, shares: {eem_share, abs_share}}` |
| `POST /domain` | the domain of a request, nothing built but the domain (section 3) |
| `POST /check` | what a request would do: `{n_samples, ids, dropped: [[id, why]], lacking, covariates: {labels, …}, modes: [{name, n_points, n_basis, lengthscales, captured, at_cap, needed, axes, units, choice}], chosen: [{name, text}], adequacy: [{name, ratio, expected, adequate, informative}], suggest: [{key: max_basis \| max_basis_abs \| energy \| energy_abs, value, text}], warnings, notes, eem_basis, ok_to_fit}` (nothing fitted).  `choice` (1.2.0) = `{kernel, lengths, kernel_source: chosen \| given \| default, lengths_source: fitted \| given \| default, candidates: [{kernel, lengths, loglik, amplitude, noise_variance, delta, at_edge}], n_samples, n_points, left_out, notes, truncation: {rule, n, source: rule \| cap \| given, captured, left, needed, delta}, noise: {error_sd, noise_sd, above_noise, delta_noise}}`; `chosen` says it in words; an `energy` / `energy_abs` suggestion when what the basis leaves out is above the noise of the data |
| `POST /basis-preview?n=6` | the first `n` (1 to 12) basis functions of every measurement (section 4) |
| `POST /fit` (job) | fits and saves `mblfplus-N`; result `{rid}` |
| `POST /scan` (job) | `{request, kinds, K_min, K_max, seeds, title}`: several fits compared by their leave-one-out, saved as `mblfplus-scan-N` (SPEC 5b) |
| `GET /scan/{rid}` · `GET /scan/{rid}/export` | a scan for the page; its table as CSV with notes |
| `GET /{rid}` | `{result, p}`: the payload of the page (SPEC 5), with `stale_words` |
| `GET /{rid}/sample/{sid}` | one sample: per measurement its data, fitted values, residual and each class's part; `?predict=absorbance \| fluorescence`: that measurement predicted from the other one with its 90 % band against the measured one (`{id, target, source, z, outside, measured_available, text, x, mean, lower, upper, measured, residual}`; for the fluorescence the five are images) |
| `GET /{rid}/projection` | the samples not in the fit, scored against it (SPEC 6b) |
| `GET /{rid}/contrast?key=&a=&b=` | level `a` of a category against level `b` (empty = the average of the levels) |
| `GET /{rid}/compare` · `POST /{rid}/compare` | the PARAFAC models to compare with; the comparison (SPEC 6c) |
| `GET /{rid}/methods` | `{text, references}` |
| `GET /{rid}/export?what=&format=` | `scores`, `classes`, `spectra`, `covariates`, `noise`, `diagnostics`, `samples`, `draws`, `openfluor` (SPEC 6), each with its notes (header `x-fluoviz-notes`) |

## 3. `POST /domain`

Body: a request (section 1).  Answer:

```
{n_samples, units, em, ex, em_full: [lo, hi], ex_full: [lo, hi], em_step, ex_step,
 mean: image (n_ex, n_em), state: image (n_ex, n_em),        # 0 not in the domain, 1 in the domain but not taken, 2 a point of the model
 n_pixels_grid, n_domain, n_em, n_ex, em_kept, ex_kept, n_points, limit, limits: {gp: 2500, tensor: 8000}, eem_basis, min_coverage, notes, problem,
 absorbance: {available, n, wl, mean, wl_full, wl_step, range, from_excitation, n_kept, kept, problem, points, curves} | null,
 points: {method, asked, n_points, n_total, share, spacing: [em, ex], counts: [n_em, n_ex]},      # 1.3.0
 curves: {em, ex, bend_em, bend_ex, density_em, density_ex} | null,                                # the adaptive placement (density: 1 = even)
 cost: {seconds, low, high, values, calibration: {rate, overhead, source: project | reference, n}, level: "" | long | very_long, long, very_long}}
```

1.3.0: `points` says what the choice gives (the share, the counts per axis and the mean spacing in nm, worked out by the code); `cost` the time a fit may take (rough: from the project's last fits, else a reference; `/check` returns it too).  The absorbance's `points` has `spacing: [nm]` and its `curves` `{wl, bend, density}`.

`problem` is a sentence when the points are over the limit of the basis (naming the tensor-product basis when it would take them) or fewer than 20, or when a range keeps fewer than 2 wavelengths; the page shows it as a problem of step 2.  `n_points` equals the points of `/check` for the same request.

## 4. `POST /basis-preview?n=6`

Body: a request.  The same prepared data (and cache) as `/check`.  Answer `{modes: [{name, two_d, axes, n_basis, captured, lengthscales, basis, kernel, functions, share, at_cap}]}`: `functions` are the first `n` columns of the basis (each scaled by its prior standard deviation, the smoothest first): images `(n_ex, n_em)` on the kept grid for the EEM, curves on `axes[0]` for the absorbance; `share` is the share of the prior variance each carries.  1.2.0: `views` = `{n, rule, source, delta, delta_noise, semivariogram: [{axis, lags, gamma, h, curves: [{kernel, gamma}]}], draws, samples, sample_ids, cumulative, rms, expected, noise_sd, ids}` (`gpchoice.views`): the empirical semivariogram of the samples as they are along every axis with the curve `s2 + a (1 - k(h / length))` of every fitted candidate; 3 draws `sqrt(a) B z` of the fitted process in the basis used and 3 samples (smallest, middle, largest), images like `functions` for the EEM; the cumulative share of the prior variance of the eigenvalues; every sample's RMS residual after the least-squares fit of the basis on its observed points and the noise SD it is expected to leave (`expected`); `{}` for a mode without a choice.  400 for `n` outside 1 to 12 or a request with a problem.

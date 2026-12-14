# Add-on `mblfplus`: non-negative latent classes (MvtBLF+ and BFP)

## 1. What it is

One page, **Non-negative latent classes** (Experimental methods), that fits the two Bayesian models of the report "Bayesian factor models for EEMs: theory"
to the EEMs of the included samples, on their raw, non-negative scale:

* **MvtBLF+**: every class is a non-negative surface of free shape over the EEM (a log-Gaussian process on a basis), and with the absorbance a non-negative
  spectrum; the scores of the samples are log-normal, with covariates on the log-scores and a correlation between classes.
* **BFP** (Bayesian PARAFAC): every class is an emission spectrum times an excitation spectrum; with the absorbance, the excitation spectrum is linked to the
  class's absorbance (Kasha's rule, `link: "kasha"`; then the class has an apparent quantum yield), or left free; optional **dark classes** (absorbance
  without fluorescence) and a **slack** (a smooth departure from a product of spectra).

The measurement error is the **smooth maximum** of a floor and a proportional part, sd(mu) = (sigma0^k + (c |mu|)^k)^(1/k), with its three parameters per
measurement learned from the data and log-normal priors set from measured instrument noise (fluorescence: floor 2 % of the median signal, c = 0.03, k = 0.6;
absorbance: floor the rounding of the instrument, 2.9e-4 AU, c = 0.0035, k = 2), or a constant variance.

The numerics are the packages `mblfplus` and `bfp` (the simplified implementation of the report), vendored in `fluoviz_addon_mblfplus/vendor/` unchanged.

## 2. From the project to the models (`core/data.py`, `server/prep.py`)

* The EEMs as the Functional PCA reads them (scatter removed as in the project, no pre-treatment), the pixels observed in at least half the samples.
* **The grid**: the points of the instrument's grid about `em_step` x `ex_step` nm apart (default 10 x 10) are **taken, never averaged** (an average has a
  smaller noise variance and the noise model, made for single pixels, would not hold). At most 2500 points.
* The absorbance (optional) cleaned like the Corrections page, every `abs_step` nm in its range (default: the excitation range). A sample without a
  spectrum is left out when the absorbance is used.
* Every mode is divided by the root mean square of its data (the priors know the scale).
* **The basis**: the eigenfunctions of a squared-exponential Gaussian process with the quadrature weights of the grid, one length-scale per axis
  (default 30 nm emission, 20 nm excitation, 30 nm absorbance), as many as keep 99.9 % of the prior variance, at most 60 (EEM) / 25 (absorbance).
* **The basis check** (`mblfplus.basis_adequacy`): the residual of the least-squares basis fit against the noise the priors expect. A basis smoother than
  the narrowest band makes the residual look like proportional noise and inflates it; the check says so before the fit and on the result.
* Covariates: numeric variables (metadata, results), centred and divided by their SD; samples without them are left out.

## 3. The Stan engine (`core/engine.py`, `engine_job.py`)

Taken from the add-on mblf: a private conda environment (CmdStan, cmdstanpy, a compiler; about 450 MB) prepared once from the page with FluoViz's
micromamba into the add-on's data folder; every fit runs there in a separate process (`engine_job.py`, which imports only the vendored packages). When this
add-on has no engine and the add-on mblf has one (the same packages), that one is used (`source: "shared"`) and never removed from here.
`FLUOVIZ_MBLFPLUS_ENGINE` names an environment to use instead (tests); `FLUOVIZ_MBLFPLUS_ENGINE_DIR` moves the engine.

The draws are thinned per chain to at most `keep` (default 400) before they leave the engine; the diagnostics are computed on all of them.

## 4. The request (`core/spec.py`)

`{"model": {kind, K, n_dark, noise, link, slack, priors}, "sampler": {preset | chains, warmup, draws, adapt_delta, max_treedepth, keep},
"input": {absorbance, covariates, grid, basis, abs_range}, "seed", "allow_few_samples", "title", "replace"}`, checked in plain English.
Presets: quick (2 chains, 300 + 300), standard (4, 1000 + 1000), thorough (4, 2000 + 2000). Default b_tau = 0.02 (see the package: on the raw scale a
looser prior lets each sample's own deviation absorb a whole class).

## 5. The result `mblfplus-N` (`core/summaries.py`, `server/payload.py`)

* Per class: its mean contribution to every mode (mean over the samples of score x shape, data units) with a 90 % band; its share of the fluorescence;
  for BFP the emission and excitation spectra with bands, the yield (Kasha link), the slack share.
* Scores of the samples (median, 90 % interval, mean, SD), published as variables `mblfplus_c<k>`, `mblfplus_c<k>_sd`, `mblfplus_d<k>` (dark classes) and
  `mblfplus_misfit` (relative residual of the EEM), each with its caveats.
* Per covariate: the ratio of every class's score between the 10th and the 90th percentile of the covariate, with its interval, the probability that it is
  above one, and the **feasible range** of that ratio (the range of the solutions the data cannot tell apart: `feasible_set`); the relative change per unit.
* The measurement error: posterior of floor, c and k against their priors, and the SD as a function of the signal with its band.
* Per sample (`/sample/<id>`): the data, the class part, the residual and each class's contribution.
* The sampler checks (R-hat, ESS, divergences, tree depth, E-BFMI) with a verdict ok / warn / bad in words.
* Caveats (FluoViz registry ids): `feasible-range`, `not-identification`, `component-size`, and when they apply `failed-checks`, `basis-truncation`
  (the two new ids are in FluoViz 1.3.3; FluoViz 1.3.2 shows them as plain notes).

The fit itself is stored in the payload (`fitted`: the package's saved fit as arrays, draws as float32) and read back when the project is opened again.

## 6. Routes (`/api/addon/mblfplus`)

`GET /engine`, `POST /engine/prepare` (job), `DELETE /engine`, `GET /defaults`, `POST /check`, `POST /fit` (job), `GET /{rid}`, `GET /{rid}/sample/{sid}`,
`GET /{rid}/export` (CSV of the scores with its notes).

## 7. Not in this version

* **Saved models** (applying a fit to new samples). The package has what it needs (`score_posterior`: the scores of new samples from any of their modes,
  with the score integral of the report); what is missing is the saved-model kind (the data recipe, the reproduction check), as the add-on mblf has it.
* Leave-one-out (the package's `loo` costs minutes per fit with the pixel-wise noise; to be run in the engine).
* Values other than EEM and absorbance as modes.

## 8. Tests

`tests/test_core.py` (grid, modes, basis check, covariates, the settings), `tests/test_api.py` (the add-on loaded by FluoViz's framework; `/defaults`,
`/check`; with `FLUOVIZ_MBLFPLUS_ENGINE`, a quick MvtBLF+ fit with the absorbance and a treatment covariate that removes 60 % of one class, and a BFP fit),
`tests/e2e/flow_mblfplus.py` (the page in a browser).

    FLUOVIZ_MBLFPLUS_ENGINE=<env> bash <FluoViz>/scripts/run_tests.sh <this folder>/tests -q -p no:cacheprovider

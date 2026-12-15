# Review of mblfplus 1.0.0: what it does not do yet

Date: 2026-12-15.

Sources compared:

* the add-on itself;
* its siblings mblf 1.2.1, som 1.1.1, autoencoders 1.2.1 and common 1.0.3;
* FluoViz 1.3.3's add-on framework and its built-in PCA, NMF and PARAFAC pages;
* the packages mblfplus and bfp 0.2.0;
* report FV-AW-04, chapters 3 to 5.

Each item says what is missing, why it matters to a user, and where the pieces already exist.

Effort is rough: S is under a day, M is one to three days, L is more.

## 1. Bugs and defects to fix first

1. **The page keeps the previous project's model and settings** (S). In `web/components/PlusState.js:38`, `P` is a module-level `reactive`. FluoViz rebuilds the page when another project opens (`store.epoch`, `main.js:35`), but `P` survives. The `immediate` watch on `P.rid` (`page.js:28`) then asks the new project for a model id it does not have. The settings card also keeps covariates that the new project may not have. The fix is to reset on `store.epoch` and to remember the settings per project through `PUT /api/state/ui`, as mblf, som and autoencoders do (`FpcaState.js:214-241`). *Done in 1.1.0: the page resets on `store.epoch` and keeps its settings and open result per project in `PUT /api/state/ui` (key `mblfplus`); a deleted result is forgotten.*
2. **The CSV export lacks the data-state notes** (S). *Done in 1.1.0: every export builds its notes with `table_notes`; variables carry `units`, and `mean_score` has its units.*
   * `router.py:190` builds the notes by hand, without `fluoviz.server.notes.table_notes`. So the rows for example data, a skipped inner-filter correction or an interpolated grid are missing.
   * Variables are published without `units`: the units appear only inside the labels, and the `mean_score` of a dark class is in absorbance units with no unit field.
3. **Chart exports carry no caveats** (S). No `ChartCard` in `PlusResults.js` gets `:caveats` or `:export-caveats`. As a result, a PNG or .rds/.fig of a class surface leaves out "the feasible set: the prior decides". *Done in 1.1.0: every ChartCard, PlusBands and EEMView of the result passes the caveats of the result (and of an empty class) to its exports.*
4. **A failed fit loses its traceback** (S). `fitting.run` deletes the job folder, so the engine's `error.json` detail is never logged. Fix: log it with `api.log`, or keep the folder of a failed job. *Done in 1.1.0: a failed fit keeps `failed-<job>.json` (the last 10) with the traceback, error.json and input.json, logs it on `fluoviz.addon.mblfplus`, and the job's error gives the last traceback line and the path.*
5. **The feasible range is drawn from posterior medians** (M). The credible interval can therefore extend past it: class 1 had 0.96 to 1.41 against a feasible range of 1.17 to 2.01. Once that happens, the "what sets the interval: the prior or the data" label is only approximate. Fix: carry the posterior spread of the bounds (`feasible_set` already has every draw) and decide the label on intervals, not on widths. *Done in 1.1.0: the bounds are computed per draw with their intervals, shown in the table and the chart, and the label (the data, the prior, both) compares intervals.*
6. **Small things** (S): *Done in 1.1.0: all eight (common 1.0.4 for the last).*
   * The "Data changed" note does not say what changed (`common.results.stale_words` does).
   * `server/results.py:require_current` is never called.
   * The cache key omits `res=sorted(p.results)`. This is harmless only until `res:` covariates are offered.
   * `api.on_remove` is not used: removing or updating the add-on during a fit leaves CmdStan running.
   * `libraries_in_server` could be `false`, since cmdstanpy runs in the engine.
   * `adequacy[].M` is the number of points; the page has to look up the basis size elsewhere.
   * `sampler.keep` is not in `payload.sampler`.
   * `common`'s manifest and `__init__` still say it is shared by "Autoencoders and SOM" only.

## 2. Model results that are computed, or nearly, but not shown

7. **Class sizes and empty classes** (S). *Done in 1.1.0: share of the class sizes with its interval, `empty` when its 5 % end is below 1 %, greyed out, and "The data use m of the K fluorescent classes".*
   * The prior shrinks class sizes, and K is only a cap. Report section 3.9 says a class shrunk to zero has a surface drawn from the prior, and that "summaries must report surfaces only for classes whose size is clearly positive".
   * The add-on draws every class as if it were real.
   * Needed: the posterior of `size`, a flag on classes whose interval reaches zero (with their pictures greyed out), and a sentence such as "the data use 2 of the 4 classes".
   * This is also the cheapest answer to "how many classes" (see item 11).
8. **Correlation between classes** (S). `Corr` is sampled and relabelled, but never shown. A K × K matrix with intervals (and P > 0) belongs in the Scores tab. It answers "do these two classes come and go together", and two classes with a correlation near +1 are often one material split in two. *Done in 1.1.0: in the Scores tab (mean, 90 % interval, P(> 0)), with a warning when the 5 % end is above 0.8.*
9. **Slack per class as a bilinearity test (BFP)** (S). Report chapter 5 recommends one reading for the two models: *Done in 1.1.0: sigma_r per class against its prior and the verdict one / group / undecided by a documented rule, with a button to fit MvtBLF+ with the same settings.*
   * fit BFP with slack;
   * where σ_r,k is near zero, the class is a fluorophore and its results stand;
   * where it is not, the class is a group.

   The add-on shows `slack_share` as a number but does not turn σ_r,k into this verdict per class. Needed: the posterior of `sigma_r`, the verdict "behaves as one fluorophore" or "a group of fluorophores", and a link to fitting MvtBLF+ for the second case.
10. **BFP's spectral deviation h (the shift)** (S, already in the package). `BFP(deviation=True, h_n_basis, h_scale)` models a per-sample shift. Report appendix D sets out how to tell shifts, quenching and residual inner filter apart. The add-on never offers it. It needs a switch in Advanced and a picture of h per sample or class. *Done in 1.1.0: switch in the settings card (BFP linked to the absorbance), its settings under Advanced, h per class with its band and size, sigma_h in Checks. Note: in the package h is per class, not per sample.*

## 3. Choosing the model: the largest gap for real use

11. **How many classes, and MvtBLF+ or BFP** (M to L).
    * Today the user guesses K and the model.
    * The package has `loo()`, `marginal_log_likelihood()` and `diagnostics.one_se_rule`. Report section 5.4 names sample-wise LOO as the way to say whether a constraint costs fit.
    * Proposed: a `/scan` job, as som and autoencoders have. It fits K = 1 to K_max for one or both models in the engine and reports, per fit:
      * the class sizes (item 7);
      * elpd with its SE, and the one-SE choice;
      * Pareto k;
      * the convergence verdict;
      * the width of the feasible set.
    * LOO with pixel-wise noise costs minutes, so it must run in the engine job, not in the server.
    * The PARAFAC page's traffic-light checklist (`routers/parafac.py:594-727`) is the model for the verdict.

    *Done in 1.1.0: `POST /scan` (job `mblfplus-scan`) fits K_min to K_max (at most 5) for MvtBLF+, BFP or both, one engine job per fit with the progress of
    the whole scan and Cancel; per fit the classes used, elpd with its SE and p_loo, the samples with Pareto k > 0.7, the convergence verdict, the chain
    agreement, the widest feasible shear and the times; the best elpd, the one-SE choice (`one_se_rule`), the paired differences to the best, and a
    traffic-light checklist with a verdict in words. Kept as its own result kind `mblfplus-scan` (SPEC 5b says why); the page's card "How many classes, and
    which model" has its own result bar, the chart with error bars, the table and "Fit this one".*
12. **Stability across seeds** (M). Fit with several seeds or chains, match the classes (`identification.congruence_features`), and report the congruence. This is the analogue of PARAFAC's random-start check and NMF's restart stability. Label switching between chains currently shows only as a high R-hat. *Done in 1.1.0: in the scan, "Check the stability with more than one seed" (3 by default) matches the classes of every seed to the first (congruence of the posterior mean shapes, Hungarian assignment within fluorescent and dark classes) and gives per class the smallest congruence with a verdict (same 0.95, similar 0.85, not reproduced); every fit, scanned or not, says whether its chains landed on different solutions (per-chain relabelled means compared by congruence), in the Checks tab and the verdict.*
13. **Sample-wise LOO as variables** (M). Publish `mblfplus_loo` and `mblfplus_pareto_k` per sample, and add a "most surprising samples" table, as mblf does. These replace the in-sample misfit as the outlier signal. *Done in 1.1.0: "Compute the leave-one-out" (on by default for every preset: it costs about 1 % of a quick fit on the test data) runs the package's PSIS-LOO in the engine after sampling (400 draws, 32 importance draws); `mblfplus_loo` (held-out log density per measured value) and `mblfplus_pareto_k` with units and caveats; the Samples tab lists the most surprising samples (by the misfit, marked in-sample, when the LOO is off) and the Checks tab gives elpd, p_loo and the samples with k > 0.7.*

## 4. Using the model on samples

14. **Saved models and applying a fit to new samples** (L; SPEC section 7 defers it).
    * mblf, som and autoencoders all do this with `common.freeze`; mblfplus is the only model add-on that cannot.
    * The parts it needs:
      * `api.add_saved_kind` with a freezer (the data recipe, the grid, the basis and the thinned draws), plus the reproduction check `check_reproduces`;
      * an `Applier` built on the package's `score_posterior`, which needs the draws and numpy but not Stan;
      * outputs `mblfplus_c<k>` with their intervals, and a status `inside` / `unusual` / `outside` from the misfit against the training quantiles.
    * It also unblocks a gap outside the add-on: today an LDA, PLS-DA or cluster model built on `res:mblfplus-N:*` scores cannot be saved (`saved_kinds/_inputs.py:150-152`).
    * *Done in 1.1.0: the saved-model kind `mblfplus` (`kinds/`): the freezer keeps the thinned draws (200, float32), the bases, the scale, the covariates and the clean-up of the absorbance; a save is refused when the training scores through the score integral are too far from the fit's (median ratio above 1.16 or largest above 1.65) or when the recipe does not give the training data back. The applier publishes the scores with their SD and 90 % interval, the misfit, the log density per value, the absorbance against its prediction from the EEM and inside / unusual / outside against the training samples (leave-one-out when the fit has it); inspect shows the sample, the fit, the residual and each class's part. An LDA on `res:mblfplus-N:*` scores is now saveable (tested).*
15. **Excluded samples in the page** (M). PCA and NMF project excluded samples on the page (`/pca/{rid}/projection`). Same `score_posterior` route, without saving a model. *Done in 1.1.0: `GET /{rid}/projection` scores the samples not in the fit (excluded, or without the absorbance or a covariate) with the frozen model; the Scores tab shows them among the training samples with their intervals and how typical they are.*
16. **Prediction between modes** (M). Report section 3.12: MvtBLF+ "keeps what MvtBLF answers: prediction between modes". `model.predict(target, sources)` exists. Example: predict the absorbance spectrum from the EEM alone, with the band, and compare it with the measured one. This is mblf's One sample tab. It also answers "does this sample's absorbance match its fluorescence", which flags inner-filter problems. *Done in 1.1.0: `GET /{rid}/sample/{sid}?predict=absorbance|fluorescence`; the Samples tab has the view "Predicted from the other measurement" (band, measured, residual and a sentence), and the fit publishes `mblfplus_abs_surprise` (root mean square z, in-sample, with its caveats).*
17. **Samples that lack a mode** (M). A sample without an absorbance spectrum is dropped (here S03). The Stan data already take missing values (`NaN` = not observed in `predict`). mblf's "use samples that lack a mode" switch is the model to follow. *Done in 1.1.0: the switch "Use samples that lack the absorbance" (`input.partial`); the package needed no change (its Stan data and tests already cover a whole missing mode in Python and R). Their scores come from the EEM alone; their absorbance misfit is empty.*

## 5. Connecting to the rest of FluoViz

18. **Classes as images in Clustering and LDA** (S). Fill `payload["component_images"]` with `component_images_payload`, as PCA, NMF, PARAFAC and autoencoders do. Without it, the scores in Clustering are not marked as scores and a direction cannot be drawn as an EEM. *Done in 1.1.0.*
19. **Comparison with PARAFAC, NMF and OpenFluor** (M).
    * BFP is a Bayesian PARAFAC, so the first question a user asks is "are these the PARAFAC components?".
    * `fluoviz.analysis.parafac.matching` (`tcc_matrix`, `match_loadings`) and `component_similarity` already do it for PARAFAC.
    * Needed:
      * a "Compare with a PARAFAC result" panel giving Tucker congruence per class, with intervals over draws;
      * for BFP, an export in OpenFluor format (emission and excitation per class, with bands).

    *Done in 1.1.0 for PARAFAC and OpenFluor: `GET`/`POST /{rid}/compare` (`core/compare.py`) gives the Tucker congruence of every class with every component of a PARAFAC model of the project or of a pasted OpenFluor table (read by FluoViz's own parser), with a 90 % interval over the draws, Hungarian pairs and the verdict (0.95 same, 0.85 similar); BFP compares the emission and excitation spectra, MvtBLF+ the surface with the outer product of the spectra. `export?what=openfluor` writes the BFP posterior medians in FluoViz's OpenFluor format; the bands cannot go in that file, so the notes point to the spectra export. Not done: NMF, which the item names but the task did not cover.*
20. **A "Use" section** (S). As som, autoencoders and mblf have: *Done in 1.1.0: the seventh tab Use.*
    * the list of published variables;
    * buttons "Cluster the samples on their class scores" (`#/cluster?keys=res:ID:...`) and "Plot them";
    * all downloads in one place;
    * a methods paragraph with references and a Copy button (`/{rid}/methods`).

## 6. Exports

21. **More than the scores** (S to M). `/{rid}/export?what=` should also give: *Done in 1.1.0: scores, classes, spectra, covariates, noise, diagnostics, samples and draws, each with its notes. The draws zip is read back by the Python packages; the R package reads only its own .rds files (packages unchanged), so the README in the zip explains reading it in R.*
    * the class surfaces and absorbance spectra with their 5/50/95 % bands (npz and CSV);
    * for BFP, the emission and excitation spectra and the yields;
    * the covariate effects with their feasible ranges;
    * the measurement-error posterior;
    * the diagnostics table;
    * the fitted and residual values per sample;
    * the thinned draws, for re-analysis in R or Python with the same packages: `NonNegativeFactorModel.save` gives exactly the folder the R and Python `load` read.
22. **Reproducibility record** (S). Store the add-on, FluoViz, package and CmdStan versions and the seed in the payload and the summary, as autoencoders does (`versions`). *Done in 1.1.0: `versions` in the payload, the summary, the Checks tab, the diagnostics CSV and the methods paragraph.*

## 7. Settings the package has and the page does not offer

23. **Category covariates** (M). Only numeric covariates are offered. A treatment or a site is the common case; the model takes 0/1 indicators. mblf's `/contrast` (any two levels) is the route to copy. *Done in 1.1.0: metadata with levels (at most 8) coded as 0/1 indicators against a chosen reference or sum-to-zero; every level reported as the ratio of the scores to the reference (or the average of the levels) with its interval, P(increase) and feasible range; `/contrast` for any two levels; saved models code new samples the same way, and an unknown level makes the covariates of that sample unknown with the reason; the exports, the methods and the scan carry them.*
24. **Priors and noise priors** (S). Only `b_tau`, `a_tau`, `sigma_beta` and `amp_median` can be set. The following are fixed: *Done in 1.1.0: noise priors per measurement, lkj_eta, b_size, nu, and BFP's slack and h scales, numbers of basis functions and lengthscales, with ranges and Back to the defaults.*
    * `noise_priors`: the floor, cv and sharpness medians and sds from report 05;
    * `lkj_eta`, `b_size`, `nu`;
    * BFP's `slack_scale`, `slack_n_basis` and lengthscales.

    A user with another instrument cannot change the noise prior, which is the prior most likely to be wrong for their data.
25. **Basis choices** (M). The add-on offers only a squared-exponential GP basis on a decimated grid. mblf also offers a tensor-product basis and an FPCA basis, and a tensor-product basis would lift the 2500-point limit. The EEM basis hit its 60-function cap on the test data, so `max_basis` should be raised automatically, or the page should suggest it. *Done in 1.1.0: when the cap binds, /check reports how many functions are needed and the page offers a one-click raise (chosen over raising it automatically, which would silently make fits slower). `input.eem_basis` chooses the GP basis on the grid or a tensor-product basis (emission x excitation), which allows grids of up to 8000 points instead of 2500. An FPCA basis is not offered: a class is the exponential of a surface in the span of the basis, and data-driven components near zero where the samples have little signal would hold every class to a floor there (SPEC section 2).*
26. **A one-click recommended request** (S), as `runRecommended` in som and autoencoders: K from the scan (item 11) or 2, the absorbance if present, the quick preset. *Done in 1.1.0: "Use the recommended settings" (K = 2 until the scan of item 11 exists).*

## 8. Documentation and tests

27. Add `docs/api.md` and `docs/ui.md`, and the help-contract test (`test_help_*`: every UI word appears in `docs/ui.md`), as the siblings have.
28. Add a caveats test (`test_caveats_*`) and, with item 14, `test_kind_*` and `test_api_models`.
29. Run the browser flow with `--kind bfp` after the relabelling fix. Its one BFP run failed on that bug. *Done in 1.1.0: `--kind bfp --slack` (with the deviation h) passes, 76 checks.*

## Suggested order

1. Items 1 to 6, the defects: one patch release, 1.0.1.
2. Items 7 to 10, 18, 20 and 22: cheap, mostly display. This turns 1.0 into something a reader can interpret correctly (1.1.0).
3. Item 11 (the scan with LOO) and 13: the main question a user cannot answer today (1.2.0).
4. Item 14 (saved models), 15 and 16: putting the model to use on new samples (1.3.0).
5. Items 19, 21, 23 to 25, as needed.

Not possible for any add-on today: undo/redo of results, and a report generator (FluoViz has neither).

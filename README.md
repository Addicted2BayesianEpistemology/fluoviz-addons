# FluoViz add-ons

Optional tools for FluoViz (an explorer for fluorescence excitation-emission matrices) that are **not part of its installation**: they need large libraries that most people never use.  A person installs one with a single button, **Settings → Add-ons → Install**; FluoViz downloads the add-on and the extra libraries it needs into its private environment, and the new page appears in the menu.  Nothing changes for people who never install one.

| add-on | what it adds | extra libraries |
|---|---|---|
| `autoencoders` | autoencoders (AE) and variational autoencoders (VAE) for EEMs and absorbance, also **functional** versions on the coefficients of the Functional-PCA bases with a `smoothify` penalty; latent-space tools, tools that show which nonlinear trend each code fits, anomaly detection, saved models; advanced training settings; samples that lack part of the domain are handled | PyTorch (CPU), about 130 MB |
| `mblf` | **Bayesian multimodal latent factors** (mblf-python, Ursino, Epifani and Trovò) of EEMs, absorbance spectra and other values, with covariates: shared factors with credible bands, how much of each mode the others predict, predictions of any mode of a sample with the uncertainty split into four parts, every choice of predictors compared held out (coverage, PIT), saved models | none at install; the page prepares a private **Stan engine** once (CmdStan + compiler, about 450 MB, inside the add-on's folder) |
| `mblfplus` | **Bayesian non-negative latent classes** of EEMs (MvtBLF+ and BFP, the Bayesian PARAFAC), alone or with the absorbance spectra and covariates: classes with credible bands, BFP's emission and excitation spectra, the Kasha link to the absorbance with apparent yields, dark classes, a measurement error learned from the data (a floor and a proportional part), covariate effects on the classes with the range the data cannot decide (the feasible set) | none at install; the same private **Stan engine** as `mblf` (prepared once, about 450 MB; when `mblf` has it, it is used) |
| `common` | **shared code** of the model add-ons (reading the project's data as functions, the limits of the checks, saving and reopening models, the small pieces of their pages and guides). It has no page and is never installed on its own: FluoViz adds it when you install `autoencoders`, `som`, `mblf`, `mblfplus` or `treatment`, and removes it with the last of them | none |
| `som` | self-organising maps (SOM) of EEMs and absorbance, on the pixels or on the coefficients of the Functional-PCA bases (functional version), with a choice of distance (plain or regularised Mahalanobis), prototypes and planes on the grid, groups, held-out checks, saved models | none (numpy and scipy, already in FluoViz) |
| `treatment` | *optional and experimental*: two pages for treatment studies. **Removals**: the removal of peaks, regions, PARAFAC components, absorbance and other variables across a step, from paired samples, with intervals, what each peak or region is made of, and how far that damps or reverses the difference between two of them. **Dose series**: the fraction of every read-out that remains against the dose of activated carbon, with a fitted curve and its band, the dose for a stated removal with its interval, and on request an apparent Freundlich isotherm with its ranges and warnings | none (numpy and scipy, already in FluoViz) |

The shared add-on [`addons/common`](addons/common/docs/README.md) is a **library add-on** (`"library": true` in its manifest) and the other two name it in `requires_addons`; this is a feature of the FluoViz framework (`docs/modules/addons.md`, "Add-ons that need other add-ons"), so the add-ons here need a FluoViz that has it.

Specification of the first add-on: [`addons/autoencoders/SPEC.md`](addons/autoencoders/SPEC.md); user note: [`docs/README_user.md`](addons/autoencoders/docs/README_user.md).  Second add-on: [`addons/som/SPEC.md`](addons/som/SPEC.md) (the long brief is [`PROMPT.md`](addons/som/PROMPT.md)), user note [`docs/README_user.md`](addons/som/docs/README_user.md).  Third add-on: [`addons/mblf/SPEC.md`](addons/mblf/SPEC.md), user note [`docs/README_user.md`](addons/mblf/docs/README_user.md), routes [`docs/api.md`](addons/mblf/docs/api.md).  Fourth add-on: [`addons/mblfplus/SPEC.md`](addons/mblfplus/SPEC.md), user note [`docs/README_user.md`](addons/mblfplus/docs/README_user.md).  The framework that loads add-ons (manifest, index, the `register(api)` hook) is documented in FluoViz itself (`docs/modules/addons.md`, `docs/modules/addons_core.md`).  The treatment pages: [`addons/treatment/SPEC.md`](addons/treatment/SPEC.md), user note [`docs/README_user.md`](addons/treatment/docs/README_user.md).

## Layout

```
addons/<id>/manifest.json            what it is, what it needs, what it adds to the menu
addons/<id>/<python_package>/        the Python code (register(api) is the entry point)
addons/<id>/web/                     the pages and the Help guide (ES modules loaded by the browser)
addons/common/                       the shared code (library add-on): the other add-ons import fluoviz_addon_common and /addon-web/common/web/*.js
addons/<id>/tests/                   the tests of the add-on
scripts/build_addon.py               builds dist/<id>-<version>.zip and dist/index.json
```

## Install

In FluoViz open **Settings → Add-ons** and press **Install** next to the add-on.  FluoViz downloads the files of the latest release of this repository (`index.json` and one zip per add-on, checked against their sha256) and the extra libraries the add-on needs, into its own private folder.  **Remove** takes it away again.  Add-ons are programs that run on your computer: install them only from sources you trust.

## Publish a release

```bash
git tag v1.0.0 && git push --tags         # a tag starts .github/workflows/release.yml: it builds dist/ and attaches it to a GitHub release
```

The Install button always reads `https://github.com/<owner>/fluoviz-addons/releases/latest/download/index.json`, so the **latest** release must contain the index and the zips of EVERY add-on that should stay installable.

**Older FluoViz versions keep being served.**  The workflow builds with `--keep-release latest`: the new index also lists the entries (and carries the zips) of the release that was latest until then.  FluoViz offers, per add-on, the newest version that fits it (`requires_fluoviz`) and picks the shared add-on the same way, so when the add-ons start to need a newer FluoViz, a person who has not updated FluoViz is still offered the versions that run there.  An old entry is dropped only when a newer version of the same add-on asks for exactly the same FluoViz versions.  Release v1.2.0, for example, offered FluoViz 1.2.0 common 1.0.1, autoencoders 1.1.2, som 1.0.2 and mblf 1.0.0, and FluoViz 1.1.0 common 1.0.0, autoencoders 1.1.0 and som 1.0.0 (mblf is listed there as "needs FluoViz 1.2.0").  Test: `addons/common/tests/test_index_versions.py` (against FluoViz's own choice code).

| add-ons release | for FluoViz | versions |
|---|---|---|
| v1.11.0 | 1.3.2 or newer | common 1.0.4, autoencoders 1.2.1, som 1.1.1, mblf 1.2.1, mblfplus 1.4.0, treatment 1.0.0 (new: removals across a step and dose series of activated carbon with apparent isotherms; FluoViz shows its own caveats as plain notes) |
| v1.11.0 (kept from v1.4.0) | 1.3.0–1.3.1 | common 1.0.2, autoencoders 1.2.0, som 1.1.0, mblf 1.2.0 |
| v1.11.0 (kept from v1.3.0) | 1.2.x | common 1.0.1, autoencoders 1.1.2, som 1.0.2, mblf 1.1.0 |
| v1.11.0 (kept from v1.1.0) | 1.1.x | common 1.0.0, autoencoders 1.1.0, som 1.0.0 |
| v1.10.0 | 1.3.2 or newer | common 1.0.4, autoencoders 1.2.1, som 1.1.1, mblf 1.2.1, mblfplus 1.4.0 (mblfplus: the Gaussian-process basis chosen on the scale of the model — kernel, length-scales and amplitude fitted to the log-shapes, truncation on the latent scale, functions added until the samples are resolved, prior class shapes as draws; the theory audit: feasible set within the noise, BFP yield in the data's units, weighted congruence on the EEM excitation, log-scores for clustering, smooth-max noise in point placement, slack share of the light, adaptive LOO importance draws, fit time with the basis size) |
| v1.10.0 (kept from v1.4.0) | 1.3.0–1.3.1 | common 1.0.2, autoencoders 1.2.0, som 1.1.0, mblf 1.2.0 |
| v1.10.0 (kept from v1.3.0) | 1.2.x | common 1.0.1, autoencoders 1.1.2, som 1.0.2, mblf 1.1.0 |
| v1.10.0 (kept from v1.1.0) | 1.1.x | common 1.0.0, autoencoders 1.1.0, som 1.0.0 |
| v1.9.0 | 1.3.2 or newer | common 1.0.4, autoencoders 1.2.1, som 1.1.1, mblf 1.2.1, mblfplus 1.3.0 (mblfplus: the Domain step chooses the points by share — all the data, evenly spread with the mean spacing worked out, or placed where the samples bend (de Boor's equidistribution against the noise) — with views of the kept points and an estimate of the fit time; the kernel is chosen on all the data in the ranges; earlier models give the same points) |
| v1.9.0 (kept from v1.4.0) | 1.3.0–1.3.1 | common 1.0.2, autoencoders 1.2.0, som 1.1.0, mblf 1.2.0 |
| v1.9.0 (kept from v1.3.0) | 1.2.x | common 1.0.1, autoencoders 1.1.2, som 1.0.2, mblf 1.1.0 |
| v1.9.0 (kept from v1.1.0) | 1.1.x | common 1.0.0, autoencoders 1.1.0, som 1.0.0 |
| v1.8.0 | 1.3.2 or newer | common 1.0.4, autoencoders 1.2.1, som 1.1.1, mblf 1.2.1, mblfplus 1.2.0 (mblfplus: the Gaussian-process basis of the EEM and the absorbance chosen from the data — the kernel among four by likelihood, length-scales fitted on the observed points, the number of functions by the share of prior variance left out with a check against the fitted noise; five views to judge it: kernels, semivariogram, draws, truncation, residuals; every choice can be overridden) |
| v1.8.0 (kept from v1.4.0) | 1.3.0–1.3.1 | common 1.0.2, autoencoders 1.2.0, som 1.1.0, mblf 1.2.0 |
| v1.8.0 (kept from v1.3.0) | 1.2.x | common 1.0.1, autoencoders 1.1.2, som 1.0.2, mblf 1.1.0 |
| v1.8.0 (kept from v1.1.0) | 1.1.x | common 1.0.0, autoencoders 1.1.0, som 1.0.0 |
| v1.7.0 | 1.3.2 or newer | common 1.0.4, autoencoders 1.2.1, som 1.1.1, mblf 1.2.1, mblfplus 1.1.0 (mblfplus: the page in nine steps with the domain and the basis (GP or tensor product) as steps of their own; how many classes and which model, by leave-one-out; saved models applied to new samples; samples not in the fit; the absorbance predicted from the EEM; samples without the absorbance; category covariates; comparison with PARAFAC and the OpenFluor file; class sizes, correlation, the slack verdict and the deviation h; every export with its notes, a methods paragraph; FluoViz 1.3.4 explains its three new caveats. common: the space after a verdict's title in every add-on) |
| v1.7.0 (kept from v1.4.0) | 1.3.0–1.3.1 | common 1.0.2, autoencoders 1.2.0, som 1.1.0, mblf 1.2.0 |
| v1.7.0 (kept from v1.3.0) | 1.2.x | common 1.0.1, autoencoders 1.1.2, som 1.0.2, mblf 1.1.0 |
| v1.7.0 (kept from v1.1.0) | 1.1.x | common 1.0.0, autoencoders 1.1.0, som 1.0.0 |
| v1.6.0 | 1.3.2 or newer | common 1.0.3, autoencoders 1.2.1, som 1.1.1, mblf 1.2.1, mblfplus 1.0.0 (new: non-negative latent classes, MvtBLF+ and BFP; FluoViz 1.3.3 explains its two caveats on the help page, 1.3.2 shows them as plain notes) |
| v1.6.0 (kept from v1.4.0) | 1.3.0–1.3.1 | common 1.0.2, autoencoders 1.2.0, som 1.1.0, mblf 1.2.0 |
| v1.6.0 (kept from v1.3.0) | 1.2.x | common 1.0.1, autoencoders 1.1.2, som 1.0.2, mblf 1.1.0 |
| v1.6.0 (kept from v1.1.0) | 1.1.x | common 1.0.0, autoencoders 1.1.0, som 1.0.0 |
| v1.5.0 | 1.3.2 or newer | common 1.0.3, autoencoders 1.2.1, som 1.1.1, mblf 1.2.1 (warnings on what the results can and cannot tell you, with links to FluoViz's help page; notes beside the CSV files; MBLF fixes D20–D22 — all need FluoViz 1.3.2's caveats and CSV notes) |
| v1.5.0 (kept from v1.4.0) | 1.3.0–1.3.1 | common 1.0.2, autoencoders 1.2.0, som 1.1.0, mblf 1.2.0 |
| v1.5.0 (kept from v1.3.0) | 1.2.x | common 1.0.1, autoencoders 1.1.2, som 1.0.2, mblf 1.1.0 |
| v1.5.0 (kept from v1.1.0) | 1.1.x | common 1.0.0, autoencoders 1.1.0, som 1.0.0 |
| v1.4.0 | 1.3.0 or newer | common 1.0.2, autoencoders 1.2.0, som 1.1.0, mblf 1.2.0 (tensor-product bases and the trilinear share — all need FluoViz 1.3.0's `fluoviz.analysis.fpca.trilinear`; mblf: a basis from a fitted functional PCA, centring and scaling of values and covariates, every category selectable) |
| v1.4.0 (kept from v1.3.0) | 1.2.x | common 1.0.1, autoencoders 1.1.2, som 1.0.2, mblf 1.1.0 |
| v1.4.0 (kept from v1.1.0) | 1.1.x | common 1.0.0, autoencoders 1.1.0, som 1.0.0 |
| v1.3.0 | 1.2.0 or newer | common 1.0.1, autoencoders 1.1.2, som 1.0.2, mblf 1.1.0 (mblf: a basis from a functional PCA, more than 150 basis functions on request, log scale / centring / scaling of what the model sees, principal components of the values, any two categories compared and categories as samples, the residual of a prediction) |
| v1.3.0 (kept from v1.1.0) | 1.1.x | common 1.0.0, autoencoders 1.1.0, som 1.0.0 |
| v1.2.0 | 1.2.0 or newer | common 1.0.1, autoencoders 1.1.2, som 1.0.2, mblf 1.0.0 (all need the searchable pickers of FluoViz 1.2.0: `VarSelect` with `items` and `keep-open`) |
| v1.2.0 (kept from v1.1.0) | 1.1.x | common 1.0.0, autoencoders 1.1.0, som 1.0.0 |

## Build the files that the Install button downloads

```bash
python scripts/build_addon.py            # every add-on  ->  dist/
python scripts/build_addon.py --keep-release v1.1.0     # also list (and copy) the add-ons of release v1.1.0, for the FluoViz versions they serve; --keep-from <folder> for a local copy
```

`dist/index.json` lists the add-ons (sha256, size, manifest); FluoViz reads it from the **source** set in *Settings → Add-ons → Where add-ons come from*: a web address (for example the assets of a release of this repository) **or a folder** (copy `dist/` to a USB stick or a shared drive and choose that folder).  *Install from a file* installs a single `.zip` without any index.

## Develop an add-on against a FluoViz checkout

```bash
cd <FluoViz folder>
# FLUOVIZ_ADDONS_DEV lists folders; a folder that holds add-on folders (like addons/) loads every one of them, so the shared add-on is always there
FLUOVIZ_ADDONS_DEV=<this repository>/addons bash start.sh
# tests (PyTorch must be installed in FluoViz's private environment, as the Install button does; the tests find the shared add-on by themselves):
bash scripts/run_tests.sh <this repository>/addons/autoencoders/tests -q -p no:cacheprovider
bash scripts/run_tests.sh <this repository>/addons/som/tests -q -p no:cacheprovider
bash scripts/run_tests.sh <this repository>/addons/common/tests -q -p no:cacheprovider
bash scripts/run_tests.sh <this repository>/addons/treatment/tests -q -p no:cacheprovider
# the multimodal latent factor tests that fit a model need a Stan engine (an environment with cmdstan, cmdstanpy, xarray, numpy, scipy); without it they are skipped
FLUOVIZ_MBLF_ENGINE=<that environment> bash scripts/run_tests.sh <this repository>/addons/mblf/tests -q -p no:cacheprovider
FLUOVIZ_MBLFPLUS_ENGINE=<that environment> bash scripts/run_tests.sh <this repository>/addons/mblfplus/tests -q -p no:cacheprovider
```

`FLUOVIZ_ADDONS_DEV` loads the working copy in place (no download, no copy, no libraries installed).  An add-on that needs the shared add-on (`requires_addons`) only starts when the shared add-on is loaded too: name the folder `addons` as above, or list both folders separated by `:` (`;` on Windows).

### What goes into the shared add-on

Only code that **two add-ons would otherwise copy**, and that does not belong to one add-on's idea (a network, a map): the steps of reading the project's data, of freezing a result as a saved model, of the limits of a check, the pieces of the pages. Classes that are written into saved model files stay in their add-on (a saved file records where its classes live), and the shared add-on keeps its Python and browser interface stable within a major version (`requires_addons: {"common": ">=1.0.0,<2"}`): a change that would break an add-on is a new major version, released together with the add-ons that need it.

## Requests to FluoViz core

Open: the browser keeps one page for every add-on (`router.js` gives all the sidebar entries of an add-on the same `key`), so an add-on with two entries shows the page that was opened first. `treatment` has one page module that reads the address, which works with or without this limit; a key that holds the id of the entry would remove it.  Done in FluoViz 1.2.0: `VarSelect` with `items` (the Self-organising map's **Index** picker now uses it) and `keep-open` (the "Add a variable / value / covariate" fields of the three add-ons stay open while several variables are added).

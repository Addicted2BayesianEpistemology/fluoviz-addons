# Non-negative latent classes add-on: the interface (contract for the Help guide and for the tests)

*Words in bold are labels the page shows exactly; the Help guide (`web/help.js`) quotes them with `<Ui>`, and a test (`tests/test_help_mblfplus.py`) looks for every bold label in the files of `web/` (or in the step frame of FluoViz) and for every `<Ui>` word of the guide in this file.  Words in "quotes" are shown but written by the server (the labels of `/defaults`) or by FluoViz's own pages.  Words in `code font` are not shown (test hooks, routes).  What the numbers mean: `SPEC.md`, `docs/api.md`.*

## Where things are

* Sidebar: group "Experimental methods", item **Non-negative latent classes** with the badge **add-on**.  Route `/mblfplus`, page title **Non-negative latent classes (add-on)**, `needsData`.
* Help: the guide tab of the add-on (`#/help?tab=addon:mblfplus:mblfplus`); the button **How to read this** in the page head opens it.
* EEM pictures are drawn with FluoViz's `EEMView` and follow the setting *Axes of fluorescence maps*; the server sends images `(n_ex, n_em)`.
* One stepper of nine steps above ONE panel, like Functional PCA and the add-ons mblf, som and autoencoders (FluoViz's `FpcaStepper` and `FpcaFrame`, fed by the page's own state through `provideFpca`).

## Page head

* Title **Non-negative latent classes (add-on)**, pill **add-on**, a lead paragraph, **How to read this**.
* Result bar (`ResultBar kind="mblfplus"`): the fitted models (`mblfplus-N`), "Save this model", and for an outdated model **Fit again with the same settings**.  In steps 6 to 9, beside the title of the open model: **Put the settings of this model in steps 1 to 4** (opens step 4).
* While a fit runs and step 5 is not shown, its progress (**Fitting the model**) is above the stepper; the same for a scan (**Comparing the models**) when step 4 is not shown.

## The stepper

**1 · What to model** · **2 · Domain** · **3 · Basis** · **4 · Model and sampler** · **5 · Fit** · **6 · Results** · **7 · Prediction** · **8 · Checks** · **9 · Use**.  Every step has its title, the box **What this step does and what to check** (steps 1 to 5 and 7), its problems and **Back** / **Next** (step 5: **Results**).  A step with a problem shows a warning sign.  The step shown is remembered with the project.

## Step 1 · What to model

* Head button **Use the recommended settings** (MvtBLF+, 2 classes, the absorbance when there is one, a quick look, no covariates; opens step 5).
* Card **Measurements**: the EEMs always; **Use the absorbance spectra**; **Use samples that lack the absorbance** (when some samples have no spectrum).
* Card **Covariates (optional)**: **Numbers** (one box per numeric metadata column) and **Categories** (one box per column with levels; then **Against a reference level** with the level to compare with, or **Against the average of the levels**).
* Card **The samples of the model**: the sentence **This model:**, **Samples used**, **Left out**, **Without the absorbance**, the table **Sample left out** / **Why**, and a warning under 10 samples.

## Step 2 · Domain

* Card **Fluorescence (EEM)**: **Limit the emission range** and **Limit the excitation range** (each with **From (nm)** / **To (nm)**), **Minimum coverage of a pixel** (0.05 to 1), **Points of the model**: **Automatic** / **All the data** / **Evenly spread** / **Where the samples bend** (and **Spacings (earlier version)** for a model fitted before 1.3.0, with its spacing fields), **Share of the points kept (%)** for the two shares; a sentence says how many points and wavelengths that gives and their mean spacing in nm.
* Card **Absorbance** (with the absorbance): **Limit the range of the absorbance (otherwise the excitation range)**, **Points of the model** as above with **Share of the wavelengths kept (%)**.
* **The domain back to the defaults**; **Change the scatter removal (Corrections)**.
* Numbers **Points of the model** (against the limit of the basis: 2500 with the Gaussian process on the grid, 8000 with the tensor product; a bar under them), **Wavelengths taken**, **Pixels in the domain**, **Absorbance wavelengths**, **A fit may take** (rough; a callout beyond 2 h, critical beyond 12 h, which never blocks the fit); the chart **Points of the model** (taken / in the domain but not taken / not in the domain), **The points of the model over the mean EEM**, **Where the samples bend** along the emission, the excitation and the absorbance (with the adaptive placement: the density, 1 = even, and the wavelengths kept), **Mean EEM of the included samples**, **Absorbance: the wavelengths taken**.  Step 5's card **What will be fitted** has the rows Domain (how the points are taken) and **A fit may take**.  Too many points, or fewer than 20, is a problem of the step.

## Step 3 · Basis

* Card **Basis of the EEM**: **Gaussian process on the grid** / **Tensor product (emission x excitation)** with a sentence each.
* Card **Kernel, length-scales and size** (1.2.0): for **Fluorescence (EEM)** and, with the absorbance, **Absorbance**: **Kernel** (**Chosen from the data**, or a kernel by the words of `/defaults` `basis_choices`: "Squared exponential (infinitely smooth)", "Matern 5/2 (twice differentiable)", "Matern 3/2 (once differentiable)", "Exponential (continuous, rough)"), **Length-scales** (**Fitted to the data** / **Given**, with the length-scale fields when given), **Number of functions** (**By the truncation rule** / **Given**, with "The number of basis functions of the EEM" when given, else **Share of the prior variance left out (delta)** for that measurement and "The largest number of basis functions of the EEM"); **The basis back to the defaults**.
* Card **What the data chose** (from `/check`): per measurement a sentence (the kernel, how much better it fits than the next, the length-scales, the samples and points, the number of functions and the share they leave out), a table **Kernel** / **Length-scales (nm)** / **Functions** / **Prior variance left out**, the table **Candidate kernel** / **Length-scales (nm)** / **Log-likelihood against the best**, the notes (too few samples, a length-scale at the end of the range, samples left out of the choice), and **Keep these as given values**; then (1.2.0) the views of the choice, picked by **Kernels** / **Semivariogram** / **Draws** / **Truncation** / **Residuals** (from `/check` for the kernels, `/basis-preview` `views` for the rest, so every setting redraws them): a bar per candidate kernel ("How well each kernel fits the EEM"; with a given kernel and length-scales "Only the … kernel was fitted"), the semivariogram along every axis with the curve of every kernel, three samples and three draws (EEM pictures, or curves for the absorbance), the share left out against the number of functions with delta, the noise level and the basis used, and the residual of every sample over the noise. Since 1.4.0 (scale `latent`) the table also has **Scale** and **Amplitude of the log-shapes**, the semivariogram is of the log-shapes ("Semivariance of the log-shapes"), the draws are "Class shapes from the prior next to real samples" (unit area, y axis "Shape (unit area)"), and **Functions** may say "raised so that the basis resolves the samples". A model of an earlier version shows above the kernel settings "This model chose its basis as FluoViz-mblfplus did before 1.4.0 …" with **Choose it on the scale of the log-shapes**.
* Card **Does the basis resolve the data?**: the table **Measurement** / **Points** / **Basis functions** / **Kernel** / **Length-scales (nm)** / **Prior variance kept** / **Residual / expected** / **Resolves the data** with the verdicts **resolves the data**, **too smooth for the data**, **no check (too little signal)**; when the basis stops at its largest number, a button that raises it (its words come from the server: "Raise the largest number of basis functions of the EEM to N"); when what the basis leaves out is larger than the noise the data show, a button with a smaller share left out for that measurement (its words also come from the server).
* Card **The first basis functions**: six EEM functions with their share of the prior variance, and the chart **The first basis functions of the absorbance**.

## Step 4 · Model and sampler

* Card **Model**: **Which model** (**MvtBLF+ (free shape)** / **BFP (Bayesian PARAFAC)**), **Classes** (**Fluorescent classes**, **Dark classes**), for BFP **Excitation and absorbance** (**Linked to the absorbance** / **Free**), **Allow a smooth departure from a product (slack)**, **Allow a deviation from Kasha’s rule (h)** and the BFP fields of `/defaults`.
* Card **Measurement error**: **Floor, then proportional** / **Constant**; the fold **Priors of the measurement error** (per measurement).
* Card **Other priors**: the fold **The priors of the scores, the sizes and the covariate effects** (fields of `/defaults`, for example "Prior of the class sizes", "LKJ shape"); **Back to the defaults**.
* Card **Length of the sampling**: **Quick look**, **Standard**, **Thorough**; the fold **Advanced** (**Choose the chains and iterations myself**, **Chains**, **Warm-up iterations**, **Kept iterations**, **Target acceptance rate**, **Largest tree depth**, **Draws kept in the result**); **Compute the leave-one-out (how well the model predicts every sample left out)**.
* Card **The Stan engine** when the engine is not ready (see step 5).
* Card **How many classes, and which model**: **Models** (MvtBLF+, BFP), **From (classes)**, **To (classes)**, **Stability** (**Check the stability with more than one seed**, **Seeds per model**), the button **Compare** N fits, its own result bar ("Scan again with the same settings"), the verdict, the checklist, the chart **The leave-one-out of every fit** (**Difference to the best** / **elpd**), the table with **Fit this one** on every line (puts the line in steps 1 to 4 and opens step 5), **Download the table (CSV)**.

## Step 5 · Fit

* Card **The Stan engine**: its state, **Prepare the Stan engine (about N MB, once)**, **Cancel**, **Remove the Stan engine**.
* Card **Fit**: **Random seed**, **Title of the result**, **Fit on fewer than 10 samples anyway** (when needed), **Fit the model**, **Cancel the fit** (while it runs), the progress of the chains, the reason when the button is off.
* Card **What will be fitted**: the rows **Measurements**, **Covariates**, **Domain**, **Basis of the EEM**, **Kernels and length-scales**, **Model**, **Measurement error**, **Sampling**, each with a button back to its step; the problems of steps 1 to 4 with **Go to step** N; **Samples used** and the points and basis functions of every measurement; the table of step 3.
* When the fit ends, step 6 opens.

## Steps 6 to 9 without a model

* **No model has been fitted yet.** with **Go to step 5 · Fit**; while a fit runs **The model is being fitted.**; an error **This model could not be opened.**
* With an outdated model: **The data changed since this model was fitted** (and **Fit again with the same settings**).

## Step 6 · Results

Tabs **Classes** · **Scores** · **Covariates** (only with covariates) · **Measurement error** · **Samples**.  A convergence verdict that is not good is repeated above the tabs with **See the checks (step 8)**.  Under the tabs the box **What this cannot tell you**.

* **Classes**: the sentence on how many classes the data use, a picture per class (**may be empty**), the class shown with **5 %** / **Median** / **95 %**, its spectra, its absorbance (**Absorbance of the class**), for BFP **Emission and excitation spectra**, the slack verdict, h, **Fit MvtBLF+ with these settings** (opens step 4); the card **Compare with a PARAFAC result** (**Compare**, **Download for OpenFluor (TXT)** for BFP).
* **Scores**: the charts of the scores, **Download the scores (CSV)**, the table, **Do the classes come and go together?** (the correlation), and **Score them (step 7)** for the samples not in the fit.
* **Covariates**: the ratios with **Feasible range** and **What sets the interval**; the effects of the categories with **Compare**.
* **Measurement error**: per measurement the posterior against the prior.
* **Samples**: the samples the model finds most surprising, the table of the samples, one sample (**Data** / **Fitted** / **Residual**, each class’s part, its absorbance) and **Predict the absorbance of this sample from its EEM (step 7)**.

## Step 7 · Prediction

Tabs **One measurement from the other** · **Samples not in the fit**.

* **One measurement from the other**: **Sample**, **The absorbance from the EEM** / **The EEM from the absorbance**; for the absorbance the chart with the band and the residual; for the EEM the pictures **Predicted**, **Measured**, **Measured - predicted**, **5 %**, **95 %**.  A model without the absorbance says so.
* **Samples not in the fit**: their scores, how typical they are, the chart, **Score them again**.

## Step 8 · Checks

Tabs **Convergence** · **Leave-one-out** · **Basis** · **Stability** · **Versions**.

* **Convergence**: the verdict, the table **Check** / **Value** / **Wanted**, the sampler line, for BFP the slack and h, **Do the chains agree?**.
* **Leave-one-out**: **elpd (leave-one-out)**, **p_loo**, **Samples with Pareto k above 0.7**.
* **Basis**: the table of the basis check of the fit and (1.2.0) the table **Kernel** / **Length-scales (nm)** / **Functions** / **Prior variance left out** of every measurement, each with how it was chosen.
* **Stability**: the scan open in step 4 (its verdict and checklist, and this model in it), or **Go to the scan (step 4)**.
* **Versions**: what made the fit and its seed.

## Step 9 · Use

* **Variables made by this model**, **Use the class scores** (**Cluster the samples on their class scores**, **Plot them**), **Keep the model** ("Save this model", **Apply a saved model**, the page "Saved models" with "Inspect"), **Downloads** (for BFP also **OpenFluor model file (TXT)**), **Methods paragraph** with **Copy**.

## Fixed phrases

* Guide words that are not labels: "slack", "elpd", "Back", "Next" (FluoViz's step frame), "Saved models", "Save this model", "Inspect", "Prior of the class sizes", "LKJ shape", "The largest number of basis functions of the EEM", "Advanced", "Basis", "Predicted", "Measured", "Measured - predicted", "Stability", "Cancel the fit".

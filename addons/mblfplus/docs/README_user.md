# Non-negative latent classes (add-on)

The page **Experimental methods → Non-negative latent classes** describes your EEMs as a few non-negative classes, each present in every sample with a score,
and gives every result with its uncertainty. The page is a row of nine steps, like the Functional PCA page: **1 · What to model** (the EEMs, the
absorbance spectra if you wish, covariates and categories, and which samples are left out and why), **2 · Domain** (the part of the EEM and of the
absorbance the model sees and the points it takes: all the data, or a share of them evenly spread or placed closer where the samples bend, with the spacing it gives, how long a fit may take, and pictures of the points), **3 · Basis** (the
smooth building blocks of the classes, whether they resolve the data, and a picture of the first ones), **4 · Model and sampler** (MvtBLF+ or BFP, the
number of classes, the measurement error, the priors, the length of the sampling, and the scan of the numbers of classes), **5 · Fit**, **6 · Results**
(tabs Classes, Scores, Covariates, Measurement error, Samples), **7 · Prediction**, **8 · Checks** (tabs Convergence, Leave-one-out, Basis, Stability,
Versions) and **9 · Use**.

* **MvtBLF+**: a class is any non-negative surface. Choose it when you do not want to assume that a class is one emission spectrum times one excitation
  spectrum.
* **BFP**: a class is an emission spectrum times an excitation spectrum, as in PARAFAC, with credible bands. With the absorbance spectra the excitation
  spectrum of a class follows its absorbance (Kasha's rule) and the class gets an apparent quantum yield; dark classes absorb without fluorescing. With
  the slack, the page says per class whether it behaves as one fluorophore or a group (and offers to fit MvtBLF+ for a group); with the deviation h, it
  shows where the absorbance of a class departs from its excitation spectrum.

**How many classes**: the number you choose is an upper limit. The page says how many the data use ("The data use 2 of the 3 fluorescent classes"),
greys out a class that may be empty, and shows in the tab Scores how strongly the scores of every two classes go together. The card **How many classes,
and which model** at the end of step 4 fits several numbers of classes (up to 5), with MvtBLF+, BFP or both, and compares them by how well each predicts every sample left out
(the elpd of the leave-one-out, with its standard error). It picks the simplest fit within one standard error of the best, says in a traffic-light list
what supports the choice (convergence, Pareto k, empty classes, whether the chains agree and, if you ask, whether the classes come back with other
seeds), and **Fit this one** puts a line's model and number of classes in steps 1 to 4 and opens step 5. The leave-one-out cannot choose among the solutions of
the feasible set: they predict equally well. Each fit of a scan takes as long as one fit; the scan is kept with the project as its own result.

**Covariates** (numbers in the metadata) change the scores: the page gives, per class, how many times higher the score is at the 90th than at the 10th
percentile of the covariate, and the range of that ratio that the data alone cannot decide, with the uncertainty of its ends. A non-negative
factorisation is never unique; inside that range the prior decides, and the page says for every ratio whether its interval is set by the data, the
prior or both.

**Categories** (metadata with levels, such as a site or a treatment; at most 8 levels) can be covariates too, coded against a reference level you choose
or against the average of the levels. The tab Covariates gives every level as the ratio of the scores to the reference, with its interval and feasible
range, and compares any two levels. A saved model reads the level of a new sample; a level it was not fitted with is treated as an unknown covariate.

**Compare with a PARAFAC result** (end of the tab Classes): the Tucker congruence of every class with every component of a PARAFAC model of the project,
or of a pasted OpenFluor table, with its 90 % interval over the posterior, the classes paired with the components, and a verdict (0.95 and above: the same;
0.85 to 0.95: similar). A BFP model can be downloaded for OpenFluor (the posterior medians; the bands are in the spectra download).

**The measurement error** is learned from the data: a floor for small signals and a share of the signal for large ones. The page shows what was learned
against what instruments usually give. The priors can be changed in step 4 when you know your instrument.

**The basis** (step 3) is chosen from your data unless you say otherwise: for the EEM and for the absorbance, the kernel (squared exponential, Matern
5/2, Matern 3/2 or exponential) and its length-scales are those under which the logarithms of the measured samples are most likely, because the model makes
every class the exponential of a smooth function (since 1.4.0; the size of a sample does not matter, and its measurement error is carried through the
logarithm), every sample counted on the points it has (regions cut out of some samples do no harm). The number of functions is the fewest that leave out at
most 0.1 % of the prior variance of those functions (the expected relative error of cutting the basis), raised when needed so that the basis also resolves
your samples down to their measurement error. Models fitted before 1.4.0 keep the choice they had. *What the data chose* shows the choice, how much better the chosen kernel fits than the others, and a
button that keeps it as given values; every choice can be given instead. With fewer than 4 samples the defaults are used. When what the basis leaves
out is larger than the noise of the data (clean absorbance spectra often are), the page offers a smaller share for that measurement in one click. Five views under each measurement
let you judge the choice by eye and follow every change you make: how well each kernel fits, the semivariogram of your samples against each kernel's curve, class
shapes drawn from the model's prior next to real samples (both with unit area), the share left out against the number of functions, and the residual of every sample against the noise.

**Before fitting**, step 1 says how many samples enter, step 2 how many points, and step 3 whether the basis follows the narrowest bands (if it does not,
give shorter length-scales or allow more functions); step 5 sums everything up in *What will be fitted*, with a button back to the step of every choice. The first fit asks to prepare the Stan engine (about 450 MB, once; when the add-on Multimodal latent factors already has it, it is used). When the basis stops at its largest
number of functions, step 3 offers to raise it in one click. In step 3, the basis of the EEM can be the Gaussian process on the grid (at most 2500 points) or
a tensor product of emission and excitation functions, which allows grids of up to 8000 points. *Use the recommended settings* (step 1) fills steps 1 to 4 with a safe first request and opens step 5.
A quick fit of 30 samples takes several minutes; a standard one can take an hour or more. Fit again with more draws when the checks fail.

After sampling, every fit computes its **leave-one-out** (switch it off in step 4 if you wish; it adds about 1 % to the time of a quick fit): the
tab Samples lists the samples the model finds most surprising, and step 8 says how many samples have a Pareto k above 0.7 (their held-out
numbers are rough) and whether the chains found the same classes.

The scores are published as variables, with their units (`mblfplus_c1`, its uncertainty `mblfplus_c1_sd`, dark classes `mblfplus_d1`, their logarithms
`mblfplus_logc1`, which the clustering gets because the model has the scores log-normal,
`mblfplus_misfit`, and with the leave-one-out `mblfplus_loo`, how typical each sample is, and `mblfplus_pareto_k`) for the other pages. Step **9 · Use** lists them, sends the scores to the clustering page, offers every download (scores, classes,
spectra, the OpenFluor file for BFP, covariate effects, measurement error, checks, fitted samples, the posterior draws), each with a notes file, and writes a methods paragraph with
references and the versions used. The page remembers its settings, the open model, the scan and the step per project.

**Samples without an absorbance spectrum** are left out of a fit with the absorbance, unless you switch on *Use samples that lack the absorbance*: they
then help fit the classes through their EEM, and their scores come from the EEM alone, with wider intervals.

**The samples not in the fit** (excluded, or without the absorbance or a covariate) are scored against it in step 7, as new samples
would be: their scores with intervals, and whether they are inside, unusual or outside compared with the samples of the fit.

**Prediction between the measurements**: step 7 shows the absorbance the model predicts from the EEM alone, with its 90 % band, against the measured
one, or the EEM it predicts from the absorbance. A measured spectrum far outside the band can point to an inner-filter problem or to something
that absorbs without fluorescing. The variable `mblfplus_abs_surprise` gives the same comparison for every sample (about 1 when they agree).

**Saving the model**: *Save this model* in step 9 keeps the classes and the posterior of the fit (not your data). On the Saved models page you can
apply it to new samples of this or another project: each gets its class scores with intervals, its misfit, and a word on how typical it is (inside,
unusual, outside) against the training samples. Nothing is fitted again. A model with the absorbance needs the spectrum of every sample it is applied to.
Covariates are read from the metadata when the samples have them; without them the scores come from the measurements alone. The scores can also feed an
LDA or a clustering that is itself saved as a model.

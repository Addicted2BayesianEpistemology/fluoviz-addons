# Non-negative latent classes (add-on)

The page **Experimental methods → Non-negative latent classes** describes your EEMs as a few non-negative classes, each present in every sample with a score,
and gives every result with its uncertainty.

* **MvtBLF+**: a class is any non-negative surface. Choose it when you do not want to assume that a class is one emission spectrum times one excitation
  spectrum.
* **BFP**: a class is an emission spectrum times an excitation spectrum, as in PARAFAC, with credible bands. With the absorbance spectra the excitation
  spectrum of a class follows its absorbance (Kasha's rule) and the class gets an apparent quantum yield; dark classes absorb without fluorescing.

**Covariates** (numbers in the metadata) change the scores: the page gives, per class, how many times higher the score is at the 90th than at the 10th
percentile of the covariate, and the range of that ratio that the data alone cannot decide. A non-negative factorisation is never unique; inside that range
the prior decides.

**The measurement error** is learned from the data: a floor for small signals and a share of the signal for large ones. The page shows what was learned
against what instruments usually give.

**Before fitting**, *Check* says how many samples and points enter and whether the basis follows the narrowest bands (if it does not, shorten the
length-scales). The first fit asks to prepare the Stan engine (about 450 MB, once; when the add-on Multimodal latent factors already has it, it is used).
A quick fit of 30 samples takes several minutes; a standard one can take an hour or more. Fit again with more draws when the checks fail.

The scores are published as variables (`mblfplus_c1`, its uncertainty `mblfplus_c1_sd`, dark classes `mblfplus_d1`, and `mblfplus_misfit`) for the other
pages. Saving a model to apply to new samples is not available yet.

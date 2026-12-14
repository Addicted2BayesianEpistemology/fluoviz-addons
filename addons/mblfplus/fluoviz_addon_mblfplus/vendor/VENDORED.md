# Vendored packages

| Folder | What | Version | Origin |
|---|---|---|---|
| `mblfplus/` | MvtBLF+: the multivariate Bayesian latent factor model with non-negative components, its smooth-maximum measurement error, the score integrals, the feasible set | 0.2.0 | the simplified Python implementation of the report "Bayesian factor models for EEMs: theory" (B. Ursino), chapter 3 |
| `bfp/` | BFP: Bayesian PARAFAC with non-negative spectra, the Kasha link to the absorbance, dark classes and the slack | 0.2.0 | the same implementation, chapter 4 |

Both are copied unchanged (with their Stan programs in `stan/`), under the licence of this repository (MIT). To update them, copy
`mblfplus/python/mblfplus` and `bfp/python/bfp` of the implementation over these folders and run the add-on's tests.

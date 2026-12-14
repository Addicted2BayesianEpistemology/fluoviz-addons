"""mblfplus: MvtBLF+, the multivariate Bayesian latent factor model with non-negative components (simplified
implementation of the model of the report "Bayesian factor models for EEMs: theory", chapter 3).

    from mblfplus import FunctionalData, GPBasis, MvtBLFPlus

`NonNegativeFactorModel` is the part shared with BFP (package `bfp`). Only `MvtBLFPlus.fit` needs cmdstanpy.
"""

from .bases import GPBasis, axis_basis, fit_gp, kernel_matrix, latent_basis, projection, trapezoid_weights
from .data import FunctionalData, mode_summaries, quadrature_weights
from .diagnostics import ess_bulk, ess_tail, log_mean_exp, loo, one_se_rule, psis, rhat
from .identification import relabel_permutations, removal_ranges, sheared_removal, shear_intervals
from .model import MvtBLFPlus, NonNegativeFactorModel, stan_model, thin_index, unit_volume
from .noise import NOISE_PRESETS, basis_adequacy, noise_sd, resolve_noise_priors
from .scores import gaussian_terms, gaussian_terms_pixels, integrate_scores

__version__ = "0.2.0"

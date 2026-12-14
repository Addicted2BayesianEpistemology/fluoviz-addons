"""bfp: Bayesian functional PARAFAC, joint with the absorbance (simplified implementation of the model of the report
"Bayesian factor models for EEMs: theory", chapter 4). Built on mblfplus (MvtBLF+), of which it is the bilinear case.

    from mblfplus import FunctionalData, GPBasis
    from bfp import BFP

Only `BFP.fit` needs cmdstanpy.
"""

from .model import BFP, log_unit_volume

__version__ = "0.2.0"

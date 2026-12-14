"""The model packages carried by the add-on: ``mblfplus`` (MvtBLF+, and the parts shared with BFP) and ``bfp`` (Bayesian PARAFAC, which imports ``mblfplus`` by its name).
See ``VENDORED.md``.

Importing this module puts this folder on ``sys.path`` (``bfp`` needs ``mblfplus`` as a top-level package).  In the FluoViz server the packages are used with numpy and scipy only
(loading a fit, the summaries, the score integrals, the feasible set); ``cmdstanpy`` is imported inside ``stan_model`` alone, which only ``engine_job.py`` calls, in the private Stan
engine.
"""
import sys
from pathlib import Path

VENDOR_DIR = Path(__file__).resolve().parent
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

"""FluoViz add-on: non-negative latent classes of EEMs (MvtBLF+ and BFP), with the absorbance and covariates, a measurement error learned from the data.  See SPEC.md.

``register(api)`` only wires things up.  The posterior is sampled by CmdStan in a private environment (``core/engine.py``, shared with the add-on mblf when that one has it);
everything after the fit is numpy / scipy with the vendored packages ``mblfplus`` and ``bfp`` (``vendor/``).
"""
from __future__ import annotations

__version__ = "1.0.0"


def register(api) -> None:
    """Routes (``/api/addon/mblfplus/...``) and the result kind ``mblfplus``."""
    from fluoviz_addon_common.kinds import declare_heavy

    from .server import router as R

    R.DATA_DIR = api.data_dir
    declare_heavy(api, {"mblfplus-fit", "mblfplus-engine"}, "non-negative latent class")
    api.add_router(R.router)
    api.add_result_kind("mblfplus", "non-negative latent class model", saveable=False)
    api.log.info("non-negative latent class add-on %s registered", __version__)

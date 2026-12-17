"""FluoViz add-on: non-negative latent classes of EEMs (MvtBLF+ and BFP), with the absorbance and covariates, a measurement error learned from the data.  See SPEC.md.

``register(api)`` only wires things up.  The posterior is sampled by CmdStan in a private environment (``core/engine.py``, shared with the add-on mblf when that one has it);
everything after the fit is numpy / scipy with the vendored packages ``mblfplus`` and ``bfp`` (``vendor/``).
"""
from __future__ import annotations

__version__ = "1.4.0"


def register(api) -> None:
    """Routes (``/api/addon/mblfplus/...``), the result kinds ``mblfplus`` (a fitted model, saveable) and ``mblfplus-scan`` (a comparison of models), and the saved-model kind
    ``mblfplus`` (a fitted model applied to new samples)."""
    from fluoviz_addon_common.kinds import declare_heavy

    from .kinds import KIND, LABEL, MblfplusApplier, freeze_mblfplus
    from .server import router as R

    R.DATA_DIR = api.data_dir
    declare_heavy(api, {"mblfplus-fit", "mblfplus-scan", "mblfplus-engine"}, "non-negative latent class")
    api.add_router(R.router)
    api.add_result_kind("mblfplus", "non-negative latent class model", saveable=True)
    api.add_result_kind("mblfplus-scan", "comparison of numbers of classes", saveable=False)
    api.add_saved_kind(KIND, LABEL, MblfplusApplier, result_kinds=("mblfplus",), freezer=freeze_mblfplus)
    if hasattr(api, "on_remove"):
        api.on_remove(R.stop_jobs)                       # removed or updated during a fit: CmdStan is stopped, the job ends as cancelled
    api.log.info("non-negative latent class add-on %s registered", __version__)

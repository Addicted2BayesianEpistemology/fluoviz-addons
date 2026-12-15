"""The saved-model kind ``mblfplus`` (numpy / scipy only): the applier and the freezer."""
from __future__ import annotations

from fluoviz_addon_common.kinds import register_standalone as _register

from .freeze import freeze_mblfplus
from .mblfplus_kind import KIND, LABEL, MblfplusApplier

__all__ = ["KIND", "LABEL", "MblfplusApplier", "freeze_mblfplus", "register_standalone"]


def register_standalone() -> None:
    """Register the kind with FluoViz without the add-on framework (tests and scripts)."""
    _register(KIND, LABEL, MblfplusApplier, freeze_mblfplus)

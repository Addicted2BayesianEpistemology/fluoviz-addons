"""Test set-up: the add-on folder and the shared add-on go on ``sys.path``.

The tests that fit need a Stan engine: ``FLUOVIZ_MBLFPLUS_ENGINE=<prefix of a conda environment with cmdstan, cmdstanpy, numpy, scipy>`` (and micromamba, ``FLUOVIZ_MM``, or
FluoViz's own in ``runtime/bin``); without it they are skipped with the reason."""
import pathlib
import sys

ADDON = pathlib.Path(__file__).resolve().parents[1]
COMMON = ADDON.parent / "common"
for p in (ADDON, ADDON / "tests", COMMON):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

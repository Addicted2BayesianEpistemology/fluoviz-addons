"""The read-outs of a fluorescence matrix: peaks, windows and regions, as one small description that is computed the same way from a measured EEM and from the picture of a component.

``Readout.signal(X, ex, em)`` works on ``(n, n_em, n_ex)``.  A point and a volume are linear in the EEM.  The highest value of a window is not: for the shares the components are therefore read at
the emission wavelength where the sample has its maximum (``positions``)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fluoviz.analysis.features import COBLE_POINTS, COBLE_WINDOWS, FRI_REGIONS, region_stats, sample_points

MIN_VALID = 0.8                        # observed part of a window or region below which it has no value (as on the page Metadata & features)


@dataclass(frozen=True)
class Readout:
    key: str
    label: str
    kind: str                          # point | window | region
    ex: tuple
    em: tuple
    words: str = ""

    @property
    def linear(self) -> bool:
        return self.kind != "window"

    @property
    def where(self) -> str:
        r = lambda t: f"{t[0]:g}" if t[0] == t[1] else f"{t[0]:g}–{t[1]:g}"          # noqa: E731
        return {"point": "", "window": "highest value, ", "region": "volume, "}[self.kind] + f"Ex {r(self.ex)} / Em {r(self.em)} nm"

    def signal(self, X, ex, em) -> np.ndarray:
        X = np.asarray(X, float)
        if self.kind == "point":
            return sample_points(X, ex, em, self.ex[0], self.em[0])[:, 0]
        if self.kind == "window":
            return region_stats(X, ex, em, list(self.ex), list(self.em), "max", MIN_VALID, outside="nan").value
        return region_stats(X, ex, em, list(self.ex), list(self.em), "trapz", MIN_VALID, outside="clip", missing="scale", min_coverage=MIN_VALID).value

    def positions(self, X, ex, em) -> np.ndarray | None:
        """The emission wavelength of the maximum of a window, per sample (None for the linear read-outs)."""
        if self.kind != "window":
            return None
        return region_stats(np.asarray(X, float), ex, em, list(self.ex), list(self.em), "argmax_em", MIN_VALID, outside="nan").value

    def components(self, images, ex, em, amounts, positions=None) -> np.ndarray:
        """``(n, F)``: the signal every component gives in this read-out, for the ``amounts`` (n, F) of the samples (picture x amount = the component's EEM)."""
        amounts = np.asarray(amounts, float)
        if self.kind != "window":
            return amounts * self.signal(images, ex, em)[None, :]
        out = np.full(amounts.shape, np.nan)
        pos = np.asarray(positions, float)
        for w in np.unique(pos[np.isfinite(pos)]):
            out[pos == w] = amounts[pos == w] * sample_points(np.asarray(images, float), ex, em, self.ex[0], float(w))[:, 0][None, :]
        return out


def _t(v) -> tuple:
    return (float(v), float(v)) if np.isscalar(v) else (float(v[0]), float(v[1]))


def _builtin() -> dict:
    out = {}
    for name in ("B", "T", "A", "M", "C", "N", "D"):
        key = f"peak:{name}"
        if name in COBLE_POINTS:
            ex, em, words = COBLE_POINTS[name][:3]
            out[key] = Readout(key, f"Peak {name}", "point", _t(ex), _t(em), words)
        else:
            ex, lo, hi, words = COBLE_WINDOWS[name][:4]
            out[key] = Readout(key, f"Peak {name}", "window", _t(ex), _t((lo, hi)), words)
    for roman, r in FRI_REGIONS.items():
        out[f"region:{roman}"] = Readout(f"region:{roman}", f"Region {roman}", "region", _t(r["ex"]), _t(r["em"]), r["name"])
    return out


BUILTIN = _builtin()


def custom(key: str) -> Readout | None:
    """``point:EX:EM`` or ``box:EX0-EX1:EM0-EM1`` (a volume); None when the key is something else.  ValueError when the numbers are not wavelengths."""
    kind, _, rest = key.partition(":")
    if kind not in ("point", "box"):
        return None
    try:
        a, b = rest.split(":")
        if kind == "point":
            ex, em = (float(a),) * 2, (float(b),) * 2
        else:
            ex, em = (tuple(sorted(float(x) for x in t.split("-"))) for t in (a, b))
            assert len(ex) == 2 and len(em) == 2 and ex[1] > ex[0] and em[1] > em[0]
        assert all(150 <= x <= 1200 for x in ex + em)
    except (ValueError, AssertionError):
        raise ValueError(f"'{key}' is not a point (point:275:340) or a box (box:250-280:380-480) in nm.") from None
    if kind == "point":
        return Readout(key, f"Ex {ex[0]:g} / Em {em[0]:g}", "point", ex, em, "your point")
    return Readout(key, f"Box Ex {ex[0]:g}–{ex[1]:g} / Em {em[0]:g}–{em[1]:g}", "region", ex, em, "your box")

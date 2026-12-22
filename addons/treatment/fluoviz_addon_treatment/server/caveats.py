"""What the numbers of the two pages cannot say.

A caveat travels as ``{"id", "text"}`` in ``var_info[name]["caveats"]`` and ``summary["caveats"]``, as the caveats of FluoViz do.  The identifiers of :data:`OWN` are not in the registry of FluoViz
yet: it shows them as plain notes.  The other identifiers (``share-convention``, ``peak-name``, ``spectral-shift`` ...) are those of ``fluoviz.core.caveats``.  No text cites unpublished work.
"""
from __future__ import annotations

OWN = {
    "removal-weighted-mean": ("warning", "The removal of a peak or a region is a weighted mean of the removals of everything that fluoresces there, with the shares before the step as weights: it is not the "
                                         "removal of the substance the peak is named after."),
    "removal-contrast": ("warning", "A difference between two peaks or regions is a damped version of the difference between the components they stand for, because each holds some of the other. It can even "
                                    "have the opposite sign."),
    "removal-pairs": ("note", "The interval says how much the removal differs between the pairs. It treats the pairs as independent: pairs of one plant or one campaign are more alike, and the interval is then too "
                              "narrow. The error of each measurement is not in it."),
    "selectivity-model": ("note", "The shares are those of one PARAFAC model with this number of components: another model gives other shares."),
    "surrogate-dose": ("note", "The curve describes the fluorescence or absorbance that remains, in this water, with this carbon and at this contact time. It is not the curve of a pollutant: that needs a calibration in "
                               "the same water."),
    "dose-extrapolated": ("warning", "This removal is not reached with the doses that were tried: the dose is read from the curve beyond the last bottle."),
    "dose-no-zero": ("warning", "There is no bottle without carbon in this series: the starting signal is read from the curve, and every fraction depends on it."),
    "dose-no-effect": ("warning", "The bottles do not show that the carbon changes this read-out: a horizontal line describes them as well as the curve."),
    "iso-apparent": ("warning", "This is an apparent isotherm. The read-out follows a mixture of substances, so its parameters describe this water at this starting concentration and are not constants of a substance."),
    "iso-exponent": ("warning", "An exponent 1/n above 1 is what a mixture gives when its best-adsorbed parts go first, even if every part adsorbs linearly. It is not a sign of unfavourable adsorption."),
    "iso-negative": ("warning", "The usual line slopes downwards: the loading falls while the signal left rises. Competition between the parts of a mixture, or an error in the starting signal, gives this; it is not an "
                                "isotherm of one substance."),
    "iso-not-adsorbed": ("warning", "Part of the signal does not go away at any dose. The usual Freundlich line then has no meaning for its exponent, which grows without limit near that part."),
    "iso-range": ("warning", "The removals of this series do not fix the exponent: very different exponents describe the bottles equally well. Doses that remove between 20 and 90 % are needed."),
    "iso-dilution": ("note", "The parameters depend on the starting concentration: the same water diluted gives other values. Compare waters at the same starting concentration, or by the dose for a stated removal."),
    "iso-k-units": ("note", "The unit of K is the unit of the read-out to the power 1 − 1/n, so K changes with the instrument and the read-out. Compare fractions remaining between read-outs, not K."),
    "iso-both-axes": ("warning", "In the usual plot the signal left stands on both axes, so an error moves a point along a slanted line and tilts the fit, most of all where little is removed. The fitted parameters "
                                 "come from the signal against the dose instead."),
}


def note(cid: str, text: str | None = None) -> dict:
    """A caveat with its text (the text of FluoViz's registry when ``text`` is left out for one of its identifiers)."""
    if text is None and cid in OWN:
        text = OWN[cid][1]
    return {"id": cid, "text": text} if text else {"id": cid}


def resolved(items: list) -> list[dict]:
    """For the page and the notes: every caveat with ``text``, ``anchor`` (a section of the core's help page, or None) and ``level``."""
    out = []
    try:
        from fluoviz.core.caveats import resolve
    except ImportError:                                                       # pragma: no cover - every FluoViz that can load this add-on has it
        def resolve(x):
            return [{"anchor": None, "level": "note", "text": "", **x[0]}]
    seen = set()
    for it in items:
        c = dict(resolve([{k: it[k] for k in ("id", "text") if k in it}])[0])
        if it["id"] in OWN:
            c["level"] = OWN[it["id"]][0]
        c["subject"] = it.get("subject", "")
        if (c["subject"], c["id"], c["text"]) not in seen:
            seen.add((c["subject"], c["id"], c["text"]))
            out.append(c)
    return out


def rows(items: list) -> list[dict]:
    """The notes beside a CSV: ``{"subject", "text", "anchor"}``."""
    return [{"subject": c.get("subject", ""), "text": c["text"], "anchor": c.get("anchor")} for c in items]

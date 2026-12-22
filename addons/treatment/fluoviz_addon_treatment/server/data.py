"""The read-outs of the samples of the open project, whatever they come from: the EEMs, the absorbance spectra, a PARAFAC model, a variable."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fluoviz.analysis.features import compute_recipes
from fluoviz.server.routers.samples import qc_columns

from ..core.readouts import BUILTIN, Readout, custom
from .caveats import note
from .common import bad, level_word

FEW_SHOWN = 6


# ----------------------------------------------------------------------------- PARAFAC models of the project
@dataclass
class Components:
    rid: str
    title: str
    model: object
    ids: list
    amounts: np.ndarray                   # (n, F) Fmax: component picture (peak 1) x amount = its EEM
    stale: list

    @property
    def names(self) -> list[str]:
        return [f"C{k + 1}" for k in range(self.amounts.shape[1])]

    def peaks(self) -> list[dict]:
        img = self.model.component_images("max", mask_dead=False)
        ex, em = np.asarray(self.model.ex, float), np.asarray(self.model.em, float)
        out = []
        for k in range(img.shape[0]):
            j, i = np.unravel_index(int(np.nanargmax(img[k])), img[k].shape)
            out.append({"name": f"C{k + 1}", "ex": float(ex[i]), "em": float(em[j])})
        return out


def _applied_model(r):
    from fluoviz.server.routers.models import _model_of
    saved = _model_of(r)
    return saved if saved is not None and saved.kind == "parafac" else None


def model_list(p) -> dict:
    """The PARAFAC models whose Fmax this project has: fitted here, or saved and applied to its samples.  ``saved``: the saved ones that are not applied yet."""
    out, used = [], set()
    for r in p.results.values():
        if r.kind == "parafac":
            out.append({"id": r.id, "title": r.title, "how": "fitted", "n": len(r.sample_ids or []), "components": sum(v.endswith("_Fmax") for v in r.variables), "stale": bool(p.stale_parts(r))})
        elif r.kind == "applied" and "C1_Fmax" in r.variables:
            used.add(((r.payload or {}).get("model") or {}).get("fingerprint"))
            out.append({"id": r.id, "title": r.title, "how": "applied", "n": len(r.sample_ids or []), "components": sum(bool(v.endswith("_Fmax") and v[1:-5].isdigit()) for v in r.variables),
                        "stale": bool(p.stale_parts(r))})
    saved = []
    try:
        from fluoviz.server.state import get_state
        saved = [m["title"] for m in get_state().models.list() if m.get("kind") == "parafac" and m.get("fingerprint") not in used]
    except Exception:                                                                    # noqa: BLE001 - a damaged store must not stop the page
        pass
    return {"models": out, "saved": saved}


def components(p, rid: str) -> Components:
    r = p.results.get(rid)
    if r is None or r.kind not in ("parafac", "applied") or "C1_Fmax" not in r.variables:
        bad("The PARAFAC model chosen is no longer in this project: choose another one.")
    if r.kind == "parafac":
        from fluoviz.server.routers.parafac import ensure_model
        model = ensure_model(p, r)
    else:
        saved = _applied_model(r)
        if saved is None:
            bad("The saved model behind this result was deleted, so the spectra of its components are gone. Import or fit the model again.")
        model = saved.meta["model"]
    F = int(model.nfac)
    A = np.column_stack([np.asarray(r.variables[f"C{k + 1}_Fmax"], float) for k in range(F)])
    return Components(rid, r.title, model, [str(i) for i in r.sample_ids], A, p.stale_parts(r))


# ----------------------------------------------------------------------------- the values
@dataclass
class Column:
    key: str
    label: str
    group: str                            # fluorescence | component | absorbance | variable
    values: np.ndarray
    units: str = ""
    where: str = ""
    words: str = ""
    readout: Readout | None = None
    component: int | None = None
    notes: list = field(default_factory=list)

    def public(self) -> dict:
        return {"key": self.key, "label": self.label, "group": self.group, "units": self.units, "where": self.where, "words": self.words, "component": self.component}


class Data:
    """The included samples of the project and their read-outs."""

    def __init__(self, p, model: str | None = None):
        self.p = p
        self.view = p.view()
        self.ids = [str(i) for i in self.view.ids]
        self.pos = {i: k for k, i in enumerate(self.ids)}
        self.sig = p.signature()
        self.comp = components(p, model) if model else None
        if self.comp:
            A = np.full((len(self.ids), self.comp.amounts.shape[1]), np.nan)
            for i, a in zip(self.comp.ids, self.comp.amounts):
                if i in self.pos:
                    A[self.pos[i]] = a
            self.amounts = A
            self._images()

    def _images(self) -> None:
        """The pictures of the components, hidden where the EEMs are hidden when both are on one grid (a volume is then scaled up in the same way)."""
        m = self.comp.model
        self.cex, self.cem = np.asarray(m.ex, float), np.asarray(m.em, float)
        img = np.asarray(m.component_images("max", mask_dead=False), float)
        v = self.view
        if img.shape[1:] == v.mask.shape and np.allclose(self.cex, v.ex) and np.allclose(self.cem, v.em) and np.isnan(v.X).any():
            img = np.where(np.isnan(v.X).all(axis=0)[None], np.nan, img)
        self.images = img

    # ---- variables of the project
    def variable(self, key: str) -> list:
        t = self.p.variable_values([key], qc_columns(self.p))
        col = dict(zip([str(i) for i in t["ids"]], list(t["columns"][key])))
        return [col.get(i) for i in self.ids]

    def levels(self, key: str) -> list:
        return [level_word(v) for v in self.variable(key)]

    def numbers(self, key: str, what: str) -> np.ndarray:
        try:
            return np.array([np.nan if v is None or v == "" else float(v) for v in self.variable(key)], float)
        except (TypeError, ValueError):
            bad(f"{what} must be a number for every sample: the variable chosen holds text.")

    def label(self, key: str) -> str:
        for v in self.p.variable_catalogue(qc_columns(self.p)):
            if v["key"] == key:
                return str(v["label"])
        return key.split(":")[-1]

    # ---- read-outs
    def column(self, key: str) -> Column:
        kind, _, rest = key.partition(":")
        try:
            ro = BUILTIN.get(key) or custom(key)
        except ValueError as exc:
            bad(str(exc))
        if ro is not None:
            return self._feature(ro)
        if kind == "component":
            if self.comp is None:
                bad("Choose the PARAFAC model whose components are among the read-outs.")
            if not rest.isdigit() or not 1 <= int(rest) <= self.amounts.shape[1]:
                bad(f"The model has {self.amounts.shape[1]} components; there is no component '{rest}'.")
            k = int(rest) - 1
            return Column(key, f"C{rest}", "component", self.amounts[:, k], self.view.units, "Fmax", "PARAFAC component", component=k, notes=[note("component-size"), note("spectral-shift")])
        if kind == "abs":
            return self._absorbance(rest)
        if kind == "var":
            v = self.numbers(rest, "A read-out")
            info = next((c for c in self.p.variable_catalogue(qc_columns(self.p)) if c["key"] == rest), {})
            cav = [{k: c[k] for k in ("id", "text") if k in c} for c in (info.get("caveats") or [])]
            return Column(key, str(info.get("label") or rest.split(":")[-1]), "variable", v, str(info.get("units") or ""), "variable of the project", notes=cav)
        bad(f"'{key}' is not a read-out this page knows.")

    def _feature(self, ro: Readout) -> Column:
        v = self.view
        y = np.asarray(ro.signal(v.X, v.ex, v.em), float)
        if not np.isfinite(y).any():
            bad(f"{ro.label} ({ro.where}) cannot be read from these EEMs: it lies outside the measured wavelengths, the focus window, or inside removed scatter.")
        notes = [note("peak-name")]
        step_ex, step_em = float(np.median(np.diff(v.ex))) if len(v.ex) > 1 else 0.0, float(np.median(np.diff(v.em))) if len(v.em) > 1 else 0.0
        box = np.ix_((v.em >= ro.em[0] - step_em) & (v.em <= ro.em[1] + step_em), (v.ex >= ro.ex[0] - step_ex) & (v.ex <= ro.ex[1] + step_ex))
        if v.mask[box].any():
            how = str((self.p.state.get("scatter") or {}).get("treatment") or "nan")
            if how == "zero":
                notes.append(note("scatter-zero"))
            elif how != "nan":
                notes.append(note("scatter-filled"))
        if ro.kind == "region":
            hidden = np.isnan(v.X[:, box[0], box[1]]).any()
            outside = ro.ex[0] < v.ex[0] or ro.ex[1] > v.ex[-1] or ro.em[0] < v.em[0] or ro.em[1] > v.em[-1]
            if hidden or outside:
                notes.append(note("fri-coverage"))
        return Column(ro.key, ro.label, "fluorescence", y, v.units + (" nm²" if ro.kind == "region" else ""), ro.where, ro.words, readout=ro, notes=notes)

    def _absorbance(self, wl: str) -> Column:
        p = self.p
        try:
            w = float(wl)
        except ValueError:
            bad(f"'{wl}' is not a wavelength in nm.")
        if p.abs is None:
            bad("This project has no absorbance spectra.")
        if not p.abs.wl[0] <= w <= p.abs.wl[-1]:
            bad(f"The absorbance spectra run from {p.abs.wl[0]:g} to {p.abs.wl[-1]:g} nm; {w:g} nm is outside.")
        res = compute_recipes([{"type": "abs_at", "wl": w}], absorbance=(p.abs.wl, p.abs.A, list(p.ids)), ids=list(p.ids), abs_spec=p.state["corrections"]["ife"])
        if res.errors:
            bad(res.errors[0]["message"])
        y = dict(zip([str(i) for i in res.table.index], res.table.iloc[:, 0].to_numpy(float)))
        return Column(f"abs:{w:g}", f"A{w:g}", "absorbance", np.array([y.get(i, np.nan) for i in self.ids]), "absorbance in the cell", f"absorbance at {w:g} nm")

    # ---- the components inside a feature
    def inside(self, c: Column) -> np.ndarray | None:
        """``(n, F)``: what every component contributes to the read-out in every sample, or None (no model, or not a peak or region)."""
        if self.comp is None or c.readout is None:
            return None
        ro = c.readout
        pos = ro.positions(self.view.X, self.view.ex, self.view.em)
        return ro.components(self.images, self.cex, self.cem, self.amounts, pos)


def few(ids: list) -> str:
    return ", ".join(ids[:FEW_SHOWN]) + (f" and {len(ids) - FEW_SHOWN} more" if len(ids) > FEW_SHOWN else "")


def choices(p) -> dict:
    """What the pages can offer: the built-in read-outs that these EEMs allow, the models, the range of the absorbance."""
    d = Data(p)
    v = d.view
    out = []
    for ro in BUILTIN.values():
        y = np.asarray(ro.signal(v.X, v.ex, v.em), float)
        out.append({"key": ro.key, "label": ro.label, "words": ro.words, "where": ro.where, "group": "region" if ro.kind == "region" else "peak", "available": bool(np.isfinite(y).any())})
    dil = (p.state["corrections"].get("dilution") or {}).get("enabled")
    return {"n": len(d.ids), "readouts": out, **model_list(p), "absorbance": None if p.abs is None else [float(p.abs.wl[0]), float(p.abs.wl[-1])], "dilution_corrected": bool(dil), "units": v.units}

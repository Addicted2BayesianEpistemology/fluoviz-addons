"""The downloads of a result (``GET /{rid}/export?what=...&format=...``), each with its notes (``fluoviz.server.notes.table_notes``: the units and caveats of the columns
and the state of the data; then the caveats of the result).

    scores        CSV: per sample and class the median and 90 % interval of the score
    classes       CSV (long: class, measurement, wavelengths, 5 / 50 / 95 %) or npz: the mean contribution of every class to every measurement, in data units
    spectra       BFP only. CSV (long) or npz: emission and excitation spectra with bands, and per class the yield, the slack and the deviation h
    covariates    CSV: per covariate and class the ratio, P(increase), the feasible range with the intervals of its bounds, what sets the interval, the change per unit
    noise         CSV: the measurement-error parameters against their priors, and the SD of the error as a function of the signal
    diagnostics   CSV: the checks of the sampler, the sampler settings and the versions
    samples       npz (default) or CSV (long): every sample's data, fitted values and residual on the grid of the model
    draws         zip: the fit saved by the package (``fit.json`` + ``fit.npz``), read back by ``mblfplus.MvtBLFPlus.load`` / ``bfp.BFP.load`` in Python
    openfluor     BFP only. txt: the posterior median emission and excitation spectra of the fluorescent classes that are not empty, as the OpenFluor model file FluoViz's PARAFAC
                  page writes (``fluoviz.analysis.parafac.export_openfluor_text``, drEEM's layout); the 90 % bands are not in the file (it has no place for them) but in
                  ``spectra``, and the notes say so.  Optional fields: name, creator, email, doi, reference, unit, fluorometer, description, sources, ecozones.
"""
from __future__ import annotations

import io
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from fastapi import HTTPException

from ..core import summaries as SM
from .payload import infos_from

WHATS = ("scores", "classes", "spectra", "covariates", "noise", "diagnostics", "samples", "draws", "openfluor")
FORMATS = {"scores": ("csv",), "classes": ("csv", "npz"), "spectra": ("csv", "npz"), "covariates": ("csv",), "noise": ("csv",), "diagnostics": ("csv",),
           "samples": ("npz", "csv"), "draws": ("zip",), "openfluor": ("txt",)}
CSV, NPZ, ZIP, TXT = "text/csv", "application/octet-stream", "application/zip", "text/plain"
OPENFLUOR_FIELDS = ("name", "creator", "email", "doi", "reference", "unit", "fluorometer", "description", "sources", "ecozones")


def _g(x) -> str:
    if x is None:
        return ""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return '"' + str(x).replace('"', "'") + '"'
    return "" if not np.isfinite(v) else f"{v:.6g}"


def _csv(header: list[str], rows) -> bytes:
    buf = io.StringIO()
    buf.write(",".join(header) + "\n")
    for r in rows:
        buf.write(",".join(_g(x) if not isinstance(x, str) else '"' + x.replace('"', "'") + '"' for x in r) + "\n")
    return buf.getvalue().encode()


def _npz(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def _a(x) -> np.ndarray:
    return np.asarray(x, float)


# ----------------------------------------------------------------------------- one per kind
def scores(r) -> tuple[bytes, list[str]]:
    sc = r.payload["scores"]
    names = sc["names"]
    med, lo, hi = (_a(sc[k]) for k in ("median", "q05", "q95"))
    header = ["sample"] + [f"{n} ({w})" for n in names for w in ("median", "5 %", "95 %")]
    rows = [[str(s)] + [v for k in range(len(names)) for v in (med[i, k], lo[i, k], hi[i, k])] for i, s in enumerate(sc["ids"])]
    return _csv(header, rows), names


def classes(r, fmt: str) -> bytes:
    pl = r.payload
    grid = {g["name"]: g for g in pl["grid"]}
    if fmt == "npz":
        out = {}
        for g in pl["grid"]:
            if g["name"] == "fluorescence":
                out["emission_nm"], out["excitation_nm"] = _a(g["axes"][0]), _a(g["axes"][1])
            else:
                out["absorbance_nm"] = _a(g["axes"][0])
        for c in pl["classes"]:
            tag = f"class{c['k'] + 1}"
            for m in c["modes"]:
                if not m.get("present"):
                    continue
                for key in ("q05", "median", "q95"):
                    a = _a(m[key])
                    out[f"{tag}_{m['name']}_{key}"] = a.T if a.ndim == 2 else a                   # EEMs (n_em, n_ex), as emission_nm x excitation_nm
        out["class_names"] = np.array([c["name"] for c in pl["classes"]])
        return _npz(**out)
    rows = []
    for c in pl["classes"]:
        for m in c["modes"]:
            if not m.get("present"):
                continue
            g = grid[m["name"]]
            lo, md, hi = (_a(m[k]) for k in ("q05", "median", "q95"))
            if m["name"] == "fluorescence":
                em, ex = _a(g["axes"][0]), _a(g["axes"][1])                                 # the payload images are (n_ex, n_em)
                for i, x in enumerate(ex):
                    for j, e in enumerate(em):
                        if np.isfinite(md[i, j]):
                            rows.append([c["name"], "fluorescence", e, x, lo[i, j], md[i, j], hi[i, j]])
            else:
                for j, w in enumerate(_a(g["axes"][0])):
                    if np.isfinite(md[j]):
                        rows.append([c["name"], m["name"], None, w, lo[j], md[j], hi[j]])
    return _csv(["class", "measurement", "emission_nm", "excitation_or_wavelength_nm", "q05", "median", "q95"], rows)


def spectra(r, fmt: str) -> bytes:
    pl = r.payload
    cls = [c for c in pl["classes"] if c.get("emission")]
    if not cls:
        raise HTTPException(400, "Only a BFP model has emission and excitation spectra.")
    if fmt == "npz":
        out = {"emission_nm": _a(cls[0]["emission"]["x"]), "excitation_nm": _a(cls[0]["excitation"]["x"]), "class_names": np.array([c["name"] for c in cls])}
        for c in cls:
            tag = f"class{c['k'] + 1}"
            for sp in ("emission", "excitation"):
                for key in ("q05", "median", "q95"):
                    out[f"{tag}_{sp}_{key}"] = _a(c[sp][key])
            for sc in ("yield", "slack_share", "slack_logvar_share", "sigma_r"):
                if c.get(sc):
                    out[f"{tag}_{sc}"] = _a([c[sc]["q05"], c[sc]["median"], c[sc]["q95"]])
            if c.get("deviation"):
                out["absorbance_nm"] = _a(c["deviation"]["x"])
                for key in ("q05", "median", "q95"):
                    out[f"{tag}_h_{key}"] = _a(c["deviation"][key])
        return _npz(**out)
    rows = []
    for c in cls:
        for sp in ("emission", "excitation"):
            x = _a(c[sp]["x"])
            lo, md, hi = (_a(c[sp][k]) for k in ("q05", "median", "q95"))
            rows += [[c["name"], sp, x[j], lo[j], md[j], hi[j]] for j in range(x.size)]
        if c.get("deviation"):
            d = c["deviation"]
            x = _a(d["x"])
            rows += [[c["name"], "deviation h", x[j], _a(d["q05"])[j], _a(d["median"])[j], _a(d["q95"])[j]] for j in range(x.size)]
        for sc, label in (("yield", "apparent quantum yield"), ("slack_share", "slack share (of the light of the class)"),
                          ("slack_logvar_share", "slack share of the log-variance (before 1.4.0)"), ("sigma_r", "sigma_r (slack scale)")):
            if c.get(sc):
                unit = c[sc].get("units")
                rows.append([c["name"], f"{label} ({unit})" if unit else label, None, c[sc]["q05"], c[sc]["median"], c[sc]["q95"]])
    return _csv(["class", "quantity", "wavelength_nm", "q05", "median", "q95"], rows)


SETS = {"prior": "the prior", "data": "the data", "both": "the prior and the data", "unknown": ""}


def covariates(r) -> bytes:
    """One line per covariate and class: a number between its 10th and 90th percentiles, a category per level against its reference (or the average of its levels)."""
    rows = []
    for cv in r.payload.get("covariates") or []:
        if cv.get("kind") == "category":
            blocks = [(c["against_words"], c["level"], c["classes"], [None] * len(c["classes"])) for c in cv.get("contrasts") or []]
        else:
            blocks = [(cv["from"], cv["to"], cv["classes"], cv.get("per_unit") or [None] * len(cv["classes"]))]
        for frm, to, cls, pus in blocks:
            for row in cls:
                lo, hi = row.get("feasible_low_band") or {}, row.get("feasible_high_band") or {}
                pu = pus[row["k"]] or {}
                rows.append([cv["label"], cv.get("kind", "numeric"), frm, to, row["name"], row["ratio"]["q05"], row["ratio"]["median"], row["ratio"]["q95"], row["prob_up"],
                             lo.get("q05"), row["feasible_low"], lo.get("q95"), hi.get("q05"), row["feasible_high"], hi.get("q95"),
                             SETS.get(row.get("sets", "unknown"), ""), pu.get("q05"), pu.get("median"), pu.get("q95"), row.get("strict_low"), row.get("strict_high")])
    if not rows:
        raise HTTPException(400, "This model has no covariates.")
    return _csv(["covariate", "kind", "from (10th percentile, or the level compared with)", "to (90th percentile, or the level)", "class", "ratio q05", "ratio median",
                 "ratio q95", "P(increase)", "feasible low q05", "feasible low median", "feasible low q95", "feasible high q05", "feasible high median", "feasible high q95",
                 "what sets the interval", "change per unit q05", "change per unit median", "change per unit q95",
                 "feasible low, strict non-negativity (median)", "feasible high, strict non-negativity (median)"], rows)


def _preprocess(p) -> str:
    try:
        from fluoviz.server.routers.parafac import _preprocess_text
        return _preprocess_text(p)
    except Exception:                                                           # noqa: BLE001 - a field of the file, never a reason to fail
        return ""


def openfluor(p, r, fit, fields: dict) -> tuple[bytes, list[dict]]:
    """The OpenFluor model file of a BFP fit (see the module text) and the lines of its notes."""
    from types import SimpleNamespace
    from fluoviz.analysis.parafac import export_openfluor_text
    if not SM.is_bfp(fit):
        raise HTTPException(400, "Only a BFP model has emission and excitation spectra to export to OpenFluor. An MvtBLF+ class is a surface of free shape.")
    pl = r.payload
    nf = fit.K - fit.n_dark
    keep = [c["k"] for c in pl["classes"][:nf] if not c.get("empty")]
    if not keep:
        raise HTTPException(400, "Every fluorescent class of this model may be empty: there is nothing to export.")
    sp = fit.spectra(max_draws=SM.VIEW_DRAWS)
    em, mu = np.asarray(sp["emission"], float), np.asarray(sp["mu"], float)
    from .comparison import eem_excitation
    win = eem_excitation(fit)                                                   # 1.4.0: the excitation wavelengths of the EEM only (audit item 4), not every wavelength of mu in its range
    Bm = np.median(SM.flat(sp["u"]), axis=0)[:, keep]
    Cm = np.median(SM.flat(sp["v"]), axis=0)[win][:, keep]
    A = np.asarray(pl["scores"]["median"], float)[:, keep]
    model = SimpleNamespace(B=Bm, C=Cm, A=A, em=em, ex=mu[win], constraints=("nonneg", "nonneg", "nonneg"), nfac=len(keep), scale="none", scale_modes=())
    units = next((g.get("units") for g in pl.get("grid") or [] if g["name"] == "fluorescence"), "") or ""
    names = [pl["classes"][k]["name"] for k in keep]
    desc = fields.get("description") or (f"Posterior medians of {len(keep)} BFP classes ({', '.join(names)}); 90 % bands in the spectra export of FluoViz")
    s = pl.get("sampler") or {}
    try:
        text = export_openfluor_text(model, mu[win], em, name=fields.get("name") or r.title, creator=fields.get("creator") or "", email=fields.get("email") or "",
                                     doi=fields.get("doi") or "", reference=fields.get("reference") or "", unit=fields.get("unit") or units or "AU",
                                     fluorometer=fields.get("fluorometer") or "", validation=f"Bayesian: {(pl.get('diagnostics') or {}).get('verdict', {}).get('text', '')}",
                                     methods=f"Bayesian PARAFAC (BFP, FluoViz add-on mblfplus), {fit.K} classes, {s.get('chains')} chains of {s.get('draws')} draws; posterior medians",
                                     preprocess=_preprocess(p), sources=fields.get("sources") or "", ecozones=fields.get("ecozones") or "", description=desc[:256])
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    left = [c["name"] for c in pl["classes"][:nf] if c.get("empty")]
    lines = [{"subject": "openfluor", "text": "The spectra are the posterior medians of the emission and excitation spectra of every class, scaled to unit length as OpenFluor "
                                              "expects. Their 90 % credible bands are not in this file (it has no place for them): download the spectra (what=spectra) for them. A "
                                              "match in OpenFluor uses the medians only; a match just below a limit may still be within the bands."},
             {"subject": "openfluor", "text": "Components in the file, in order: " + ", ".join(f"component {i + 1} = {n}" for i, n in enumerate(names)) + "."
              + (f" Left out because they may be empty (their spectra come from the prior): {', '.join(left)}." if left else "")}]
    return text.encode("utf-8"), lines


def noise(r) -> bytes:
    rows = []
    for n in r.payload.get("noise") or []:
        if n.get("model") == "constant":
            rows.append([n["name"], "sd", None, n["sd"]["q05"], n["sd"]["median"], n["sd"]["q95"], None, None, None])
        else:
            for key in ("floor", "cv", "sharpness"):
                o = n[key]
                lo, hi = (o["prior_median"] * np.exp(s * 1.645 * o["prior_sd_log"]) for s in (-1, 1))
                rows.append([n["name"], key, None, o["q05"], o["median"], o["q95"], o["prior_median"], lo, hi])
            rows.append([n["name"], "knee", None, None, n.get("knee"), None, None, None, None])
        c = n["curve"]
        x, lo, md, hi = (_a(c[k]) for k in ("signal", "q05", "median", "q95"))
        rows += [[n["name"], "sd at this signal", x[j], lo[j], md[j], hi[j], None, None, None] for j in range(x.size)]
    return _csv(["measurement", "quantity", "signal", "q05", "median", "q95", "prior median", "prior q05", "prior q95"], rows)


def diagnostics(r) -> bytes:
    pl = r.payload
    d = pl.get("diagnostics") or {}
    rows = [["verdict", d.get("verdict", {}).get("level", "")], ["verdict text", d.get("verdict", {}).get("text", "")]]
    rows += [[k, v] for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    rows += [[f"largest R-hat, {k}", v] for k, v in (d.get("max_rhat_by_quantity") or {}).items()]
    rows += [[f"sampler {k}", v] for k, v in (pl.get("sampler") or {}).items()]
    rows += [[f"version {k}", str(v)] for k, v in (pl.get("versions") or {}).items()]
    rows += [[f"basis check {a['name']} {k}", a[k]] for a in pl.get("adequacy") or [] for k in ("ratio", "expected", "relative_residual", "n_points", "n_basis") if k in a]
    for g in pl.get("grid") or []:                                                    # 1.2.0: the kernel, its length-scales and the truncation, and how each was chosen
        ch = g.get("choice") or {}
        if not ch:
            continue
        tr = ch.get("truncation") or {}
        rows += [[f"basis {g['name']} kernel", f"{ch.get('kernel')} ({ch.get('kernel_source')})"],
                 [f"basis {g['name']} length-scales (nm)", f"{' x '.join(f'{x:.4g}' for x in ch.get('lengths') or [])} ({ch.get('lengths_source')})"],
                 [f"basis {g['name']} functions", f"{tr.get('n')} ({tr.get('source')}; the rule gives {tr.get('rule')})"],
                 [f"basis {g['name']} share of the prior variance left out", tr.get("left")]]
        rows += [[f"basis {g['name']} candidate {c['kernel']} log-likelihood (difference to the best)", f"{c['loglik']:.6g} ({c['delta']:.3g})"] for c in ch.get("candidates") or []]
    return _csv(["check", "value"], [[k, v if not isinstance(v, str) else v] for k, v in rows])


def samples(r, fit, fmt: str) -> bytes:
    pl = r.payload
    infos = infos_from(pl)
    ids = list(pl["scores"]["ids"])
    if fmt == "npz":
        out = {"ids": np.array(ids)}
        for d, (m, info) in enumerate(zip(fit.modes, infos), start=1):
            Y = m.data * float(m.scale)
            F = SM.fitted(fit, d)
            name = info.name
            if len(info.axes) == 2:
                out["emission_nm"], out["excitation_nm"] = _a(info.axes[0]), _a(info.axes[1])
            else:
                out[f"{name}_nm"] = _a(info.axes[0])
            out[f"{name}_data"] = info.embed(Y.T)                       # (N, n_em, n_ex) | (N, n_wl)
            out[f"{name}_fitted"] = info.embed(F.T)
            out[f"{name}_residual"] = info.embed((Y - F).T)
        return _npz(**out)
    rows = []
    for d, (m, info) in enumerate(zip(fit.modes, infos), start=1):
        Y = m.data * float(m.scale)
        F = SM.fitted(fit, d)
        C = np.asarray(m.coords, float)
        two = C.shape[1] == 2
        for i, s in enumerate(ids):
            for j in range(C.shape[0]):
                if np.isfinite(Y[j, i]):
                    rows.append([s, info.name, C[j, 0] if two else None, C[j, 1] if two else C[j, 0], Y[j, i], F[j, i], Y[j, i] - F[j, i]])
    return _csv(["sample", "measurement", "emission_nm", "excitation_or_wavelength_nm", "data", "fitted", "residual"], rows)


README = """The fit of {rid}, saved by the package {pkg} (fit.json: the settings, the layout and the scales; fit.npz: the posterior draws, thinned, the data
on the grid of the model with its bases, and the covariates).  Read it in Python with the same packages (vendored in the add-on, folder vendor/):

    import {mod}
    fit = {cls}.load("<this folder>")

The draws were kept in single precision in FluoViz and are written here in double precision.  The R ports of the packages save and read their own .rds files; to read
this folder in R, read fit.json with jsonlite and fit.npz with the RcppCNPy or reticulate packages.
"""


def draws(r, fit) -> bytes:
    cls = type(fit).__name__
    pkg, mod, call = ("bfp", "bfp", "bfp.BFP") if cls == "BFP" else ("mblfplus", "mblfplus", "mblfplus.MvtBLFPlus")
    buf = io.BytesIO()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "fit"
        fit.save(folder)
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(folder.iterdir()):
                z.write(f, f"{r.id}_fit/{f.name}")
            z.writestr(f"{r.id}_fit/README.txt", README.format(rid=r.id, pkg=pkg, mod=mod, cls=call))
            z.writestr(f"{r.id}_fit/versions.json", json.dumps(r.payload.get("versions") or {}, indent=1))
    return buf.getvalue()


# ----------------------------------------------------------------------------- the notes
def notes(p, r, what: str, names: list[str] | None = None) -> list[dict]:
    """The notes beside a download: the units and caveats of the score columns (``table_notes``, with the state of the data), then the caveats of the result."""
    pl = r.payload
    entries = []
    if what == "scores" and names:
        nf = sum(1 for n in names if not n.startswith("Dark"))
        tags = [f"mblfplus_c{k + 1}" for k in range(nf)] + [f"mblfplus_d{k + 1}" for k in range(len(names) - nf)]
        for n, t in zip(names, tags):
            info = dict(r.var_info.get(t) or {})
            entries.append({"label": info.get("label", n), "export_name": n, "units": info.get("units"), "caveats": info.get("caveats") or []})
    rows: list[dict] = []
    try:
        from fluoviz.server.notes import table_notes
        rows = table_notes(p, entries)
    except Exception:                                                           # noqa: BLE001 - notes never stop a download
        rows = [{"subject": e["export_name"], "text": f"Units: {e['units']}."} for e in entries if e.get("units")]
    subject = {"scores": "scores", "draws": "draws"}.get(what, what)
    seen = {(x.get("subject", ""), x.get("text", "")) for x in rows}
    for c in pl.get("caveats") or []:
        k = (subject, c["text"])
        if k not in seen:
            seen.add(k)
            rows.append({"subject": subject, "text": c["text"], "anchor": "fit"})
    if what in ("classes", "samples"):
        u = next((g.get("units") for g in pl.get("grid") or [] if g["name"] == "fluorescence"), "")
        rows.append({"subject": what, "text": f"Units: the fluorescence in {u or 'the units of the data'}, the absorbance in absorbance units."})
    if what == "draws":
        rows.append({"subject": "draws", "text": "The draws were thinned per chain before they were kept; the convergence checks were computed on all of them."})
    return rows


def export(p, r, fit_of, what: str, fmt: str | None, fields: dict | None = None) -> tuple[bytes, str, str, list]:
    if what not in WHATS:
        raise HTTPException(400, f"'what' must be one of: {', '.join(WHATS)}.")
    fmt = fmt or FORMATS[what][0]
    if fmt not in FORMATS[what]:
        raise HTTPException(400, f"The {what} can be downloaded as: {', '.join(FORMATS[what])}.")
    names = None
    if what == "scores":
        data, names = scores(r)
    elif what == "classes":
        data = classes(r, fmt)
    elif what == "spectra":
        data = spectra(r, fmt)
    elif what == "covariates":
        data = covariates(r)
    elif what == "noise":
        data = noise(r)
    elif what == "diagnostics":
        data = diagnostics(r)
    elif what == "samples":
        data = samples(r, fit_of(r), fmt)
    elif what == "openfluor":
        data, extra = openfluor(p, r, fit_of(r), fields or {})
        return data, f"{r.id}_openfluor.txt", TXT, extra + notes(p, r, what, names)
    else:
        data = draws(r, fit_of(r))
    media = {"csv": CSV, "npz": NPZ, "zip": ZIP}[fmt]
    return data, f"{r.id}_{what}.{fmt}", media, notes(p, r, what, names)


# ----------------------------------------------------------------------------- a scan (GET /scan/{rid}/export)
def scan_table(p, r) -> tuple[bytes, list[dict]]:
    """The table of a scan as CSV (one line per model) and its notes: what elpd and Pareto k are, the choice, and the state of the data."""
    pl = r.payload
    ch = pl.get("choice") or {}
    rows = []
    for x in pl.get("rows") or []:
        lo, cmp_, fw, st = x.get("loo") or {}, x.get("compare") or {}, x.get("feasible") or {}, x.get("seeds") or {}
        rows.append([CHOICE_NAME.get(x["kind"], x["kind"]), x["K"], x.get("n_dark", 0), x.get("seed"), x.get("error") or (x.get("verdict") or {}).get("level"),
                     (x.get("use") or {}).get("used"), lo.get("elpd"), lo.get("se"), lo.get("p_loo"), cmp_.get("elpd_diff"), cmp_.get("se_diff"),
                     "" if not cmp_ else ("yes" if cmp_.get("within_one_se") else "no"), lo.get("n_bad"), lo.get("k_max"), fw.get("median"), fw.get("strict_median"),
                     "" if not x.get("chains") else ("yes" if x["chains"].get("agree") else "no"), st.get("min"), x.get("seconds"),
                     "best" if x["key"] == ch.get("best") else "", "chosen" if x["key"] == ch.get("chosen") else ""])
    data = _csv(["model", "fluorescent classes", "dark classes", "seed", "convergence", "classes used", "elpd_loo", "elpd SE", "p_loo", "elpd difference to the best",
                 "SE of the difference", "within one SE of the best", "samples with Pareto k > 0.7", "largest Pareto k", "widest feasible shear (median)", "widest feasible shear, strict (median)",
                 "chains agree", "smallest congruence over seeds", "seconds", "best", "one-SE choice"], rows)
    notes = []
    try:
        from fluoviz.server.notes import table_notes
        notes = table_notes(p, [])
    except Exception:                                                           # noqa: BLE001 - notes never stop a download
        notes = []
    notes += [{"subject": "elpd_loo", "text": "The expected log predictive density of every sample held out whole (PSIS-LOO), summed over the samples; higher is better. "
                                              "Compare models of the same data only. The difference to the best has the SE of the paired differences."},
              {"subject": "Pareto k", "text": "Above 0.7 the leave-one-out of a sample is unreliable: the model changes noticeably without it."},
              {"subject": "widest feasible shear", "text": "The range of the shear S_k - a S_l between two classes of a kind, both directions, in unit shapes of the other "
                                                           "class, over which nothing becomes negative beyond 2 SDs of the measurement error (0 = unique). The solutions inside "
                                                           "the feasible set fit equally well: no elpd can choose among them. The strict column asks for exact non-negativity "
                                                           "everywhere, which the far tails of the shapes, below the noise, decide: it is narrower and overstates how well the "
                                                           "classes are identified."},
              {"subject": "choice", "text": ch.get("text") or ""}]
    return data, notes


CHOICE_NAME = {"bfp": "BFP", "mvtblf_plus": "MvtBLF+"}

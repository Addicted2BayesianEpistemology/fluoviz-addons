"""Running a fit in the Stan engine and keeping it: the job folder, the call, and the fit as a block of arrays a result can hold (``pack`` / ``unpack``; no file is needed to
read a result back, also after the project was closed and opened again).  numpy only on this side."""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from .. import vendor  # noqa: F401
from . import engine as E
from .data import Prepared
from .spec import Config

FORMAT = 1


def job_input(prepared: Prepared, cfg: Config) -> tuple[dict, dict]:
    arrays = {}
    for d, m in enumerate(prepared.modes, start=1):
        arrays.update({f"C{d}": m.coords, f"Y{d}": m.data, f"W{d}": m.weights, f"B{d}": m.basis, f"S{d}": np.array(float(m.scale))})
    X = prepared.cov.X if prepared.cov is not None else np.zeros((prepared.N, 0))
    arrays["X"] = X
    inp = {"kind": cfg.kind, "K": cfg.K, "n_dark": cfg.n_dark, "noise": cfg.noise, "link": cfg.link, "slack": cfg.slack, "priors": dict(cfg.priors),
           "chains": cfg.chains, "warmup": cfg.warmup, "draws": cfg.draws, "adapt_delta": cfg.adapt_delta, "max_treedepth": cfg.max_treedepth, "keep": cfg.keep,
           "seed": cfg.seed, "D": len(prepared.modes), "L": int(X.shape[1])}
    return inp, arrays


def run(prepared: Prepared, cfg: Config, data_dir: Path, progress=None) -> tuple[object, dict, dict]:
    """Sample the posterior.  Returns ``(fit, meta, packed)``: the package's fit object, ``output.json`` of the job (diagnostics, timings) and the packed fit."""
    eng = E.locate(data_dir)
    if eng.state != "ready":
        raise E.EngineError(eng.message)
    base = E.engine_dir(data_dir) / "jobs"
    base.mkdir(parents=True, exist_ok=True)
    job = Path(tempfile.mkdtemp(prefix=time.strftime("fit-%Y%m%d-%H%M%S-"), dir=str(base)))
    try:
        inp, arrays = job_input(prepared, cfg)
        (job / "input.json").write_text(json.dumps(inp), encoding="utf-8")
        np.savez(job / "input.npz", **arrays)
        meta = E.run_job(eng, data_dir, job, progress)
        packed = pack_folder(job / "fit")
        return unpack(packed), meta, packed
    finally:
        shutil.rmtree(job, ignore_errors=True)


def pack_folder(folder: Path) -> dict:
    """The saved fit (``fit.json`` + ``fit.npz`` of the package) as ``{"version", "meta", "arrays"}``; the draws are kept as float32 (they only serve summaries)."""
    meta = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
    with np.load(folder / "fit.npz") as z:
        arrays = {k: (z[k].astype(np.float32) if k.startswith("draws_") and z[k].dtype == np.float64 else z[k]) for k in z.files}
    return {"version": FORMAT, "meta": meta, "arrays": arrays}


def pack(fit) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        fit.save(Path(tmp) / "fit")
        return pack_folder(Path(tmp) / "fit")


def unpack(packed: dict):
    """The package's fit object from a packed fit."""
    import bfp
    import mblfplus as mp
    if not isinstance(packed, dict) or int(packed.get("version", 0)) != FORMAT:
        raise ValueError("This result was made by another version of the add-on: fit it again.")
    meta = packed["meta"]
    cls = {"MvtBLFPlus": mp.MvtBLFPlus, "BFP": bfp.BFP}[meta["class"]]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "fit"
        folder.mkdir()
        (folder / "fit.json").write_text(json.dumps(meta), encoding="utf-8")
        arrays = {k: np.asarray(v) for k, v in packed["arrays"].items()}
        arrays = {k: (v.astype(np.float64) if v.dtype == np.float32 else v) for k, v in arrays.items()}
        X = arrays.pop("X")
        np.savez(folder / "fit.npz", X=X, **arrays)
        return cls.load(folder)

"""The fit job: prepare the modes, sample the posterior in the Stan engine, summarise it and save the numbered result ``mblfplus-N``."""
from __future__ import annotations

import time
from pathlib import Path

from fluoviz.server.analysis import result_public, save_result

from ..core import fitting
from ..core.spec import Config
from . import payload as PL
from . import prep
from .results import RESULT_KIND


def title_for(cfg: Config, prepared) -> str:
    what = " and ".join(i.name for i in prepared.info)
    model = "MvtBLF+" if cfg.kind == "mvtblf_plus" else "BFP"
    dark = f" + {cfg.n_dark} dark" if cfg.n_dark else ""
    cov = f", covariates {', '.join(prepared.cov.labels)}" if prepared.cov is not None else ""
    return f"{model}: {cfg.K}{dark} classes of the {what}{cov}"


def run_fit(p, cfg: Config, progress, data_dir: Path) -> dict:
    t0 = time.time()
    sig0 = p.signature()
    progress(0.01, "Preparing the data")
    prepared = prep.get_prepared(p, cfg, progress.sub(0.0, 0.06))
    cfg.check_samples(prepared.N)
    fit, meta, packed = fitting.run(prepared, cfg, data_dir, progress.sub(0.06, 0.9))
    progress(0.92, "Summarising the posterior: classes, scores, covariates, measurement error")
    payload, variables, var_info, summary = PL.assemble(prepared, cfg, fit, meta, packed, time.time() - t0)
    if p.signature() != sig0:
        raise ValueError("The data or the corrections changed while the model was fitted, so it was not saved (it would describe data that no longer exist). Fit it again.")
    title = cfg.title or title_for(cfg, prepared)
    if cfg.replace and cfg.replace in p.results and not cfg.title:
        title = p.results[cfg.replace].title
    r = save_result(p, RESULT_KIND, title, cfg.to_dict(), payload, summary, sample_ids=list(prepared.ids), variables=variables, var_info=var_info, obj=fit, data_sig=sig0,
                    rid=cfg.replace)
    progress(1.0, "Done")
    return {"result": result_public(p, r, with_payload=False), "rid": r.id}

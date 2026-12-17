"""The saved model of kind ``mblfplus``: apply a fitted model of non-negative latent classes (MvtBLF+ or BFP) to NEW samples without fitting anything again (SPEC section 7).

For every new sample the model reads its EEM and absorbance spectrum like the training samples and gives:

* the score of every class (``mblfplus_c<k>``, dark classes ``mblfplus_d<k>``: the posterior mean in the units of the data, as on the result's page) with its standard deviation
  (``_sd``) and 90 % interval (``_lo``, ``_hi``), from the score integral of the package (``score_posterior``) over the posterior draws of the fit;
* how typical it is (``mblfplus_loo``: its log predictive density per measured value; a new sample is held out by nature, so the number is comparable with the leave-one-out of the
  training samples) and the word ``mblfplus_typical``: ``inside`` (at least the 5 % point of the training samples), ``unusual`` (between the 1 % and the 5 % points), ``outside``
  (below the 1 % point); FluoViz's status is ``outside`` for ``outside`` (limit 99 %) or for ``unusual`` and ``outside`` (limit 95 %);
* the misfit of its EEM (and absorbance) against the classes (``mblfplus_misfit``, ``mblfplus_misfit_abs``);
* with the absorbance: the absorbance predicted from the EEM and how far the measured spectrum is from it (``mblfplus_abs_surprise``);
* ``inspect``: the sample's EEM, what the classes make of it, the residual and each class's part, and its absorbance against the classes and against the prediction from the EEM.

Plain English in everything a person reads.
"""
from __future__ import annotations

import numpy as np

from fluoviz.analysis.frozen import Applier, ApplyData, ApplyOutput, FrozenError, SavedModel, Statuses
from fluoviz.analysis.frozen.kinds import _decomp as D

from .model import Evaluation, PlusModel

KIND = "mblfplus"
LABEL = "Non-negative latent classes"
TYPICAL_WORDS = {"inside": "inside what the model knows", "unusual": "unusual for the model", "outside": "outside what the model knows", "unknown": "not judged",
                 "unusable": "cannot be used"}
FEASIBLE = ("A non-negative factorisation is not unique: a range of class shapes and scores (the feasible set) describes the data equally well, and inside it the prior of the "
            "fit decides. The scores of new samples inherit this: compare them with the training samples of the same model, never across models.")


def options_for() -> list[dict]:
    return [D.choice_option("limit", "Limit for a sample outside the model", "99", [{"value": "99", "label": "99 %"}, {"value": "95", "label": "95 %"}],
                            "A new sample whose measurements are less probable under the model (log density per measured value) than those of all but 1 % of the training samples "
                            "is outside what the model knows; between 1 % and 5 % it is unusual. With 99 % only the samples outside are reported as 'Poorly described by the model'; "
                            "with 95 % the unusual ones are reported too.")]


def outputs_for(model: PlusModel) -> list[dict]:
    out = []
    units = (model.tree["modes"][0].get("units") or "data units")
    for k, (tag, name) in enumerate(zip(model.tags, model.class_names)):
        dark = tag.startswith("mblfplus_d")
        u = "absorbance" if dark else units
        out += [{"name": tag, "label": f"{name}: score ({u})", "kind": "numeric", "units": u,
                 "description": f"The posterior mean of the score of {name.lower()} (its mean intensity over the {'absorbance spectrum' if dark else 'EEM'}), from the sample's measurements "
                                "and the posterior of the training fit."},
                {"name": f"{tag}_sd", "label": f"{name}: uncertainty of the score", "kind": "numeric", "units": u,
                 "description": f"The posterior standard deviation of the score of {name.lower()}."},
                {"name": f"{tag}_lo", "label": f"{name}: score, lower 5 % point", "kind": "numeric", "units": u,
                 "description": f"The lower end of the 90 % interval of the score of {name.lower()}."},
                {"name": f"{tag}_hi", "label": f"{name}: score, upper 95 % point", "kind": "numeric", "units": u,
                 "description": f"The upper end of the 90 % interval of the score of {name.lower()}."},
                {"name": tag.replace("mblfplus_", "mblfplus_log", 1), "label": f"{name}: log-score (natural log of {u})", "kind": "numeric", "units": f"log({u})",
                 "description": f"The posterior mean of the natural logarithm of the score of {name.lower()}: the scale the model has the scores on (log-normal), the one "
                                "for clustering, LDA and distances."},
                {"name": tag.replace("mblfplus_", "mblfplus_log", 1) + "_sd", "label": f"{name}: uncertainty of the log-score", "kind": "numeric", "units": f"log({u})",
                 "description": f"The posterior standard deviation of the natural logarithm of the score of {name.lower()}."}]
    out.append({"name": "mblfplus_misfit", "label": "Non-negative classes: misfit of the fluorescence (relative)", "kind": "numeric", "units": "ratio (0 = described exactly)",
                "description": "The root mean square of the EEM minus the classes, relative to that of the EEM (0 = described exactly)."})
    if "absorbance" in model.names:
        out.append({"name": "mblfplus_misfit_abs", "label": "Non-negative classes: misfit of the absorbance (relative)", "kind": "numeric", "units": "ratio (0 = described exactly)",
                    "description": "The root mean square of the absorbance spectrum minus the classes, relative to that of the spectrum."})
        out.append({"name": "mblfplus_abs_surprise", "label": "Non-negative classes: absorbance against its prediction from the EEM", "kind": "numeric",
                    "units": "root mean square of z (about 1 = as expected)",
                    "description": "How far the measured absorbance spectrum is from the spectrum the model predicts from the EEM alone: the root mean square over the wavelengths of "
                                   "(measured - predicted) / predictive SD. About 1 when they agree; much larger values point to an inner-filter problem or to something that "
                                   "absorbs without fluorescing that the training samples did not have."})
    out += [{"name": "mblfplus_loo", "label": "Non-negative classes: how typical (log density per value)", "kind": "numeric",
             "units": "log density per measured value (nats; rescaled data)",
             "description": "The log predictive density of the sample's measurements per measured value: low = the model finds the sample surprising. A new sample is held out by "
                            "nature, so the number compares with the leave-one-out of the training samples."},
            {"name": "mblfplus_typical", "label": "Non-negative classes: inside, unusual or outside", "kind": "category",
             "description": "inside: at least as typical as 95 % of the training samples; unusual: between the 1 % and 5 % points; outside: below the 1 % point."},
            {"name": "mblfplus_measured", "label": "Non-negative classes: what was measured", "kind": "category", "description": "Which of the model's measurements the sample has."},
            {"name": "flag", "label": "Non-negative classes status in words", "kind": "category", "description": "How typical the sample is for the model, in words."},
            {"name": "status", "label": "Status", "kind": "category", "description": "Fits the model / Poorly described by the model / Cannot be used."}]
    return out


def judge(model: PlusModel, ev: Evaluation, opts: dict) -> tuple[np.ndarray, list, np.ndarray]:
    lev = str(opts["limit"])
    st = Statuses(ev.n)
    st.flag(~ev.usable, "unusable", lambda i: " ".join(ev.why[i]) or "This sample cannot be used.")
    bad = ("outside",) if lev == "99" else ("outside", "unusual")
    out = ev.usable & np.isin(ev.typical, bad)

    def why(i):
        lim = ev.limits[i] or {}
        held = "held out" if lim.get("held_out") else "in-sample"
        return (f"It is {TYPICAL_WORDS[ev.typical[i]]}: its measurements have a log density of {D.g(ev.per_value[i])} per value, below the "
                f"{'1 %' if ev.typical[i] == 'outside' else '5 %'} point of the training samples with the same measurements ({D.g(lim.get('q01' if ev.typical[i] == 'outside' else 'q05'))}, "
                f"{held}). It contains something the training samples did not, or it was measured differently.")
    st.flag(out, "outside", why)
    unusual_ok = ev.usable & (ev.typical == "unusual") & ~out
    st.flag(unusual_ok, "ok", why)
    unknown = ev.usable & (ev.typical == "unknown")
    st.flag(unknown, "ok", "There are no training samples with the same measurements to compare it with, so how typical it is was not judged.")
    partial = ev.usable & ~ev.present.all(axis=1)
    st.flag(partial, "ok", lambda i: "It has only its " + " and ".join(n for n, p in zip(model.names, ev.present[i]) if p)
            + ": its scores come from that alone, with wider intervals.")
    if model.cov is not None:
        def unknown_why(i):
            w = [x for x in (ev.cov_why[i] if i < len(ev.cov_why) else []) if x]
            head = ("Its covariates are not known (" + "; ".join(w) + ")") if w else "Its covariates are not known (the metadata lack them)"
            return head + ", so its scores come from its measurements alone, with the covariates averaged over the training samples: their intervals are wider."
        st.flag(ev.usable & ~ev.known, "ok", unknown_why)
    big = ev.usable & np.isfinite(ev.abs_surprise if ev.abs_surprise is not None else np.full(ev.n, np.nan)) & (np.nan_to_num(ev.abs_surprise if ev.abs_surprise is not None else 0) > 3)
    st.flag(big, "ok", lambda i: f"Its absorbance is far from the absorbance the model predicts from its EEM (root mean square z {D.g(ev.abs_surprise[i])}; about 1 is expected): "
                                 "an inner-filter problem, or something that absorbs without fluorescing, can do this.")
    flag = np.array([TYPICAL_WORDS["unusable"] if not ev.usable[i] else TYPICAL_WORDS[ev.typical[i]] for i in range(ev.n)], dtype=object).astype(str)
    return st.array(), st.reasons, flag


def publish(model: PlusModel, ev: Evaluation, status, flag) -> tuple[dict, dict]:
    var: dict = {}
    for k, tag in enumerate(model.tags):
        var[tag], var[f"{tag}_sd"], var[f"{tag}_lo"], var[f"{tag}_hi"] = ev.scores[:, k], ev.sd[:, k], ev.lower[:, k], ev.upper[:, k]
        lt = tag.replace("mblfplus_", "mblfplus_log", 1)                         # 1.4.0: the log-scores
        nan = np.full(ev.n, np.nan)
        var[lt] = ev.log_scores[:, k] if ev.log_scores is not None else nan
        var[f"{lt}_sd"] = ev.log_sd[:, k] if ev.log_sd is not None else nan
    var["mblfplus_misfit"] = ev.misfit.get("fluorescence", np.full(ev.n, np.nan))
    if "absorbance" in model.names:
        var["mblfplus_misfit_abs"] = ev.misfit.get("absorbance", np.full(ev.n, np.nan))
        var["mblfplus_abs_surprise"] = ev.abs_surprise if ev.abs_surprise is not None else np.full(ev.n, np.nan)
    var["mblfplus_loo"] = ev.per_value
    var["mblfplus_typical"] = np.where(ev.usable, ev.typical, "unusable").astype(str)
    var["mblfplus_measured"] = np.array([" and ".join(n for n, p in zip(model.names, row) if p) or "nothing" for row in ev.present], dtype=object).astype(str)
    var["flag"] = flag
    var["status"] = status
    info = {o["name"]: {k: o[k] for k in ("kind", "label", "description", "units") if k in o} for o in outputs_for(model)}
    return {k: v for k, v in var.items() if k in info}, info


def description_for(model: PlusModel, n_samples: int | None = None) -> str:
    t = model.tree
    what = " and ".join({"fluorescence": "EEMs", "absorbance": "absorbance spectra"}[n] for n in model.names)
    kind = "MvtBLF+ (every class a non-negative surface of free shape)" if t.get("kind") == "mvtblf_plus" else "BFP (every class an emission spectrum times an excitation spectrum)"
    nd = int(t.get("n_dark", 0))
    cov = "" if model.cov is None else f" The scores depend on the covariates {D.join_words(model.cov['labels'])}."
    return (f"A Bayesian model of non-negative latent classes, {kind}, of the {what}{f' of {n_samples} samples' if n_samples else ''}, with {model.K - nd} fluorescent "
            f"class{'es' if model.K - nd != 1 else ''}{f' and {nd} dark' if nd else ''}.{cov} For each new sample the model reads its measurements exactly like the training "
            "samples (the same points, the same clean-up of the absorbance, the same scale; nothing is estimated from the new samples), integrates its class scores over the "
            "posterior of the fit, and compares how probable its measurements are with the training samples.")


class MblfplusApplier(Applier):
    def __init__(self, saved: SavedModel):
        super().__init__(saved)
        self.model = PlusModel(saved.meta.get("model"))

    def options(self) -> list[dict]:
        return [dict(o) for o in (self.saved.meta.get("options") or options_for())]

    def describe(self) -> dict:
        m, t = self.model, self.model.tree
        v = self.saved.meta.get("validation") or {}
        nd = int(t.get("n_dark", 0))
        training = {"Samples": int(v.get("n_samples", len(t.get("ids") or []))), "Measurements": " and ".join({"fluorescence": "EEM", "absorbance": "absorbance"}[n] for n in m.names),
                    "Model": "MvtBLF+" if t.get("kind") == "mvtblf_plus" else "BFP", "Classes": f"{m.K - nd} fluorescent" + (f", {nd} dark" if nd else ""),
                    "Posterior draws used for new samples": int(m.scorer.n_draws), "Importance draws per posterior draw": int(m.scorer.n_importance)}
        verdict = t.get("verdict") or {}
        if verdict.get("level"):
            training["Convergence of the fit"] = ({"ok": "passed its checks", "warn": "passed with warnings", "bad": "did NOT pass its checks"}[verdict["level"]]
                                                  + (f" (largest R-hat {float(t['max_rhat']):.3f})" if t.get("max_rhat") is not None else ""))
        if m.cov is not None:
            training["Covariates"] = D.join_words(m.cov["labels"])
        for mo in t["modes"]:
            training[f"{mo['name'].capitalize()}: points"] = int(np.asarray(mo["coords"]).shape[0])
        if v.get("reproduction"):
            training["Training scores re-read through the recipe"] = str(v["reproduction"])
        inputs = ["The fluorescence matrix (EEM) of every sample, read at the points of the model's grid."]
        if "absorbance" in m.names:
            inputs.append("The absorbance spectrum of every sample, cleaned like the training spectra. FluoViz's data recipe needs it for EVERY sample the model is applied to: "
                          "a sample without a spectrum cannot be chosen (on the page of the result, the samples without a spectrum are scored from their EEM alone).")
        if m.cov is not None:
            keys = m.meta_keys()
            inputs.append(f"The covariates {D.join_words(m.cov['labels'])}" + (f" from the metadata columns {D.join_words([k[5:] for k in keys])} when the sample has them" if keys else "")
                          + ". A sample without them is scored from its fluorescence (and absorbance) alone, with the covariates averaged over the training samples.")
        caveats = [FEASIBLE, "Every new sample is read exactly like the training samples; nothing is estimated again from the new samples.",
                   "The scores average over the posterior of the training fit: a new sample informs its own scores, not the classes."]
        typ = (t.get("reference") or {}).get("typical") or {}
        full = typ.get("+".join(m.names)) or {}
        if not full.get("held_out"):
            caveats.append("The fit had no leave-one-out, so the training samples' own values (in-sample, a little too good) set the limits: a new sample is called unusual a "
                           "little too often.")
        if verdict.get("level") in ("warn", "bad"):
            head = ("The fit of this model did NOT pass its sampler checks: do not interpret what it gives for new samples; fit it again and save the new fit."
                    if verdict["level"] == "bad" else "The fit of this model passed its sampler checks with warnings: its intervals are less precise than they look.")
            caveats.insert(0, " ".join([head] + [str(x) for x in verdict.get("items") or []]))
        elif not verdict:
            caveats.append("The convergence verdict of the fit was not kept: check it on the page of the result.")
        if any(t.get("empty") or []):
            names = [n for n, e in zip(m.class_names, t["empty"]) if e]
            caveats.append(f"The size of {D.join_words(names)} may be zero in the fit: the scores of {'that class' if len(names) == 1 else 'those classes'} say little.")
        lims = [D.limit_entry(f"How typical, {lab} (all measurements)", full.get(q), f"The log density per measured value below which a sample is {word}.")
                for lab, q, word in (("1 % point", "q01", "outside what the model knows"), ("5 % point", "q05", "unusual"))]
        return D.describe_block(self.saved, inputs, training, lims, caveats)

    def apply(self, data: ApplyData, options: dict, progress) -> ApplyOutput:
        m = self.model
        opt = D.settings(self.options(), options)
        progress(0.03, "reading the samples")
        progress(0.1, "integrating the class scores of every sample")
        ev = m.evaluate(data, opt.get("min_coverage", 0.0))
        progress(0.8, "judging the samples")
        status, reasons, flag = judge(m, ev, opt)
        variables, info = publish(m, ev, status, flag)
        ref = m.tree.get("reference") or {}
        ref_scores = ref.get("fit_scores")
        plot = D.plot_block("Scores of the classes", m.tags, m.class_names, ev.scores, None if ref_scores is None else np.asarray(ref_scores, float), m.tree.get("ids"))
        full = ((ref.get("typical") or {}).get("+".join(m.names)) or {})
        lim = full.get("q01" if str(opt["limit"]) == "99" else "q05")
        diag = [D.diagnostic("How typical the samples are", "Each point is a sample: its log predictive density per measured value (higher = more typical). The grey points are the "
                             + ("training samples, held out (leave-one-out)." if full.get("held_out") else "training samples, in-sample (the fit had no leave-one-out)."),
                             "Log density per value", ev.per_value, full.get("values"), lim, f"{opt['limit']} % limit")]
        if ev.abs_surprise is not None:
            diag.append(D.diagnostic("Absorbance against its prediction from the EEM", "Root mean square over the wavelengths of (measured - predicted) / predictive SD: about 1 when "
                                     "the absorbance agrees with the fluorescence. The grey points are the training samples (in-sample).", "Root mean square z", ev.abs_surprise,
                                     ref.get("abs_surprise")))
        payload = {"plot": plot, "diagnostics": diag, "notes": list(data.notes)}
        summary = D.summary_block(status, n_unusual=int(np.sum(ev.typical == "unusual")), n_outside=int(np.sum(ev.typical == "outside")), limit=str(opt["limit"]),
                                  modes=list(m.names))
        text = (f"The saved model '{self.saved.title}' (non-negative latent classes of the {' and '.join(m.names)}) was applied to {D.plural(data.n, 'new sample')}. "
                f"{D.counts_sentence(status)}  Method: each sample was read like the training samples, its class scores were integrated over {m.scorer.n_draws} posterior draws "
                f"of the fit ({m.scorer.n_importance} importance draws each), and the probability of its measurements was compared with the training samples "
                f"({'held out' if full.get('held_out') else 'in-sample'}).")
        progress(1.0, "done")
        return ApplyOutput(variables=variables, var_info=info, status=status, reasons=reasons, payload=payload, summary=summary, text=text)

    def inspect(self, data: ApplyData, options: dict, index: int) -> dict:
        m = self.model
        opt = D.settings(self.options(), options)
        i = int(index)
        if not 0 <= i < data.n:
            raise FrozenError("There is no such sample in this application.")
        sub = data.subset([i])
        ev = m.evaluate(sub, opt.get("min_coverage", 0.0))
        if not ev.usable[0]:
            raise FrozenError(" ".join(ev.why[0]) or "This sample cannot be shown against the model.")
        return inspect_block(m, sub, ev, title=f"{data.ids[i]}: the sample against the classes")


def inspect_block(m: PlusModel, data, ev: Evaluation, title: str = "") -> dict:
    """The pictures of ONE sample (``ev`` of one sample): its EEM, the classes' part, the residual and every fluorescent class's part (images on the grid of the data), and its
    absorbance against the classes and against the prediction from the EEM (curves)."""
    sc = m.scorer
    f, a = sc.mode("fluorescence"), sc.mode("absorbance")
    sid = data.ids[0]
    words = [f"{sid}: {TYPICAL_WORDS[ev.typical[0]]} (log density {D.g(ev.per_value[0])} per value)."]
    words.append("Scores: " + "; ".join(f"{n} {D.g(ev.scores[0, k])} ({D.g(ev.lower[0, k])} to {D.g(ev.upper[0, k])})" for k, n in enumerate(m.class_names)) + ".")
    images, labels, signed = {}, {}, []
    if f is not None and ev.present[0, f] and data.em is not None:
        fit = sc.fitted(f, ev.cond)[:, 0]
        Y = ev.Ys[f][:, 0]
        images["measured"] = m.eem_image(data, Y)
        images["fitted"] = m.eem_image(data, fit)
        images["residual"] = m.eem_image(data, Y - fit)
        labels.update(measured="Measured (at the points of the model)", fitted="What the classes make of it", residual="Residual (measured - classes)")
        signed.append("residual")
        nf = m.K - int(m.tree.get("n_dark", 0))
        for k in range(nf):
            images[f"class{k + 1}"] = m.eem_image(data, sc.fitted(f, ev.cond, k)[:, 0])
            labels[f"class{k + 1}"] = f"{m.class_names[k]}'s part"
        words.append(f"Misfit of the EEM {D.g(100 * ev.misfit['fluorescence'][0])} %.")
    out = D.inspect_block(images, labels, " ".join(words), signed=tuple(signed), ex=None if data.ex is None else np.asarray(data.ex, float),
                          em=None if data.em is None else np.asarray(data.em, float), units=str(m.tree["modes"][0].get("units") or ""), title=title,
                          facts={"scores": ev.scores[0], "per_value": float(ev.per_value[0])})
    if a is not None and ev.present[0, a]:
        x = np.asarray(m.tree["modes"][a]["coords"], float)[:, 0]
        series = [{"name": "Measured", "values": ev.Ys[a][:, 0]}, {"name": "The classes", "values": sc.fitted(a, ev.cond)[:, 0]}]
        if ev.abs_pred is not None and np.isfinite(ev.abs_pred["mean"][:, 0]).any():
            series += [{"name": "Predicted from the EEM", "values": ev.abs_pred["mean"][:, 0]}, {"name": "Lower 5 % point", "values": ev.abs_pred["lower"][:, 0]},
                       {"name": "Upper 95 % point", "values": ev.abs_pred["upper"][:, 0]}]
            out["text"] += (f" Absorbance against its prediction from the EEM: root mean square z {D.g(ev.abs_surprise[0])}, "
                            f"{D.g(100 * ev.abs_outside[0])} % of the wavelengths outside the 90 % band (about 1 and 10 % are expected).")
        out["curves"] = {"x": x, "label": "Absorbance", "series": series}
    return out

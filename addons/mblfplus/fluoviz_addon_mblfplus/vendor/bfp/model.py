"""BFP: Bayesian functional PARAFAC, joint with the absorbance (report "Bayesian factor models for EEMs: theory",
chapter 4 and appendix C).

BFP is MvtBLF+ (`mblfplus.NonNegativeFactorModel`: skeleton, log-normal scores with covariates and a free covariance,
class sizes under the multiplicative gamma process, relabelling, score integral, prediction, PSIS-LOO) whose
fluorescence loading is bilinear,

    S_k(lambda, mu) = u_k(lambda) v_k(mu) e^{r_k(lambda, mu)} / Z_k,

and whose absorbance spectrum is tied to the excitation spectrum by the Kasha-Vavilov rule,
epsilon_k = v_k e^{-h_k} / phi_k. The slack r_k (the interaction of the log-surface, with zero margins) and the
deviation h_k are optional. Dark classes are as in MvtBLF+.

Mode 1 must be an EEM: coordinates (M, 2) with the emission wavelength first and the excitation wavelength second
(pixels excised for scatter are simply absent). Mode indices are 1-based.
"""

from pathlib import Path

import numpy as np

from mblfplus.bases import axis_basis
from mblfplus.data import _trapezoid
from mblfplus.init import ridge_log_fit
from mblfplus.model import NonNegativeFactorModel, unit_volume

STAN_DIR = Path(__file__).parent / "stan"


def _axis(values, decimals=6):
    """Sorted distinct values (rounded, so that the wavelengths of two modes match) and the index of every value."""
    r = np.round(np.asarray(values, dtype=float), decimals)
    u, inv = np.unique(r, return_inverse=True)
    return u, np.asarray(inv).reshape(-1)


def log_unit_volume(x, w, axis=-2):
    """log of exp(x) normalised to unit weighted sum along ``axis``; as the Stan function."""
    m = x.max(axis=axis, keepdims=True)
    return x - m - np.log(np.sum(np.moveaxis(np.moveaxis(np.exp(x - m), axis, -1) * w, -1, axis), axis=axis,
                                 keepdims=True))


class BFP(NonNegativeFactorModel):
    """Bayesian functional PARAFAC with non-negative bilinear classes, joint with the absorbance.

    Parameters
    ----------
    n_components : number of fluorescent classes (a cap); n_dark : dark classes (absorbance only).
    absorbance : the absorbance mode (1-based, default 2), or None when there is no absorbance.
    link : "kasha" (the absorbance of a fluorescent class is v_k e^{-h_k} / phi_k, the default) or "free" (a free
        non-negative absorbance spectrum per class, as in MvtBLF+).
    slack : add the multiplicative slack r_k with half-normal scale ``slack_scale`` (posterior of sigma_rk: the
        departure of class k from rank one); slack_n_basis : functions per axis of its tensor basis.
    deviation : add the deviation h_k from the Kasha-Vavilov rule, scale ``h_scale``; h_n_basis functions.
    emission_lengthscale, excitation_lengthscale : of the unit-variance squared-exponential kernels of the latent
        log-spectra (default: a tenth of the range of the axis); spectra_n_basis : at most that many functions.
    amp_uv_median, amp_uv_sd : log-normal prior of the amplitudes of log u_k and log v_k.
    Other parameters: those of `mblfplus.MvtBLFPlus` (skeleton, scores, sizes, other modes).
    """

    program = "bfp"
    stan_dir = STAN_DIR
    class_axes = {**NonNegativeFactorModel.class_axes, "log_u": (1,), "log_v": (1,), "sigma_r": (0,), "z_r": (1,),
                  "log_phi": (0,), "z_h": (1,)}

    def __init__(self, n_components, n_dark=0, absorbance=2, link="kasha", slack=False, slack_n_basis=5,
                 slack_scale=0.25, deviation=False, h_n_basis=8, h_scale=0.25, emission_lengthscale=None,
                 excitation_lengthscale=None, spectra_n_basis=30, amp_uv_median=2.0, amp_uv_sd=0.5, **kwargs):
        super().__init__(n_components, n_dark, **kwargs)
        if link not in ("kasha", "free"):
            raise ValueError('link must be "kasha" or "free"')
        if absorbance is None and (n_dark or deviation):
            raise ValueError("dark classes and the deviation h need the absorbance mode")
        self.absorbance, self.link = absorbance, link
        self.dark_mode = absorbance if absorbance else 2
        self.slack, self.slack_n_basis, self.slack_scale = bool(slack), int(slack_n_basis), float(slack_scale)
        self.deviation, self.h_n_basis, self.h_scale = bool(deviation), int(h_n_basis), float(h_scale)
        self.emission_lengthscale, self.excitation_lengthscale = emission_lengthscale, excitation_lengthscale
        self.spectra_n_basis = int(spectra_n_basis)
        self.priors.update(amp_uv_median=amp_uv_median, amp_uv_sd=amp_uv_sd)

    def kinds(self, D):
        kind, is_ref = super().kinds(D)
        fluo = self.groups == 0
        kind[0, fluo] = 2
        if self.absorbance and self.link == "kasha":
            kind[self.absorbance - 1, fluo] = 3
        return kind, is_ref

    # ------------------------------------------------------------------------------------------- Stan data
    def axes(self, modes):
        """Emission axis, mu axis (excitation and absorbance wavelengths), and the index arrays (0-based)."""
        eem = modes[0]
        if eem.coords.shape[1] != 2:
            raise ValueError("mode 1 must be an EEM: coordinates (M, 2), emission then excitation")
        em, em_idx = _axis(eem.coords[:, 0])
        ex_values = np.round(eem.coords[:, 1], 6)
        ab_values = np.round(modes[self.absorbance - 1].coords[:, 0], 6) if self.absorbance else np.zeros(0)
        mu, _ = _axis(np.r_[ex_values, ab_values])
        ex_idx = np.searchsorted(mu, ex_values)
        abs_idx = np.searchsorted(mu, ab_values)
        window = np.unique(ex_idx)
        w_u = _trapezoid(em)
        w_v = np.zeros(mu.size)
        w_v[window] = _trapezoid(mu[window])
        return dict(em=em, mu=mu, em_idx=em_idx, ex_idx=ex_idx, abs_idx=abs_idx, w_u=w_u / w_u.sum(),
                    w_v=w_v / w_v.sum())

    def spectra_bases(self, ax):
        """Latent bases of log u (emission axis) and log v (mu axis, centred on the excitation window), and the
        slack bases (their first ``slack_n_basis`` columns, with weighted mean zero)."""
        Phi_u = axis_basis(ax["em"], self.emission_lengthscale, self.spectra_n_basis)
        ls_v = self.excitation_lengthscale
        if ls_v is None:
            win = ax["mu"][ax["w_v"] > 0]
            ls_v = 0.1 * float(np.ptp(win)) if np.ptp(win) > 0 else 1.0
        Phi_v = axis_basis(ax["mu"], ls_v, self.spectra_n_basis)
        Phi_v = Phi_v - ax["w_v"] @ Phi_v                      # v is normalised on the window: no constant there
        Psi_u = Phi_u[:, : self.slack_n_basis] - ax["w_u"] @ Phi_u[:, : self.slack_n_basis]
        Psi_v = Phi_v[:, : self.slack_n_basis]
        return Phi_u, Phi_v, Psi_u, Psi_v

    def stan_data(self, modes, X=None):
        data = super().stan_data(modes, X)
        ax = self.axes(modes)
        Phi_u, Phi_v, Psi_u, Psi_v = self.spectra_bases(ax)
        if self.absorbance:
            ab = modes[self.absorbance - 1]
            Phi_h = axis_basis(ab.coords[:, 0], None, self.h_n_basis)
        else:
            Phi_h = np.zeros((0, 1))
        data.update(n_em=ax["em"].size, n_mu=ax["mu"].size, q_u=Phi_u.shape[1], q_v=Phi_v.shape[1], Phi_u=Phi_u,
                    Phi_v=Phi_v, w_u=ax["w_u"], w_v=ax["w_v"], em_idx=ax["em_idx"] + 1, ex_idx=ax["ex_idx"] + 1,
                    has_slack=int(self.slack), q_ru=Psi_u.shape[1], q_rv=Psi_v.shape[1], Psi_u=Psi_u, Psi_v=Psi_v,
                    abs_mode=int(self.absorbance or 0), M_abs=int(ax["abs_idx"].size), abs_idx=ax["abs_idx"] + 1,
                    has_h=int(self.deviation), q_h=Phi_h.shape[1], Phi_h=Phi_h,
                    amp_uv_loc=np.log(np.broadcast_to(np.asarray(self.priors["amp_uv_median"], float), (2,))),
                    amp_uv_sd=np.broadcast_to(np.asarray(self.priors["amp_uv_sd"], float), (2,)).copy(),
                    slack_scale=self.slack_scale, h_scale=self.h_scale)
        self.axes_ = ax
        self.bases_ = dict(Phi_u=Phi_u, Phi_v=Phi_v, Psi_u=Psi_u, Psi_v=Psi_v, Phi_h=Phi_h)
        return data

    def _extra_layout(self):
        return ("em_idx", "ex_idx", "abs_idx", "abs_mode", "has_slack", "has_h", "q_ru", "q_rv")

    # ------------------------------------------------------------------------------------------------ inits
    def _loading_inits(self, data, modes, f):
        """MvtBLF+ inits for the free classes; for the bilinear classes the emission and excitation profiles of
        the NMF surfaces (weighted means over the other axis: exact for a rank-one surface), and the apparent
        yields from the NMF absorbance spectra."""
        load, Lam = super()._loading_inits(data, modes, f)
        K = self.K
        amp_uv = np.exp(data["amp_uv_loc"])
        em_idx, ex_idx = data["em_idx"] - 1, data["ex_idx"] - 1
        w1 = modes[0].weights
        a_u, a_v = np.zeros((data["q_u"], K)), np.zeros((data["q_v"], K))
        log_phi = np.zeros(K)
        win = np.flatnonzero(data["w_v"] > 0)
        ps = np.cumsum([0] + data["p"])
        Pr = [data["Pr"][d, : data["p"][d], : data["M"][d]] for d in range(data["D"])]
        for k in range(K):
            if data["kind"][0, k] != 2:
                continue
            fk = f[0][:, k]
            u = np.bincount(em_idx, w1 * fk, data["n_em"]) / np.maximum(np.bincount(em_idx, w1, data["n_em"]), 1e-300)
            v = np.bincount(ex_idx, w1 * fk, data["n_mu"]) / np.maximum(np.bincount(ex_idx, w1, data["n_mu"]), 1e-300)
            a_u[:, k] = ridge_log_fit(np.maximum(u, 1e-12), data["Phi_u"], data["w_u"], amp_uv[0])
            wv = data["w_v"][win] / data["w_v"][win].sum()
            a_v[:, k] = ridge_log_fit(np.maximum(v[win], 1e-12), data["Phi_v"][win], wv, amp_uv[1])
            lu = log_unit_volume(data["Phi_u"] @ (amp_uv[0] * a_u[:, k])[:, None], data["w_u"])[:, 0]
            lv = log_unit_volume(data["Phi_v"] @ (amp_uv[1] * a_v[:, k])[:, None], data["w_v"])[:, 0]
            S = unit_volume((lu[em_idx] + lv[ex_idx])[:, None], w1)[:, 0]
            Lam[ps[0]:ps[1], k] = Pr[0] @ S
            if data["abs_mode"] and data["kind"][data["abs_mode"] - 1, k] == 3:
                d = data["abs_mode"] - 1
                v_abs = np.exp(lv[data["abs_idx"] - 1])
                ratio = float(v_abs @ f[d][:, k]) / max(float(v_abs @ v_abs), 1e-300)
                log_phi[k] = -np.log(max(ratio, 1e-6))
                Lam[ps[d]:ps[d + 1], k] = Pr[d] @ (v_abs / np.exp(log_phi[k]))
        scale = 1.0 if self.centered_alpha else 0.0
        load.update(amp_uv=amp_uv, a_u_raw=a_u * (amp_uv[0] if scale else 1.0), a_v_raw=a_v * (amp_uv[1] if scale else 1.0),
                    sigma_r=np.full(K * data["has_slack"], 0.05), z_r=np.zeros((data["has_slack"] * data["q_ru"] *
                                                                                 data["q_rv"], K)),
                    log_phi=log_phi, sigma_h=np.full(data["has_h"], 0.05), z_h=np.zeros((data["has_h"] * data["q_h"], K)))
        return load, Lam

    # ------------------------------------------------------------------------------------------------- draws
    def _shapes(self, data):
        sh = super()._shapes(data)
        K = data["K"]
        sh.update(log_u=(data["n_em"], K), log_v=(data["n_mu"], K), amp_uv=(2,), sigma_r=(data["has_slack"] * K,),
                  z_r=(data["has_slack"] * data["q_ru"] * data["q_rv"], K), log_phi=(K,), sigma_h=(data["has_h"],),
                  z_h=(data["has_h"] * data["q_h"], K))
        return sh

    def _slack_draws(self, idx):
        """r_k on the EEM pixels, (chain, draw, M_1, K) (zero without slack)."""
        lay = self.data_layout
        C = self.draws["lp__"].shape[0]
        M1 = len(lay["em_idx"])
        if not lay["has_slack"]:
            return np.zeros((C, len(idx), M1, self.K))
        # Stan's to_matrix(z, q_ru, q_rv) is column-major: Z[c, s, i, j, k] is entry (j, i) of the q_ru x q_rv matrix
        Z = self.draws["z_r"][:, idx].reshape(C, len(idx), lay["q_rv"], lay["q_ru"], self.K)
        em, ex = np.asarray(lay["em_idx"]) - 1, np.asarray(lay["ex_idx"]) - 1
        r = np.einsum("mj,csijk,mi->csmk", self.bases_["Psi_u"][em], Z, self.bases_["Psi_v"][ex])
        return self.draws["sigma_r"][:, idx][:, :, None, :] * r

    def _surface_draws(self, d, idx):
        kind = np.asarray(self.data_layout["kind"])
        out = super()._surface_draws(d, idx)                     # free classes (zero elsewhere)
        lay = self.data_layout
        if d == 1:
            em, ex = np.asarray(lay["em_idx"]) - 1, np.asarray(lay["ex_idx"]) - 1
            x = self.draws["log_u"][:, idx][:, :, em, :] + self.draws["log_v"][:, idx][:, :, ex, :] + self._slack_draws(idx)
            S = unit_volume(x, self.modes[0].weights)
            out = np.where(kind[0] == 2, S, out)
        if d == lay["abs_mode"]:
            ab = np.asarray(lay["abs_idx"]) - 1
            x = self.draws["log_v"][:, idx][:, :, ab, :] - self.draws["log_phi"][:, idx][:, :, None, :]
            if lay["has_h"]:
                h = np.einsum("mq,csqk->csmk", self.bases_["Phi_h"], self.draws["z_h"][:, idx])
                x = x - self.draws["sigma_h"][:, idx, 0][:, :, None, None] * h
            out = np.where(kind[d - 1] == 3, np.exp(x), out)
        return out

    def spectra(self, max_draws=None):
        """Emission and excitation spectra of the classes: dict with ``emission`` (axis), ``u`` (chain, draw,
        n_em, K), ``mu`` (axis: excitation and absorbance wavelengths), ``v`` (chain, draw, n_mu, K); u has unit
        weighted mean on the emission axis, v on the excitation window. Dark classes: not used (prior draws)."""
        idx = self._index(max_draws)
        return {"emission": self.axes_["em"], "u": np.exp(self.draws["log_u"][:, idx]), "mu": self.axes_["mu"],
                "v": np.exp(self.draws["log_v"][:, idx])}

    def yields(self):
        """Apparent quantum yields phi_k (chain, draw, K), in the units of the data (link "kasha" only)."""
        return np.exp(self.draws["log_phi"])

    def slack_share(self, max_draws=None):
        """Share of the slack in the variation of the log-surface of every class, (chain, draw, K):
        sum_m w_m r_k(m)^2 / sum_m w_m (log S_k(m) - mean)^2 (zero without slack). It measures the departure
        from rank one; it does not count fluorophores (report, section "The slack")."""
        idx = self._index(max_draws)
        r = self._slack_draws(idx)
        lay = self.data_layout
        em, ex = np.asarray(lay["em_idx"]) - 1, np.asarray(lay["ex_idx"]) - 1
        logS = self.draws["log_u"][:, idx][:, :, em, :] + self.draws["log_v"][:, idx][:, :, ex, :] + r
        w = self.modes[0].weights
        c = logS - np.einsum("m,csmk->csk", w, logS)[:, :, None, :]
        return np.einsum("m,csmk->csk", w, r * r) / np.einsum("m,csmk->csk", w, c * c)

    def identified_quantities(self):
        q = super().identified_quantities()
        fluo = np.flatnonzero(self.groups == 0)
        q["log_u"] = self.draws["log_u"][..., fluo]
        q["log_v"] = self.draws["log_v"][..., fluo]
        if self.absorbance and self.link == "kasha":
            q["log_phi"] = self.draws["log_phi"][..., fluo]
        if self.slack:
            q["sigma_r"] = self.draws["sigma_r"][..., fluo]
        if self.deviation:
            q["sigma_h"] = self.draws["sigma_h"]
        return q

    # ------------------------------------------------------------------------------------------- save/load
    def _settings(self):
        out = super()._settings()
        out.pop("amp_uv_median", None)
        out.pop("amp_uv_sd", None)
        out.update(absorbance=self.absorbance, link=self.link, slack=self.slack, slack_n_basis=self.slack_n_basis,
                   slack_scale=self.slack_scale, deviation=self.deviation, h_n_basis=self.h_n_basis,
                   h_scale=self.h_scale, emission_lengthscale=self.emission_lengthscale,
                   excitation_lengthscale=self.excitation_lengthscale, spectra_n_basis=self.spectra_n_basis,
                   amp_uv_median=self.priors["amp_uv_median"], amp_uv_sd=self.priors["amp_uv_sd"])
        return out

    def _extra_arrays(self):
        out = {f"bfp_{k}": v for k, v in self.bases_.items()}
        out.update({f"bfpaxis_{k}": v for k, v in self.axes_.items()})
        return out

    def _load_extra(self, z, meta):
        self.bases_ = {k[4:]: z[k] for k in z.files if k.startswith("bfp_")}
        self.axes_ = {k[8:]: z[k] for k in z.files if k.startswith("bfpaxis_")}

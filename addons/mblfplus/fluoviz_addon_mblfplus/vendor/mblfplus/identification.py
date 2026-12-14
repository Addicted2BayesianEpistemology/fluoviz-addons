"""What the data determine: relabelling of the classes, the feasible interval of the shear between two classes and
the range of a removal over it (report, sections "What the data determine" and "Inside the feasible set the prior
decides" of chapter 3, Proposition "The shear between two classes" and equation shear-R).
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def congruence_features(lam, grams):
    """Per draw, the loading of every class as a vector with unit norm in every mode where it is present.

    lam : list over modes of (S, p_d, K) loadings on the data bases; grams : list over modes of Cholesky factors R_d
    (p_d x p_d upper) of B_d'W_d B_d, so that ||R_d lambda||^2 is the weighted L2 norm of the function B_d lambda.
    Returns (S, D, P_max, K) zero-padded vectors; the congruence of two classes is the mean over the modes where
    both are present of the inner products.
    """
    S, K = lam[0].shape[0], lam[0].shape[2]
    pmax = max(l.shape[1] for l in lam)
    out = np.zeros((S, len(lam), pmax, K))
    for d, (l, R) in enumerate(zip(lam, grams)):
        v = np.einsum("ij,sjk->sik", R, l)
        nrm = np.linalg.norm(v, axis=1, keepdims=True)
        out[:, d, : l.shape[1]] = np.divide(v, nrm, out=np.zeros_like(v), where=nrm > 0)
    return out


def _congruence(F, ref):
    """(S, K, K) congruence between the classes of every draw (rows) and of a reference (columns)."""
    num = np.einsum("sdpk,dpl->skl", F, ref)
    present = (np.linalg.norm(F, axis=2) > 0).astype(float)                        # (S, D, K)
    ref_present = (np.linalg.norm(ref, axis=1) > 0).astype(float)                 # (D, K)
    count = np.einsum("sdk,dl->skl", present, ref_present)
    return np.divide(num, count, out=np.zeros_like(num), where=count > 0)


def relabel_permutations(F, groups, lp=None, n_iter=5):
    """Permutations that align the classes of every draw with a common reference (congruence matching, as fluoViz
    does for PARAFAC). F: (S, D, P, K) from `congruence_features`; groups: (K,) labels (classes are only permuted
    within their group, e.g. fluorescent and dark); lp: log density per draw (the reference starts at its maximum).

    Returns perms (S, K): class perms[s, j] of draw s becomes class j; and the mean congruence (S,) with the reference.
    """
    S, D, P, K = F.shape
    groups = np.asarray(groups)
    ref = F[int(np.argmax(lp)) if lp is not None else 0].copy()
    perms = np.tile(np.arange(K), (S, 1))
    for _ in range(n_iter):
        C = _congruence(F, ref)
        new = np.tile(np.arange(K), (S, 1))
        for g in np.unique(groups):
            idx = np.flatnonzero(groups == g)
            for s in range(S):
                rows, cols = linear_sum_assignment(-C[s][np.ix_(idx, idx)])
                new[s, idx[cols]] = idx[rows]
        aligned = np.take_along_axis(F, new[:, None, None, :], axis=3)
        ref_new = aligned.mean(axis=0)
        nrm = np.linalg.norm(ref_new, axis=1, keepdims=True)
        ref_new = np.divide(ref_new, nrm, out=np.zeros_like(ref_new), where=nrm > 0)
        stable = np.array_equal(new, perms)
        perms, ref = new, ref_new
        if stable:
            break
    C = _congruence(np.take_along_axis(F, perms[:, None, None, :], axis=3), ref)
    return perms, np.mean(np.diagonal(C, axis1=1, axis2=2), axis=1)


def shear_intervals(surfaces, scores):
    """Feasible interval of the shear between every ordered pair of classes (Proposition "The shear").

    Replacing S_k by S_k - a S_l and eta_il by eta_il + a eta_ik leaves the signals unchanged; the result is
    non-negative iff  -min_i eta_il / eta_ik  <=  a  <=  min_t S_k(t) / S_l(t).

    surfaces : (..., M, K) the loadings of the classes on the grid of every mode, stacked (all modes together: a
        class is one vector, since its score is shared by the modes); scores : (..., N, K).
    Returns lower, upper (..., K, K): entry [k, l] is the interval of the shear that subtracts class l from class k
    (zero on the diagonal).
    """
    S = np.asarray(surfaces, dtype=float)
    E = np.asarray(scores, dtype=float)
    K = S.shape[-1]
    upper = np.zeros(S.shape[:-2] + (K, K))
    lower = np.zeros(E.shape[:-2] + (K, K))
    for k in range(K):
        for l in range(K):
            if k == l:
                continue
            sl, sk = S[..., l], S[..., k]
            ratio = np.where(sl > 0, sk / np.where(sl > 0, sl, 1.0), np.inf)
            upper[..., k, l] = np.min(ratio, axis=-1)
            ek, el = E[..., k], E[..., l]
            r = np.where(ek > 0, el / np.where(ek > 0, ek, 1.0), np.inf)
            lower[..., k, l] = -np.min(r, axis=-1)
    return lower, upper


def sheared_removal(R_k, R_l, eta_in_k, eta_in_l, a):
    """Removal reported for class l after the shear a (equation shear-R): w R_l + (1 - w) R_k with
    w = eta_l^in / (eta_l^in + a eta_k^in). Class k keeps its removal."""
    w = eta_in_l / (eta_in_l + a * eta_in_k)
    return w * R_l + (1 - w) * R_k


def removal_ranges(R, eta_in, lower, upper):
    """Range of the removal of every class over the feasible shears with every other class.

    R : (..., K) removals; eta_in : (..., K) scores before the treatment; lower, upper: (..., K, K) from
    `shear_intervals` (entry [k, l]: the shear subtracting l from k, which moves the removal of l).
    Returns low, high (..., K, K): entry [k, l] is the range of the removal of class l over the shears with class k;
    the overall range of class l is the min / max over k.
    """
    R = np.asarray(R, dtype=float)
    eta_in = np.asarray(eta_in, dtype=float)
    K = R.shape[-1]
    lo = np.repeat(R[..., None, :], K, axis=-2).copy()
    hi = lo.copy()
    for k in range(K):
        for l in range(K):
            if k == l:
                continue
            ends = np.stack([sheared_removal(R[..., k], R[..., l], eta_in[..., k], eta_in[..., l], a)
                             for a in (lower[..., k, l], upper[..., k, l])], axis=0)
            lo[..., k, l] = np.min(ends, axis=0)
            hi[..., k, l] = np.max(ends, axis=0)
    return lo, hi

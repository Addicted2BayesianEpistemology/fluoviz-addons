"""Synthetic treatment data with known answers: four fluorophores (the spectra of FluoViz's own example), a removal of each across a step, and dose series with a known dose-response.

The EEM of a sample is the sum over the components of ``amount x picture``, so the removal of a peak, a region or a component follows from the amounts exactly."""
from __future__ import annotations

import numpy as np
import pandas as pd

from fluoviz.core.synthetic import true_loadings

EX = np.arange(220.0, 451.0, 5.0)
EM = np.arange(280.0, 581.0, 5.0)
WL = np.arange(230.0, 501.0, 2.0)
ETA = np.array([0.25, 0.35, 0.70, 0.55])                          # the removal of every component across the step
N_PAIRS = 16
DOSES = np.array([0, 0, 0, 1, 2, 4, 6, 9, 13, 20, 30, 45], float)
D50 = np.array([25.0, 15.0, 6.0, 3.0])                            # mg/L; every component: 1 / (1 + D / D50)
DILUTIONS = (0.25, 0.5, 1.0)


def images() -> np.ndarray:
    """``(4, n_em, n_ex)``, each with a highest value of 1."""
    A, B = true_loadings(EX, EM)
    img = np.einsum("mf,xf->fmx", B, A)
    return img / img.reshape(4, -1).max(axis=1)[:, None, None]


def absorb(amounts) -> np.ndarray:
    s = np.stack([np.exp(-0.014 * (WL - 254)), np.exp(-0.018 * (WL - 254)), 0.4 * np.exp(-0.5 * ((WL - 278) / 14) ** 2), 0.3 * np.exp(-0.5 * ((WL - 272) / 10) ** 2)])
    return 0.02 * np.asarray(amounts) @ s


def treatment(noise: float = 0.0, seed: int = 0):
    """``(X, A_abs, meta, amounts)`` of ``N_PAIRS`` campaigns before and after the step, with removals scattered around :data:`ETA`."""
    rng = np.random.default_rng(seed)
    before = np.exp(rng.normal(np.log([3.0, 2.0, 1.6, 0.8]), 0.35, (N_PAIRS, 4)))
    eta = ETA + rng.normal(0, 0.04, (N_PAIRS, 4))
    amounts = np.vstack([before, before * (1 - eta)])
    ids = [f"in_{k:02d}" for k in range(N_PAIRS)] + [f"out_{k:02d}" for k in range(N_PAIRS)]
    meta = pd.DataFrame({"point": ["GAC inlet"] * N_PAIRS + ["GAC outlet"] * N_PAIRS, "campaign": [f"day {k + 1}" for k in range(N_PAIRS)] * 2, "DOC": amounts @ [0.8, 0.6, 0.4, 0.2]}, index=ids)
    return amounts, meta


def series(sizes=(1.0,), names=("water A",), seed: int = 1):
    """Bottles of dose series: ``amounts (n, 4)`` and the metadata (``dose``, ``water``)."""
    a0 = np.array([3.0, 2.0, 1.6, 0.8])
    am, rows, ids = [], [], []
    for s, n in zip(sizes, names):
        for k, d in enumerate(DOSES):
            am.append(s * a0 / (1 + d / D50))
            rows.append({"dose": d, "water": n, "bottle": "raw" if d == 0 else "carbon"})
            ids.append(f"{n.replace(' ', '')}_{k:02d}")
    return np.array(am), pd.DataFrame(rows, index=ids)


def eems(amounts, noise: float, seed: int = 2, proportional: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = np.einsum("nf,fmx->nmx", amounts, images())
    if noise:
        X = X * np.exp(noise * rng.standard_normal((X.shape[0], 1, 1))) if proportional else X + noise * rng.standard_normal(X.shape)
    X[:, EM[:, None] < EX[None, :] + 15.0] = np.nan                # below the Rayleigh line: hidden, as scatter is
    return X


def true_shares(readout, amounts) -> np.ndarray:
    """The shares of the four components in a read-out, from the truth."""
    img = images()
    img[:, EM[:, None] < EX[None, :] + 15.0] = np.nan
    X = np.einsum("nf,fmx->nmx", amounts, img)
    c = readout.components(img, EX, EM, amounts, readout.positions(X, EX, EM))
    return c / c.sum(axis=1, keepdims=True)

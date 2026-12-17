"""Dataset-level diagnostics: diversity, redundancy, and synthetic-vs-real fit.

All metrics work in the feature space of :mod:`hyprior.features`, robustly
scaled with statistics of a *reference* set (the real data when available) so
that numbers are comparable across generators.
"""
from __future__ import annotations

import numpy as np

from .features import FEATURES, compute_many


def _clean(F: np.ndarray) -> np.ndarray:
    return F[np.all(np.isfinite(F), 1)]


def scaler(ref: np.ndarray):
    ref = _clean(ref)
    med = np.median(ref, 0)
    iqr = np.subtract(*np.percentile(ref, [75, 25], 0))
    iqr = np.where(iqr > 1e-9, iqr, ref.std(0) + 1e-9)
    return lambda F: (_clean(F) - med) / iqr


def _knn_radius(X: np.ndarray, k: int) -> np.ndarray:
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    return np.sort(D, 1)[:, k]


def diversity(F: np.ndarray, scale=None, max_n: int = 2000, seed: int = 0) -> dict:
    """Spread and redundancy of one dataset in scaled feature space."""
    X = (scale or scaler(F))(F)
    rng = np.random.default_rng(seed)
    if len(X) > max_n:
        X = X[rng.choice(len(X), max_n, replace=False)]
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    np.fill_diagonal(D, np.inf)
    nn = D.min(1)
    cov = np.cov(X.T) + 1e-6 * np.eye(X.shape[1])
    sign, logdet = np.linalg.slogdet(cov)
    return {
        "mean_pairwise_dist": float(D[np.isfinite(D)].mean()),
        "logdet_cov": float(logdet),
        "median_nn_dist": float(np.median(nn)),
        # nearest neighbour closer than 0.25 IQR units over all features combined
        "near_duplicate_frac": float(np.mean(nn < 0.25)),
    }


def shape_redundancy(series, n_pairs: int = 20000, points: int = 128, thr: float = 0.95, seed=0) -> float:
    """Fraction of random pairs whose z-normalised, resampled shapes correlate above thr."""
    rng = np.random.default_rng(seed)
    S = []
    for s in series:
        s = np.asarray(s, float); s = s[np.isfinite(s)]
        if len(s) < 8 or s.std() == 0:
            continue
        r = np.interp(np.linspace(0, len(s) - 1, points), np.arange(len(s)), s)
        S.append((r - r.mean()) / (r.std() + 1e-12))
    S = np.array(S)
    i, j = rng.integers(0, len(S), n_pairs), rng.integers(0, len(S), n_pairs)
    keep = i != j
    c = (S[i[keep]] * S[j[keep]]).mean(1)
    return float(np.mean(np.abs(c) > thr))


def mmd_rbf(X: np.ndarray, Y: np.ndarray, max_n: int = 1500, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    if len(X) > max_n: X = X[rng.choice(len(X), max_n, replace=False)]
    if len(Y) > max_n: Y = Y[rng.choice(len(Y), max_n, replace=False)]
    Z = np.r_[X, Y]
    D2 = ((Z[:, None] - Z[None]) ** 2).sum(-1)
    h = np.median(D2[D2 > 0])
    K = np.exp(-D2 / h)
    n = len(X)
    return float(K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean())


def prdc(real: np.ndarray, fake: np.ndarray, k: int = 5, max_n: int = 2000, seed: int = 0) -> dict:
    """Precision / recall / density / coverage (Naeem et al., 2020) in feature space."""
    rng = np.random.default_rng(seed)
    if len(real) > max_n: real = real[rng.choice(len(real), max_n, replace=False)]
    if len(fake) > max_n: fake = fake[rng.choice(len(fake), max_n, replace=False)]
    rr, fr = _knn_radius(real, k), _knn_radius(fake, k)
    D = np.sqrt(((real[:, None] - fake[None]) ** 2).sum(-1))       # (R, F)
    inside = D < rr[:, None]
    return {
        "precision": float(inside.any(0).mean()),      # fake samples that look real
        "recall": float((D < fr[None, :]).any(1).mean()),  # real samples the fake set reaches
        "density": float(inside.sum(0).mean() / k),
        "coverage": float((D.min(1) < rr).mean()),      # real neighbourhoods containing a fake
    }


def compare(real_series, synth_series, F_real=None, F_synth=None) -> dict:
    """Synthetic-vs-real report: MMD, PRDC, and per-feature KS statistics."""
    from scipy.stats import ks_2samp
    F_real = compute_many(real_series) if F_real is None else F_real
    F_synth = compute_many(synth_series) if F_synth is None else F_synth
    sc = scaler(F_real)
    R, S = sc(F_real), sc(F_synth)
    out = {"mmd": mmd_rbf(R, S), **prdc(R, S)}
    out["ks"] = {f: float(ks_2samp(R[:, i], S[:, i]).statistic) for i, f in enumerate(FEATURES)}
    return out

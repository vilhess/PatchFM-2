"""Cheap, dependency-free time-series features (catch22 / tsfeatures flavoured).

Used three ways: (1) the quality filter, (2) diversity and redundancy
diagnostics, (3) comparing synthetic and real feature distributions.  All
features are computed on the robustly standardised series so they are
invariant to level and scale.
"""
from __future__ import annotations

import numpy as np

FEATURES = [
    "acf1", "acf10_sum", "diff_acf1", "spec_entropy", "dom_freq_log", "seas_strength",
    "trend_strength", "lin_pred_r2", "nonlin_gain", "skew", "kurt_log", "hurst",
    "flat_frac", "zero_frac", "crossing_rate", "arch_acf1", "lumpiness", "max_level_shift",
]


def _acf(x: np.ndarray, nlags: int) -> np.ndarray:
    n = len(x)
    f = np.fft.rfft(x - x.mean(), n=2 * n)
    ac = np.fft.irfft(f * np.conj(f))[: nlags + 1]
    return ac / ac[0] if ac[0] > 0 else np.zeros(nlags + 1)


def _ar_r2(x: np.ndarray, p: int = 8, quad: bool = False) -> float:
    n = len(x)
    if n < 4 * p:
        return 0.0
    X = np.stack([x[p - k - 1:n - k - 1] for k in range(p)], 1)
    if quad:
        X = np.c_[X, X[:, 0] ** 2, X[:, 0] * X[:, 1], X[:, 1] ** 2, np.abs(X[:, 0])]
    X = np.c_[np.ones(len(X)), X]
    y = x[p:]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ coef
    return float(max(0.0, 1 - r.var() / max(y.var(), 1e-12)))


def compute(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    out = np.full(len(FEATURES), np.nan)
    if n < 32:
        return out
    raw = x
    med = np.median(x)
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    sd = x.std()
    if sd < 1e-12:
        return out
    z = (x - x.mean()) / sd
    ac = _acf(z, min(n // 2, 400))
    d = np.diff(z)
    dac = _acf(d, 1) if d.std() > 0 else np.zeros(2)
    # spectrum
    P = np.abs(np.fft.rfft(z * np.hanning(n))) ** 2
    P = P[1:]
    Pn = P / P.sum() if P.sum() > 0 else np.ones_like(P) / len(P)
    H = float(-(Pn * np.log(Pn + 1e-300)).sum() / np.log(len(Pn)))
    k = int(np.argmax(P)) + 1
    # seasonality: highest acf peak at lag >= 2 after the first zero crossing
    zc = np.flatnonzero(ac < 0)
    start = max(2, int(zc[0]) if len(zc) else len(ac))
    seas = float(np.clip(ac[start:].max(), 0, 1)) if start < len(ac) else 0.0
    # trend strength via a long moving average
    w = max(3, n // 10)
    sm = np.convolve(z, np.ones(w) / w, mode="valid")
    zr = z[w // 2: w // 2 + len(sm)]
    tr = float(np.clip(1 - np.var(zr - sm) / max(np.var(zr), 1e-12), 0, 1))
    lin = _ar_r2(z)
    nl = _ar_r2(z, quad=True)
    # Hurst via aggregated-variance on dyadic scales
    scales = [s for s in (2, 4, 8, 16, 32, 64) if n // s >= 8]
    if len(scales) >= 3:
        v = [np.var(z[: n // s * s].reshape(-1, s).mean(1)) for s in scales]
        slope = np.polyfit(np.log(scales), np.log(np.maximum(v, 1e-12)), 1)[0]
        hurst = float(np.clip(1 + slope / 2, 0, 1.5))
    else:
        hurst = np.nan
    # residual heteroscedasticity
    r = d - d.mean()
    arch = float(_acf(r**2, 1)[1]) if (r**2).std() > 0 else 0.0
    blocks = z[: n // 10 * 10].reshape(10, -1)
    lump = float(np.var(blocks.var(1)))
    mls = float(np.abs(np.diff(blocks.mean(1))).max())
    rq = (raw - med) / (iqr if iqr > 0 else sd)
    flat = float(np.mean(np.diff(raw) == 0))
    out[:] = [
        ac[1], float((ac[1:11] ** 2).sum()), dac[1], H, np.log(k / n), seas, tr, lin,
        max(0.0, nl - lin), float(np.mean(z**3)), float(np.log(np.mean(z**4))), hurst,
        flat, float(np.mean(raw == 0)), float(np.mean(np.diff(np.sign(rq)) != 0)), arch, lump, mls,
    ]
    return out


def compute_many(series) -> np.ndarray:
    return np.stack([compute(s) for s in series])

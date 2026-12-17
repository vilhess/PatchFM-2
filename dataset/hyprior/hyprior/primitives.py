"""Stochastic and structural primitives that the causal and dynamical families
cover poorly.  Mostly the complementary mechanisms TempoPFN mixes in (OU,
sawtooth, steps, spikes, ForecastPFN-style trend x seasonality, volatility,
fractal processes), plus intermittent demand, which dominates retail benchmarks
(M5 and friends) and none of the reference generators produce.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from .context import Context, loguniform
from .gp import periodic_sample


def _seasonal(ctx: Context, rng, n, n_comp=None):
    s = np.zeros(n)
    for _ in range(n_comp or int(rng.integers(1, 3))):
        s += rng.uniform(0.2, 1.0) * periodic_sample(ctx.sample_period(rng), float(loguniform(rng, 0.5, 3)), n, rng)
    return s


def trend_season(ctx: Context, rng):
    """ForecastPFN-style: trend (*|+) seasonality, Weibull-ish noise, damped/changepoint trends."""
    n = ctx.length
    t = np.arange(n) / n
    kind = str(rng.choice(["linear", "exp", "damped", "changepoint", "logistic"]))
    if kind == "linear":
        tr = rng.normal(0, 1) * t
    elif kind == "exp":
        tr = np.expm1(rng.normal(0, 1.5) * t)
    elif kind == "damped":
        phi = rng.uniform(0.9, 0.999)
        tr = rng.normal(0, 1) * (1 - phi ** np.arange(n)) / (1 - phi) / n
    elif kind == "logistic":
        tr = rng.normal(0, 1.5) / (1 + np.exp(-(t - rng.uniform(0.2, 0.8)) * loguniform(rng, 5, 60)))
    else:
        k = int(rng.integers(1, 6))
        cps = np.sort(rng.uniform(0, 1, k))
        sl = rng.normal(0, 1, k + 1)
        tr = np.cumsum(sl[np.searchsorted(cps, t)]) / n
    s = _seasonal(ctx, rng, n)
    amp = loguniform(rng, 0.05, 2.0)
    mult = rng.random() < 0.4
    base = (1 + amp * 0.3 * s) * (1 + tr) if mult else tr + amp * s * 0.3
    shape = rng.uniform(0.8, 3.0)
    noise = (rng.weibull(shape, n) - np.exp(np.log(np.log(2)) / shape)) * loguniform(rng, 0.005, 0.3)
    return base + noise * (np.abs(base).mean() + 0.1), {"trend": kind, "multiplicative": bool(mult)}


def ou_regime(ctx: Context, rng):
    """Ornstein-Uhlenbeck with regime-switching mean and/or volatility."""
    n = ctx.length
    theta = loguniform(rng, 0.002, 0.5)
    k = int(rng.integers(1, 4))
    mus, sig = rng.normal(0, 2, k), loguniform(rng, 0.1, 1, k)
    reg = np.zeros(n, int); t = 0; r = 0
    while t < n:
        d = int(loguniform(rng, 20, max(21, n))); reg[t:t + d] = r; t += d; r = int(rng.integers(k))
    a = np.exp(-theta)
    x = np.zeros(n)
    e = rng.standard_normal(n)
    for t in range(1, n):
        x[t] = mus[reg[t]] + a * (x[t - 1] - mus[reg[t]]) + sig[reg[t]] * np.sqrt(1 - a * a) * e[t]
    return x, {"theta": round(float(theta), 4), "regimes": k}


def arima(ctx: Context, rng):
    """ARIMA(p,d,q) with d in {0,1,2}: unit roots for random-walk-like series."""
    n = ctx.length
    p, q, d = int(rng.integers(0, 4)), int(rng.integers(0, 3)), int(rng.choice([0, 1, 1, 2], p=[0.3, 0.35, 0.25, 0.1]))
    roots = rng.uniform(1.1, 4.0, p) * rng.choice([-1, 1], p) if p else np.array([])
    ar = -np.poly(1 / roots)[1:] if p else np.array([])
    ma = rng.normal(0, 0.5, q)
    x = lfilter(np.r_[1.0, ma], np.r_[1.0, -ar], rng.standard_normal(n + 200))[200:]
    for _ in range(d):
        x = np.cumsum(x + (rng.normal(0, 0.05) if rng.random() < 0.5 else 0))
    return x, {"order": [p, d, q]}


def garch(ctx: Context, rng):
    """GARCH(1,1) returns with Student-t shocks; sometimes reported as a price path."""
    n = ctx.length
    a, b = rng.uniform(0.03, 0.15), rng.uniform(0.75, 0.95)
    b = min(b, 0.99 - a); w = 1 - a - b
    df = rng.uniform(3, 10)
    z = rng.standard_t(df, n) * np.sqrt((df - 2) / df)
    h, r = np.ones(n), np.zeros(n)
    for t in range(1, n):
        h[t] = w + a * r[t - 1] ** 2 + b * h[t - 1]
        r[t] = np.sqrt(h[t]) * z[t]
    price = rng.random() < 0.6
    x = np.cumsum(r * loguniform(rng, 0.002, 0.03)) if price else r
    return x, {"price_path": bool(price)}


def fractional(ctx: Context, rng):
    """Fractional Gaussian noise / Brownian motion (Davies-Harte), long memory."""
    n = ctx.length
    H = rng.uniform(0.15, 0.95)
    k = np.arange(n + 1)
    g = 0.5 * (np.abs(k + 1) ** (2 * H) - 2 * np.abs(k) ** (2 * H) + np.abs(k - 1) ** (2 * H))
    c = np.r_[g, g[-2:0:-1]]
    lam = np.clip(np.fft.fft(c).real, 0, None)
    m = len(c)
    z = rng.standard_normal(m) + 1j * rng.standard_normal(m)
    fgn = np.fft.fft(np.sqrt(lam / m) * z).real[:n]
    integ = rng.random() < 0.5
    return (np.cumsum(fgn) if integ else fgn), {"hurst": round(float(H), 3), "integrated": bool(integ)}


def intermittent(ctx: Context, rng):
    """Intermittent / count demand: seasonal occurrence probability x size distribution."""
    n = ctx.length
    p0 = loguniform(rng, 0.03, 0.9)
    logit = np.log(p0 / (1 - p0)) + (0.8 * _seasonal(ctx, rng, n, 1) if rng.random() < 0.6 else 0)
    if rng.random() < 0.4:    # slowly drifting popularity (product life-cycle)
        logit = logit + np.cumsum(rng.normal(0, 0.03, n))
    occ = rng.random(n) < 1 / (1 + np.exp(-logit))
    mean = loguniform(rng, 1, 50)
    r = loguniform(rng, 0.5, 10)  # negative-binomial dispersion
    size = rng.negative_binomial(r, r / (r + mean), n) + 1
    return (occ * size).astype(float), {"p_occurrence": round(float(p0), 3), "mean_size": round(float(mean), 2)}


def piecewise(ctx: Context, rng):
    """Steps / level shifts, sawtooth & square waves, spikes (TempoPFN-style)."""
    n = ctx.length
    kind = str(rng.choice(["steps", "sawtooth", "square", "spiky"]))
    t = np.arange(n)
    if kind == "steps":
        k = int(rng.integers(1, 12))
        cps = np.sort(rng.choice(np.arange(1, n), k, replace=False))
        lv = np.cumsum(rng.normal(0, 1, k + 1)) if rng.random() < 0.5 else rng.normal(0, 1, k + 1)
        x = lv[np.searchsorted(cps, t, side="right")]
        if rng.random() < 0.5:   # ramps instead of jumps
            x = lfilter([1 - 0.9], [1, -0.9], x)
    elif kind in ("sawtooth", "square"):
        P = ctx.sample_period(rng)
        drift = 1 + rng.normal(0, 0.05) * t / n
        ph = (t / P * drift + rng.uniform()) % 1
        x = ph if kind == "sawtooth" else (ph < rng.uniform(0.2, 0.8)).astype(float)
        if rng.random() < 0.5:
            x = x * (1 + rng.normal(0, 1) * t / n)
    else:
        x = np.zeros(n)
        m = int(rng.integers(1, max(2, n // 40)))
        idx = rng.choice(n, m, replace=False)
        x[idx] = rng.choice([-1, 1], m) * loguniform(rng, 1, 10, m)
        if rng.random() < 0.5:   # decaying spikes (impulse responses)
            x = lfilter([1], [1, -rng.uniform(0.5, 0.95)], x)
        P = ctx.sample_period(rng)
        if rng.random() < 0.5:
            x += 0.3 * np.sin(2 * np.pi * t / P)
    x = x + rng.normal(0, loguniform(rng, 0.001, 0.1), n) * (np.std(x) + 1e-3)
    return x, {"kind": kind}


PRIMITIVES = {
    "trend_season": (trend_season, 0.30), "ou_regime": (ou_regime, 0.14), "arima": (arima, 0.16),
    "garch": (garch, 0.10), "fractional": (fractional, 0.12), "piecewise": (piecewise, 0.18),
}

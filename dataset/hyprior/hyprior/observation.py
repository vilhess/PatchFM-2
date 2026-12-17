"""Observation model applied to every latent series, whatever family made it.

Real series are rarely the clean latent process: they are integrated
(stocks / cumulative counts), positive, counted, rounded, censored, offset and
scaled to arbitrary units, and sometimes carry calendar effects on top.  These
transforms are cheap and are where much of the "realism" of the marginal
distribution comes from.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .context import Context, loguniform, standardize
from .gp import periodic_sample


@dataclass
class ObservationConfig:
    p_integrate: float = 0.08
    p_overlay_season: float = 0.20
    p_overlay_trend: float = 0.15
    p_positive: float = 0.25       # exp / softplus link
    p_counts: float = 0.06         # Poisson observation of a positive rate
    p_quantize: float = 0.08
    p_censor: float = 0.04
    p_meas_noise: float = 0.30
    p_offset: float = 0.5
    scale_range: tuple = (1e-2, 1e4)
    p_missing: float = 0.0         # NaN blocks; off by default (enable for NaN-robust training)


def observe(x: np.ndarray, ctx: Context, rng: np.random.Generator,
            cfg: ObservationConfig | None = None, family: str = "") -> tuple[np.ndarray, list[str]]:
    cfg = cfg or ObservationConfig()
    n = len(x)
    ops: list[str] = []
    z = standardize(np.asarray(x, float))
    discrete = family == "intermittent"

    if not discrete:
        if rng.random() < cfg.p_integrate:
            z = standardize(np.cumsum(z * loguniform(rng, 0.05, 1.0) + rng.normal(0, 0.05)))
            ops.append("integrate")
        if rng.random() < cfg.p_overlay_season:
            amp = loguniform(rng, 0.1, 1.0)
            z = z + amp * standardize(periodic_sample(ctx.sample_period(rng), float(loguniform(rng, 0.5, 2.5)), n, rng))
            ops.append("season")
        if rng.random() < cfg.p_overlay_trend:
            z = z + rng.normal(0, 1.5) * np.linspace(0, 1, n) ** rng.uniform(0.5, 2.0)
            ops.append("trend")
        if rng.random() < cfg.p_meas_noise:
            z = z + rng.normal(0, loguniform(rng, 0.01, 0.3), n)
            ops.append("meas_noise")
        z = standardize(z)
        u = rng.random()
        if u < cfg.p_counts:
            rate = np.exp(np.clip(z * loguniform(rng, 0.2, 1.0) + np.log(loguniform(rng, 0.5, 200)), -20, 12))
            z = rng.poisson(rate).astype(float)
            ops.append("poisson")
            discrete = True
        elif u < cfg.p_counts + cfg.p_positive:
            if rng.random() < 0.5:
                z = np.exp(np.clip(z * loguniform(rng, 0.1, 1.0), -30, 30)); ops.append("exp")
            else:
                z = np.logaddexp(0, z * loguniform(rng, 0.5, 3.0) + rng.normal(0, 1)); ops.append("softplus")

    if not discrete:
        scale = loguniform(rng, *cfg.scale_range)
        offset = rng.normal(0, 3) * scale if (rng.random() < cfg.p_offset and not ops[-1:] in (["exp"], ["softplus"])) else 0.0
        z = z * scale + offset
        if rng.random() < cfg.p_quantize:
            q = np.std(z) * loguniform(rng, 0.005, 0.2)
            z = np.round(z / q) * q; ops.append("quantize")
        if rng.random() < cfg.p_censor:
            lo = np.quantile(z, rng.uniform(0.02, 0.2))
            z = np.maximum(z, lo); ops.append("censor")
    if cfg.p_missing > 0 and rng.random() < cfg.p_missing:
        for _ in range(int(rng.integers(1, 4))):
            t0 = int(rng.integers(0, n)); d = int(loguniform(rng, 1, max(2, n / 10)))
            z[t0:t0 + d] = np.nan
        ops.append("missing")
    return z, ops

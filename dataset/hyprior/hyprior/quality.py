"""Rejection rules that keep the corpus useful rather than merely large.

The study plan warns that diversity is not the goal; usefulness is.  A random
nonlinear system easily produces series that are numerically broken,
saturated, stuck, or indistinguishable from white noise.  Such series teach a
forecaster nothing and waste budget, so they are rejected, except for a small
quota of noise-like series (real corpora do contain them, and a model must
learn to predict the mean there).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import _ar_r2


@dataclass
class QualityConfig:
    min_predictability: float = 0.05   # max(linear, quadratic) AR(8) R^2 on the latent series
    p_keep_noise: float = 0.10         # fraction of noise-like series still kept
    max_abs_z: float = 40.0
    max_flat_frac: float = 0.5
    spiky_families: tuple = ("piecewise", "intermittent", "garch", "primitive")
    noise_exempt: tuple = ("intermittent",)  # sparse demand is legitimately hard to predict
    enabled: bool = True


def check(latent: np.ndarray, final: np.ndarray, family: str, meta: dict,
          rng: np.random.Generator, cfg: QualityConfig | None = None) -> tuple[bool, str]:
    cfg = cfg or QualityConfig()
    if not np.all(np.isfinite(latent)):
        return False, "nonfinite"
    f = final[np.isfinite(final)]
    if len(f) < 0.5 * len(final) or not np.all(np.isfinite(f)):
        return False, "nonfinite"
    sd = latent.std()
    if sd < 1e-8 * (np.abs(latent).mean() + 1e-12) or sd == 0 or f.std() == 0:
        return False, "constant"
    if not cfg.enabled:
        return True, "ok"
    if meta.get("saturated"):
        return False, "saturated"
    z = (latent - latent.mean()) / sd
    spiky = any(s in family for s in cfg.spiky_families) or meta.get("kind") == "spiky"
    if not spiky and np.abs(z).max() > cfg.max_abs_z:
        return False, "spike_dominated"
    if not spiky and np.mean(np.diff(latent) == 0) > cfg.max_flat_frac:
        return False, "stuck"
    if family in cfg.noise_exempt:
        return True, "ok"
    pred = max(_ar_r2(z), _ar_r2(z, quad=True))
    if pred < cfg.min_predictability and rng.random() > cfg.p_keep_noise:
        return False, "noise_like"
    return True, "ok"

"""Sampling context shared by every generator family.

A *context* fixes the things a real dataset would fix before its dynamics are
known: the sampling frequency, the calendar seasonal periods that come with it,
and the series length.  Making periods frequency-aware is what lets one generator produce
minutely, hourly, daily, ... data with the right seasonal lags, which is
research question 7 in the study plan.  (KernelSynth and CauKer use one fixed
bank that mixes the periods of every frequency - 24, 168, 7, 365, ... steps -
so a single series can combine an hourly and a yearly cycle that no real
calendar would put together, and never sees non-integer periods.)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Calendar seasonal periods (in steps) that real data at each frequency tends to
# carry.  Non-integer periods (30.44, 52.18, 365.25) are deliberate: real
# calendars are not integer-periodic and models must cope with that.
FREQ_PERIODS: dict[str, list[float]] = {
    "S": [60.0, 3600.0],
    "min": [60.0, 1440.0],
    "5min": [12.0, 288.0, 2016.0],
    "10min": [6.0, 144.0, 1008.0],
    "15min": [4.0, 96.0, 672.0],
    "30min": [2.0, 48.0, 336.0],
    "H": [24.0, 168.0, 8766.0],
    "D": [7.0, 30.44, 365.25],
    "W": [4.35, 13.04, 52.18],
    "M": [3.0, 6.0, 12.0],
    "Q": [2.0, 4.0],
    "Y": [],
    "none": [],  # physical / unitless time axis: periods drawn at random
}

# Default mix roughly follows the frequency make-up of public TSFM corpora
# (Chronos / GIFT-Eval pretraining sets are dominated by H, D, sub-hourly, M).
DEFAULT_FREQ_WEIGHTS: dict[str, float] = {
    "S": 0.02, "min": 0.04, "5min": 0.06, "10min": 0.04, "15min": 0.09,
    "30min": 0.05, "H": 0.20, "D": 0.18, "W": 0.07, "M": 0.09, "Q": 0.04,
    "Y": 0.03, "none": 0.09,
}


@dataclass
class Context:
    length: int
    freq: str
    periods: list[float] = field(default_factory=list)

    def usable_periods(self, max_frac: float = 0.5, min_period: float = 2.0) -> list[float]:
        """Calendar periods that fit at least ``1/max_frac`` times in the series."""
        return [p for p in self.periods if min_period <= p <= max_frac * self.length]

    def sample_period(self, rng: np.random.Generator, jitter: float = 0.02,
                      max_frac: float = 0.5) -> float:
        """A calendar period if one fits, else a log-uniform random one."""
        usable = self.usable_periods(max_frac)
        if usable and rng.random() < 0.8:
            p = float(rng.choice(usable))
            return p * float(np.exp(rng.normal(0.0, jitter)))
        return float(loguniform(rng, 3.0, max(4.0, max_frac * self.length)))


def loguniform(rng: np.random.Generator, lo: float, hi: float, size=None):
    return np.exp(rng.uniform(np.log(lo), np.log(hi), size=size))


def weighted_choice(rng: np.random.Generator, weights: dict[str, float]) -> str:
    keys = [k for k, w in weights.items() if w > 0]
    p = np.array([weights[k] for k in keys], dtype=float)
    return str(keys[rng.choice(len(keys), p=p / p.sum())])


def sample_context(rng: np.random.Generator, length, freq_weights=None) -> Context:
    """``length`` is an int or an inclusive ``(lo, hi)`` range sampled log-uniformly."""
    if isinstance(length, (tuple, list)):
        lo, hi = length
        n = int(round(loguniform(rng, lo, hi)))
    else:
        n = int(length)
    freq = weighted_choice(rng, freq_weights or DEFAULT_FREQ_WEIGHTS)
    return Context(length=n, freq=freq, periods=list(FREQ_PERIODS[freq]))


def standardize(x: np.ndarray, axis=-1) -> np.ndarray:
    mu = np.nanmean(x, axis=axis, keepdims=True)
    sd = np.nanstd(x, axis=axis, keepdims=True)
    return (x - mu) / np.where(sd > 1e-12, sd, 1.0)

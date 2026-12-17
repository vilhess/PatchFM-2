"""Continuous-time nonlinear dynamical systems (ODE / SDE), integrated in batches.

SymTime's S2 data are *static* symbolic maps of an excitation signal; they carry
no dynamics of their own.  This family adds genuine state-space dynamics:
oscillators, relaxation/spiking systems, chaotic flows, predator-prey and
seasonally forced epidemics.  Parameters are drawn around their oscillatory /
chaotic regimes, the observation is a random coordinate or a random linear
read-out, and integration step and sub-sampling stride are randomised so the
number of cycles per window varies over two orders of magnitude.

All systems of one type in a batch are integrated together with RK4 plus an
optional Euler-Maruyama diffusion term (SDE variant).
"""
from __future__ import annotations

import numpy as np

from .context import Context, loguniform


def _lorenz(s, p, t):
    x, y, z = s[:, 0], s[:, 1], s[:, 2]
    return np.stack([p[:, 0] * (y - x), x * (p[:, 1] - z) - y, x * y - p[:, 2] * z], 1)


def _rossler(s, p, t):
    x, y, z = s[:, 0], s[:, 1], s[:, 2]
    return np.stack([-y - z, x + p[:, 0] * y, p[:, 1] + z * (x - p[:, 2])], 1)


def _duffing(s, p, t):   # forced Duffing: x'' + d x' + a x + b x^3 = g cos(w t)
    x, v = s[:, 0], s[:, 1]
    return np.stack([v, -p[:, 0] * v - p[:, 1] * x - p[:, 2] * x**3 + p[:, 3] * np.cos(p[:, 4] * t)], 1)


def _vdp(s, p, t):       # (forced) Van der Pol
    x, v = s[:, 0], s[:, 1]
    return np.stack([v, p[:, 0] * (1 - x**2) * v - x + p[:, 1] * np.cos(p[:, 2] * t)], 1)


def _fhn(s, p, t):       # FitzHugh-Nagumo spiking
    v, w = s[:, 0], s[:, 1]
    return np.stack([v - v**3 / 3 - w + p[:, 0], p[:, 1] * (v + p[:, 2] - p[:, 3] * w)], 1)


def _lotka(s, p, t):     # predator-prey in log coordinates (always positive after exp)
    u, v = s[:, 0], s[:, 1]
    return np.stack([p[:, 0] - p[:, 1] * np.exp(v), -p[:, 2] + p[:, 3] * np.exp(u)], 1)


def _sir(s, p, t):       # seasonally forced SIRS; observe incidence
    S, I = s[:, 0], s[:, 1]
    beta = p[:, 0] * (1 + p[:, 1] * np.cos(2 * np.pi * t / p[:, 2]))
    inc = beta * S * I
    return np.stack([-inc + p[:, 4] * (1 - S - I), inc - p[:, 3] * I], 1)


def _pendulum(s, p, t):  # damped driven pendulum (chaotic for some forcing)
    th, w = s[:, 0], s[:, 1]
    return np.stack([w, -p[:, 0] * w - np.sin(th) + p[:, 1] * np.cos(p[:, 2] * t)], 1)


SYSTEMS = {
    #            rhs        dim  param sampler                                              init scale, dt range
    "lorenz":   (_lorenz, 3, lambda r, n: np.c_[r.uniform(8, 12, n), r.uniform(22, 45, n), r.uniform(2, 3.2, n)], 10.0, (0.004, 0.02)),
    "rossler":  (_rossler, 3, lambda r, n: np.c_[r.uniform(0.1, 0.3, n), r.uniform(0.1, 0.4, n), r.uniform(4, 12, n)], 3.0, (0.02, 0.12)),
    "duffing":  (_duffing, 2, lambda r, n: np.c_[r.uniform(0.1, 0.4, n), r.uniform(-1, 1, n), r.uniform(0.5, 1.5, n), r.uniform(0.2, 0.6, n), r.uniform(0.8, 1.4, n)], 1.0, (0.02, 0.15)),
    "vdp":      (_vdp, 2, lambda r, n: np.c_[loguniform(r, 0.2, 6, n), r.uniform(0, 1.2, n) * (r.random(n) < 0.5), r.uniform(0.5, 2, n)], 1.0, (0.02, 0.12)),
    "fhn":      (_fhn, 2, lambda r, n: np.c_[r.uniform(0.3, 0.6, n), r.uniform(0.02, 0.12, n), r.uniform(0.6, 0.9, n), r.uniform(0.5, 1.0, n)], 1.0, (0.05, 0.4)),
    "lotka":    (_lotka, 2, lambda r, n: np.c_[r.uniform(0.5, 1.5, n), r.uniform(0.5, 1.5, n), r.uniform(0.5, 1.5, n), r.uniform(0.5, 1.5, n)], 0.5, (0.02, 0.15)),
    "sir":      (_sir, 2, lambda r, n: np.c_[r.uniform(0.3, 1.2, n), r.uniform(0.0, 0.4, n), r.uniform(30, 120, n), r.uniform(0.1, 0.25, n), r.uniform(0.002, 0.02, n)], 0.0, (0.2, 1.5)),
    "pendulum": (_pendulum, 2, lambda r, n: np.c_[r.uniform(0.1, 0.5, n), r.uniform(0.5, 1.6, n), r.uniform(0.5, 0.9, n)], 1.0, (0.03, 0.15)),
}
SYSTEM_WEIGHTS = {"lorenz": 0.15, "rossler": 0.12, "duffing": 0.13, "vdp": 0.14, "fhn": 0.10,
                  "lotka": 0.12, "sir": 0.12, "pendulum": 0.12}


def _rk4(f, s, p, t, dt):
    k1 = f(s, p, t)
    k2 = f(s + 0.5 * dt[:, None] * k1, p, t + 0.5 * dt)
    k3 = f(s + 0.5 * dt[:, None] * k2, p, t + 0.5 * dt)
    k4 = f(s + dt[:, None] * k3, p, t + dt)
    return s + dt[:, None] / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def sample_ode_batch(ctxs: list[Context], rng: np.random.Generator, system: str | None = None,
                     p_sde: float = 0.4):
    """Integrate len(ctxs) systems of the same type (common length)."""
    B, n = len(ctxs), ctxs[0].length
    if system is None:
        keys = list(SYSTEM_WEIGHTS)
        w = np.array([SYSTEM_WEIGHTS[k] for k in keys])
        system = keys[rng.choice(len(keys), p=w / w.sum())]
    f, d, psamp, init_scale, (dt_lo, dt_hi) = SYSTEMS[system]
    p = psamp(rng, B)
    dt = loguniform(rng, dt_lo, dt_hi, B)
    stride = rng.choice([1, 1, 2, 3, 5, 8], size=B)    # sub-sampling: more or fewer cycles
    max_stride = int(stride.max())
    if system == "sir":
        s = np.c_[rng.uniform(0.3, 0.9, B), rng.uniform(1e-3, 0.05, B)]
    else:
        s = rng.normal(0, 1, (B, d)) * max(init_scale, 0.5) * 0.3 + (1.0 if system == "lorenz" else 0.0)
    sde = rng.random(B) < p_sde
    diff = np.where(sde, loguniform(rng, 0.01, 0.3, B), 0.0)[:, None] * max(init_scale, 0.3)
    if system == "sir":
        diff *= 0.02
    t = np.zeros(B)
    burn = int(rng.integers(200, 1000))
    steps = burn + n * max_stride
    out = np.zeros((B, steps, d))
    for k in range(steps):
        s = _rk4(f, s, p, t, dt)
        s = s + diff * np.sqrt(dt)[:, None] * rng.standard_normal((B, d))
        if system == "sir":
            s = np.clip(s, 1e-6, 1.0)
        s = np.where(np.isfinite(s), s, 0.0)
        s = np.clip(s, -1e6, 1e6)
        t = t + dt
        out[:, k] = s
    res = []
    for b in range(B):
        traj = out[b, burn::stride[b]][:n]
        if system == "lotka":
            traj = np.exp(np.clip(traj, -30, 30))
        if system == "sir":
            beta = p[b, 0] * (1 + p[b, 1] * np.cos(2 * np.pi * (np.arange(len(traj)) * dt[b] * stride[b]) / p[b, 2]))
            y = beta * traj[:, 0] * traj[:, 1]           # incidence
            read = "incidence"
        elif rng.random() < 0.7:
            c = int(rng.integers(d)); y = traj[:, c]; read = f"x{c}"
            if system == "pendulum" and c == 0 and rng.random() < 0.6:
                y = np.sin(y); read = "sin(theta)"   # bounded angle read-out
        else:
            wv = rng.normal(0, 1, d); y = traj @ wv; read = "projection"
        if len(y) < n:   # extremely rare: pad by reflection
            y = np.pad(y, (0, n - len(y)), mode="reflect")
        res.append((y, {"system": system, "dt": round(float(dt[b]), 4), "stride": int(stride[b]),
                        "sde": bool(sde[b]), "readout": read,
                        "params": [round(float(v), 4) for v in p[b]]}))
    return res

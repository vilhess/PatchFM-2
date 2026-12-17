"""Fast Gaussian-process priors with random kernel composition.

KernelSynth / CauKer draw from a dense GP: an O(n^3) Cholesky (CauKer needs a
GPU for it).  Here every *leaf* kernel is sampled exactly in O(n log n):

* stationary kernels (RBF, RQ, Matern) by circulant embedding
  (Dietrich & Newsam, 1997);
* the periodic ExpSineSquared kernel by its exact Fourier expansion
  (Jacobi-Anger: weights are exponentially scaled Bessel functions), which also
  handles non-integer calendar periods such as 365.25;
* linear / constant / white kernels in closed form.

Kernel *sums* are sampled as sums of independent leaf samples (exact).  Kernel
*products* are sampled as element-wise products of independent leaf samples.
That matches the product kernel's covariance exactly but not its Gaussianity;
the resulting heavier-tailed, amplitude-modulated paths (e.g. periodic x
linear = growing seasonality, white x RBF = heteroscedastic noise) are wanted
here, not a defect.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ive

from .context import Context, loguniform

LEAF_WEIGHTS = {
    "periodic": 0.34, "rbf": 0.14, "rq": 0.10, "matern": 0.16,
    "linear": 0.12, "const": 0.05, "white": 0.09,
}


# ----------------------------------------------------------------------------- leaves
def circulant_sample(kfun, n: int, rng: np.random.Generator) -> np.ndarray:
    """Exact sample of a stationary GP on the grid 0..n-1 (negative eigenvalues clipped)."""
    m = 2 * n
    tau = np.arange(n + 1, dtype=float)
    r = kfun(tau)
    c = np.concatenate([r, r[-2:0:-1]])
    lam = np.clip(np.fft.fft(c).real, 0.0, None)
    z = rng.standard_normal(m) + 1j * rng.standard_normal(m)
    y = np.fft.fft(np.sqrt(lam / m) * z)
    return y.real[:n]


def periodic_sample(period: float, ell: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Exact sample of the ExpSineSquared GP via its Fourier/Bessel expansion."""
    kmax = int(max(1, min(80, period // 2)))
    z = 1.0 / ell**2
    k = np.arange(kmax + 1)
    q = ive(k, z)
    q[1:] *= 2.0
    keep = int(np.searchsorted(np.cumsum(q) / q.sum(), 1 - 1e-4)) + 1  # drop negligible harmonics
    k, q = k[:keep], q[:keep]
    kmax = keep - 1
    q = q / q.sum()  # truncation renormalisation, keeps unit variance
    t = np.arange(n)[:, None]
    ang = 2.0 * np.pi * t * k[None, :] / period
    a = rng.standard_normal(kmax + 1) * np.sqrt(q)
    b = rng.standard_normal(kmax + 1) * np.sqrt(q)
    b[0] = 0.0
    return np.cos(ang) @ a + np.sin(ang) @ b


def _matern(nu: float, ell: float):
    def f(r):
        s = r / ell
        if nu == 0.5:
            return np.exp(-s)
        if nu == 1.5:
            return (1 + np.sqrt(3) * s) * np.exp(-np.sqrt(3) * s)
        return (1 + np.sqrt(5) * s + 5 * s**2 / 3) * np.exp(-np.sqrt(5) * s)
    return f


def sample_leaf(ctx: Context, rng: np.random.Generator, kind: str | None = None):
    n = ctx.length
    if kind is None:
        keys = list(LEAF_WEIGHTS)
        p = np.array([LEAF_WEIGHTS[k] for k in keys])
        kind = keys[rng.choice(len(keys), p=p / p.sum())]
    if kind == "periodic":
        period = ctx.sample_period(rng)
        ell = float(loguniform(rng, 0.4, 3.0))
        return ("periodic", {"period": round(period, 3), "ell": round(ell, 3)})
    if kind == "rbf":
        return ("rbf", {"ell": round(float(loguniform(rng, 1.5, n)), 3)})
    if kind == "rq":
        return ("rq", {"ell": round(float(loguniform(rng, 1.5, n)), 3),
                       "alpha": round(float(loguniform(rng, 0.1, 10.0)), 3)})
    if kind == "matern":
        return ("matern", {"nu": float(rng.choice([0.5, 1.5, 2.5])),
                           "ell": round(float(loguniform(rng, 2.0, n)), 3)})
    if kind == "linear":
        return ("linear", {"sigma0": float(rng.choice([0.0, 0.5, 1.0, 3.0]))})
    if kind == "const":
        return ("const", {})
    return ("white", {"level": round(float(loguniform(rng, 0.05, 1.0)), 3)})


def draw_leaf(leaf, n: int, rng: np.random.Generator) -> np.ndarray:
    kind, p = leaf
    if kind == "periodic":
        return periodic_sample(p["period"], p["ell"], n, rng)
    if kind == "rbf":
        ell = p["ell"]
        return circulant_sample(lambda r: np.exp(-0.5 * (r / ell) ** 2), n, rng)
    if kind == "rq":
        ell, a = p["ell"], p["alpha"]
        return circulant_sample(lambda r: (1 + r**2 / (2 * a * ell**2)) ** (-a), n, rng)
    if kind == "matern":
        return circulant_sample(_matern(p["nu"], p["ell"]), n, rng)
    if kind == "linear":
        x = np.linspace(0.0, 1.0, n)
        return rng.standard_normal() * x + p["sigma0"] * rng.standard_normal()
    if kind == "const":
        return np.full(n, rng.standard_normal())
    return np.sqrt(p["level"]) * rng.standard_normal(n)


# ----------------------------------------------------------------------------- trees
def sample_kernel_tree(ctx: Context, rng: np.random.Generator, max_kernels: int = 5,
                       p_product: float = 0.4, require_temporal: bool = True):
    """Random kernel expression, built like KernelSynth: ((k1 op k2) op k3) ..."""
    k = int(rng.integers(1, max_kernels + 1))
    leaves = [sample_leaf(ctx, rng) for _ in range(k)]
    if require_temporal and all(l[0] in ("white", "const", "linear") for l in leaves):
        leaves[0] = sample_leaf(ctx, rng, kind=str(rng.choice(["periodic", "rbf", "matern"])))
    tree = leaves[0]
    for leaf in leaves[1:]:
        tree = ("*" if rng.random() < p_product else "+", tree, leaf)
    return tree


def draw_tree(tree, n: int, rng: np.random.Generator) -> np.ndarray:
    if tree[0] in ("+", "*"):
        a, b = draw_tree(tree[1], n, rng), draw_tree(tree[2], n, rng)
        return a + b if tree[0] == "+" else a * b
    return draw_leaf(tree, n, rng)


def tree_str(tree) -> str:
    if tree[0] in ("+", "*"):
        return f"({tree_str(tree[1])} {tree[0]} {tree_str(tree[2])})"
    kind, p = tree
    args = ",".join(f"{k}={v}" for k, v in p.items())
    return f"{kind}({args})"


def sample_gp(ctx: Context, rng: np.random.Generator, max_kernels: int = 5):
    tree = sample_kernel_tree(ctx, rng, max_kernels)
    return draw_tree(tree, ctx.length, rng), tree_str(tree)


# ----------------------------------------------------------------------------- family
def gp_family(ctx: Context, rng: np.random.Generator):
    """KernelSynth-style series, but frequency-aware and O(n log n)."""
    x, desc = sample_gp(ctx, rng)
    return x, {"kernel": desc}

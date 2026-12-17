"""Reference generators for Step 1 (reproduce existing methods) and as a
mixture component.

* ``kernelsynth``      - faithful port of Chronos' KernelSynth (sklearn kernel bank,
                          dense GP sample, O(n^3)).
* ``cauker``           - faithful CPU port of CauKer (ICLR 2026): GP roots drawn from
                          the same bank + random mean, propagated through an
                          *instantaneous* random DAG with pointwise activations.
                          The original needs CuPy for the dense GP; this uses NumPy.
* ``cauker_fast``      - the same CauKer structure on top of the O(n log n) GP
                          sampler; this is the variant used inside the mixture.
"""
from __future__ import annotations

import functools

import numpy as np

from .context import Context
from .gp import sample_gp


def _bank():
    from sklearn.gaussian_process.kernels import (RBF, ConstantKernel, DotProduct,
                                                  ExpSineSquared, RationalQuadratic,
                                                  WhiteKernel)
    periods = [24, 48, 96, 168, 336, 672, 7, 14, 30, 60, 365, 730, 4, 26, 52, 4, 6, 12, 4, 40, 10]

    def bank(n):
        return ([ExpSineSquared(periodicity=p / n) for p in periods] +
                [DotProduct(sigma_0=0.0), DotProduct(sigma_0=1.0), DotProduct(sigma_0=10.0),
                 RBF(0.1), RBF(1.0), RBF(10.0), RationalQuadratic(alpha=0.1),
                 RationalQuadratic(alpha=1.0), RationalQuadratic(alpha=10.0),
                 WhiteKernel(0.1), WhiteKernel(1.0), ConstantKernel()])
    return bank


def _dense_gp(kernel, n, rng, mean=None):
    X = np.linspace(0, 1, n)[:, None]
    K = kernel(X)
    mean = np.zeros(n) if mean is None else mean
    try:
        Lc = np.linalg.cholesky(K + 1e-8 * np.eye(n) * max(1.0, np.trace(K) / n))
        return mean + Lc @ rng.standard_normal(n)
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(K)
        return mean + V @ (np.sqrt(np.clip(w, 0, None)) * rng.standard_normal(n))


def _combine(rng, kernels):
    return functools.reduce(lambda a, b: a + b if rng.random() < 0.5 else a * b, kernels)


def kernelsynth(ctx: Context, rng: np.random.Generator, max_kernels: int = 5):
    bank = _bank()(ctx.length)
    ks = [bank[i] for i in rng.integers(0, len(bank), rng.integers(1, max_kernels + 1))]
    return _dense_gp(_combine(rng, ks), ctx.length, rng), {}


def _cauker_mean(rng, x):
    def zero(x): return np.zeros_like(x)
    def lin(x): return rng.uniform(-1, 1) * x + rng.uniform(-1, 1)
    def expo(x): return rng.uniform(0.5, 1.5) * np.exp(rng.uniform(0.5, 1.5) * x)
    def anom(x):
        m = np.zeros_like(x)
        for _ in range(rng.integers(1, 6)):
            m[rng.integers(0, len(x))] += rng.uniform(-5, 5)
        return m
    fs = [zero, lin, expo, anom]
    a, b = fs[rng.integers(4)](x), fs[rng.integers(4)](x)
    return a + b if rng.random() < 0.5 else a * b


def _cauker_act(rng, x):
    f = rng.choice(["linear", "relu", "sigmoid", "sin", "mod", "leakyrelu"])
    if f == "linear":
        return rng.uniform(0.5, 2) * x + rng.uniform(-1, 1)
    if f == "relu":
        return np.maximum(0, x)
    if f == "sigmoid":
        return 1 / (1 + np.exp(-np.clip(x, -50, 50)))
    if f == "sin":
        return np.sin(x)
    if f == "mod":
        return np.mod(x, rng.uniform(1, 5))
    al = rng.uniform(0.01, 0.3)
    return np.where(x > 0, x, al * x)


def _cauker_system(ctx, rng, root_sampler, num_nodes=18, max_parents=6, n_obs=4):
    n = ctx.length
    order = rng.permutation(num_nodes)
    parents = {}
    for i in range(num_nodes):
        k = rng.integers(0, min(i, max_parents) + 1)
        parents[order[i]] = list(rng.choice(order[:i], size=k, replace=False)) if k else []
    data = {}
    x = np.linspace(0, 1, n)
    for node in order:
        ps = parents[node]
        if not ps:
            data[node] = root_sampler(rng) + _cauker_mean(rng, x)
        else:
            comb = np.stack([data[p] for p in ps], 1) @ rng.standard_normal(len(ps)) + rng.standard_normal()
            data[node] = _cauker_act(rng, comb)
    chosen = rng.choice(num_nodes, size=n_obs, replace=False)
    return [(data[c], {"n_parents": len(parents[c])}) for c in chosen]


def cauker(ctx: Context, rng: np.random.Generator, **kw):
    bank = _bank()(ctx.length)
    def root(r):
        ks = [bank[i] for i in r.integers(0, len(bank), r.integers(1, 8))]
        return _dense_gp(_combine(r, ks), ctx.length, r)
    return _cauker_system(ctx, rng, root, **kw)


def cauker_fast(ctx: Context, rng: np.random.Generator, num_nodes=None, n_obs=1):
    num_nodes = num_nodes or int(rng.integers(4, 12))
    return _cauker_system(ctx, rng, lambda r: sample_gp(ctx, r, max_kernels=5)[0],
                          num_nodes=num_nodes, max_parents=4, n_obs=n_obs)

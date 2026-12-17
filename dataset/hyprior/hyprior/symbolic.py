"""Symbolic series: random expression trees driving either a static map of an
excitation (SymTime / S2Generator style) or a symbolic nonlinear
autoregression (NAR) where the expression is a function of the series' own
past.  Every series is returned with its expression string, so the pairs can
also feed SymTime-style series<->symbol contrastive pre-training.

Batching: a batch shares one tree *structure* but every member gets its own
constants, excitation, persistence and noise, so B series cost one tree
evaluation per step.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from .context import Context, loguniform, standardize
from .gp import periodic_sample, sample_gp

UNARY = {
    "sin": np.sin, "cos": np.cos, "tanh": np.tanh, "abs": np.abs,
    "sqrt": lambda x: np.sqrt(np.abs(x)), "gauss": lambda x: np.exp(-x * x),
    "sq": lambda x: x * x, "log1p": lambda x: np.log1p(np.abs(x)), "atan": np.arctan,
    "inv": lambda x: 1.0 / (1.0 + x * x),
}
UNARY_W = {"sin": 0.16, "cos": 0.08, "tanh": 0.14, "abs": 0.08, "sqrt": 0.07, "gauss": 0.1,
           "sq": 0.12, "log1p": 0.08, "atan": 0.07, "inv": 0.1}
BINARY = {"+": np.add, "-": np.subtract, "*": np.multiply,
          "/": lambda a, b: a / (1.0 + np.abs(b))}
BINARY_W = {"+": 0.38, "-": 0.17, "*": 0.3, "/": 0.15}


def _wchoice(rng, w):
    k = list(w); p = np.array([w[i] for i in k]); return k[rng.choice(len(k), p=p / p.sum())]


class Expr:
    """Random expression tree over named variables; constants are per batch member."""

    def __init__(self, rng, variables: list[str], max_depth: int = 4, p_leaf: float = 0.3):
        self.n_const = 0
        self.vars = variables
        self.tree = self._gen(rng, max_depth, p_leaf, top=True)

    def _const(self):
        self.n_const += 1
        return ("c", self.n_const - 1)

    def _gen(self, rng, depth, p_leaf, top=False):
        if depth == 0 or (not top and rng.random() < p_leaf):
            if rng.random() < 0.8:   # affine leaf: c * var
                return ("*", self._const(), ("v", str(rng.choice(self.vars))))
            return self._const()
        if rng.random() < 0.35:
            return (_wchoice(rng, UNARY_W), self._gen(rng, depth - 1, p_leaf))
        return (_wchoice(rng, BINARY_W), self._gen(rng, depth - 1, p_leaf),
                self._gen(rng, depth - 1, p_leaf))

    def compile(self):
        def comp(node):
            op = node[0]
            if op == "v":
                name = node[1]; return lambda env, C: env[name]
            if op == "c":
                i = node[1]; return lambda env, C: C[i]
            if op in UNARY:
                f, a = UNARY[op], comp(node[1]); return lambda env, C: f(a(env, C))
            f, a, b = BINARY[op], comp(node[1]), comp(node[2])
            return lambda env, C: f(a(env, C), b(env, C))
        return comp(self.tree)

    def to_str(self, consts=None) -> str:
        def s(node):
            op = node[0]
            if op == "v":
                return node[1]
            if op == "c":
                return f"{consts[node[1]]:.3g}" if consts is not None else f"c{node[1]}"
            if op in UNARY:
                return f"{op}({s(node[1])})"
            return f"({s(node[1])} {op} {s(node[2])})"
        return s(self.tree)

    def uses(self, prefix: str) -> bool:
        return prefix in self.to_str()


def excitation(ctx: Context, rng: np.random.Generator, n: int) -> tuple[np.ndarray, str]:
    """Input signal, following S2Generator's excitation menu."""
    kind = _wchoice(rng, {"gp": 0.3, "arma": 0.25, "season": 0.15, "amfm": 0.2, "mixture": 0.1})
    if kind == "gp":
        x, _ = sample_gp(Context(n, ctx.freq, ctx.periods), rng, max_kernels=3)
    elif kind == "arma":
        p, q = int(rng.integers(1, 4)), int(rng.integers(0, 4))
        roots = rng.uniform(1.05, 3.0, p) * rng.choice([-1, 1], p)
        ar = np.poly(1 / roots)[1:] * -1
        ma = rng.normal(0, 0.5, q)
        e = rng.standard_normal(n + 100)
        x = lfilter(np.r_[1.0, ma], np.r_[1.0, -ar], e)[100:]
    elif kind == "season":
        x = periodic_sample(ctx.sample_period(rng), float(loguniform(rng, 0.5, 2.0)), n, rng)
    elif kind == "amfm":   # intrinsic-mode-function-like components
        t = np.arange(n)
        x = np.zeros(n)
        for _ in range(int(rng.integers(1, 4))):
            f0 = 1.0 / ctx.sample_period(rng)
            fm = rng.normal(0, 0.2) * f0
            am = 1 + rng.uniform(0, 0.8) * np.sin(2 * np.pi * t / loguniform(rng, n / 8, 2 * n) + rng.uniform(0, 6))
            x += rng.uniform(0.3, 1) * am * np.sin(2 * np.pi * (f0 * t + fm * t**2 / (2 * n)) + rng.uniform(0, 6))
    else:                  # iid Gaussian-mixture draws (S2 "mixed distribution")
        k = int(rng.integers(2, 5))
        mu, sd = rng.normal(0, 2, k), loguniform(rng, 0.1, 1, k)
        c = rng.integers(0, k, n)
        x = rng.normal(mu[c], sd[c])
    return standardize(x), kind


def sample_symbolic_batch(ctxs: list[Context], rng: np.random.Generator, p_nar: float = 0.6):
    B, n = len(ctxs), ctxs[0].length
    nar = rng.random() < p_nar
    if nar:
        k = int(rng.integers(3, 25))
        variables = ["y1", "y1", "y2", f"y{k}", "u", "u1"]
        expr = Expr(rng, variables, max_depth=int(rng.integers(2, 5)))
    else:
        k = int(rng.integers(1, 25))
        variables = ["u", "u", f"u{k}", "s"]
        expr = Expr(rng, variables, max_depth=int(rng.integers(2, 5)))
    f = expr.compile()
    C = [rng.normal(0, 1, B) * rng.choice([0.5, 1.0, 2.0]) for _ in range(expr.n_const)]
    exc = [excitation(ctxs[b], rng, n + 64) for b in range(B)]
    U = np.stack([e[0] for e in exc])               # (B, n+64)
    if nar:
        burn = 64
        rho = np.where(rng.random(B) < 0.3, 0.0, 1 - loguniform(rng, 0.01, 1.0, B))
        cap = loguniform(rng, 1.0, 5.0, B)
        sig = loguniform(rng, 0.01, 0.5, B)
        y = np.zeros((B, n + burn))
        Z = rng.standard_normal((B, n + burn))
        zero = np.zeros(B)
        for t in range(n + burn):
            env = {"y1": y[:, t - 1] if t >= 1 else zero, "y2": y[:, t - 2] if t >= 2 else zero,
                   f"y{k}": y[:, t - k] if t >= k else zero,
                   "u": U[:, t], "u1": U[:, t - 1] if t >= 1 else zero}
            val = np.nan_to_num(f(env, C), nan=0.0, posinf=cap.max(), neginf=-cap.max())
            y[:, t] = rho * env["y1"] + (1 - rho) * cap * np.tanh(val / cap) + sig * Z[:, t]
        Y = y[:, burn:]
        form = f"y_t = rho*y1 + (1-rho)*cap*tanh(f/cap) + noise, f = "
    else:
        env = {"u": U[:, 64:], f"u{k}": U[:, 64 - k:64 - k + n],
               "s": np.broadcast_to(np.linspace(-1, 1, n), (B, n))}
        Cb = [c[:, None] for c in C]
        Y = np.broadcast_to(f(env, Cb), (B, n)).astype(float)
        Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)
        form = "y_t = f(...)"
    out = []
    for b in range(B):
        consts = [c[b] for c in C]
        out.append((Y[b].copy(), {"mode": "nar" if nar else "static",
                                  "expression": form + expr.to_str(consts),
                                  "excitation": exc[b][1]}))
    return out

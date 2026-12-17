"""Batched temporal structural causal models (the core family).

Each sampled system is a set of K latent processes on a random *temporal*
causal graph.  For node i at time t (Step 2 of the study plan):

    u_i,t = gain(r_t) * sum_{j,l} W^(l)_ij x_j,t-l         lagged parents, l = 1..L
            + D_i * drv_i,t                                exogenous GP / seasonal / event driver
            + bias_i(r_t) + shift_i,t                      regime bias, interventions
    m_i,t = a_i u_i,t + beta_i [g_i(k_i u_i,t + b_i) - g_i(b_i)] / k_i     mechanism
            + Phi_i x_i,t-s                                stochastic seasonality (seasonal AR)
            + sigma_i,t eps_i,t                            heavy-tailed, heteroscedastic noise
    x_t   = leak * x_t-1 + (1 - leak) * (I - A0)^-1 m_t     per-node time constant,
                                                           instantaneous (contemporaneous) edges

Only one or a few nodes are observed; the rest stay latent.  What makes the
observed series temporally rich, rather than "an arbitrary nonlinear transform"
(the weakness of CauKer's instantaneous DAG, where every node is a pointwise
function of its parents at the same time step), is that every edge carries a
lag, so causes act through time and through feedback loops.

Stability: the linearised system is a VAR(L) whose companion spectral radius is
set exactly to a sampled persistence rho by scaling lag-l weights by alpha^l
(this scales every companion eigenvalue by alpha).  A soft clip is the last
line of defence; the quality filter rejects anything that hit it.

All B systems in a batch are simulated together; the time loop is the only
Python loop, so cost is ~T small batched mat-vecs.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .context import Context, loguniform, standardize
from .gp import periodic_sample, sample_gp

MECHANISMS = ["linear", "tanh", "sin", "threshold", "expar", "sigmoid", "softplus",
              "bump", "relu"]


@dataclass
class SCMConfig:
    min_nodes: int = 2
    max_nodes: int = 8
    max_lag: int = 8
    topology_weights: dict = field(default_factory=lambda: {
        "chain": 0.15, "fork": 0.15, "collider": 0.12, "erdos": 0.28,
        "scalefree": 0.15, "feedback": 0.15})
    mechanism_weights: dict = field(default_factory=lambda: {
        "linear": 0.18, "tanh": 0.15, "sin": 0.07, "threshold": 0.15, "expar": 0.09,
        "sigmoid": 0.07, "softplus": 0.10, "bump": 0.06, "relu": 0.13})
    noise_weights: dict = field(default_factory=lambda: {
        "gauss": 0.40, "student": 0.30, "laplace": 0.15, "skew": 0.10, "uniform": 0.05})
    hetero_weights: dict = field(default_factory=lambda: {
        "const": 0.50, "garch": 0.20, "state": 0.15, "latent": 0.15})
    rho_one_minus: tuple = (0.002, 0.6)   # persistence: rho = 1 - logU(lo, hi)
    p_self_loop: float = 0.85
    p_no_leak: float = 0.35
    leak_one_minus: tuple = (0.01, 0.7)
    p_instantaneous: float = 0.3
    p_driver_root: float = 0.6
    p_driver_other: float = 0.2
    p_seasonal_ar: float = 0.3
    p_regimes: float = 0.4
    max_regimes: int = 3
    p_intervention: float = 0.3
    burn_in: int = 200
    n_obs_max: int = 2
    # ablation switches
    use_drivers: bool = True
    use_regimes: bool = True
    use_interventions: bool = True
    use_hetero: bool = True
    use_nonlinear: bool = True
    use_instantaneous: bool = True
    use_seasonal_ar: bool = True


# ----------------------------------------------------------------------------- mechanisms
def _g(code: int, v: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    name = MECHANISMS[code]
    if name == "linear":
        return v
    if name == "tanh":
        return np.tanh(v)
    if name == "sin":
        return np.sin(v)
    if name == "threshold":           # SETAR: slope 1 above 0, kappa below
        return np.where(v > 0, v, kappa * v)
    if name == "expar":               # exponential AR (Haggan & Ozaki)
        return v * np.exp(-v * v)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(v, -50, 50)))
    if name == "softplus":
        return np.logaddexp(0.0, v)
    if name == "bump":
        return np.exp(-v * v)
    return np.maximum(v, 0.0)          # relu


# slope as |v| -> inf on the dominant side: what can make the map expansive
_GROWTH = {"linear": 1.0, "tanh": 0.0, "sin": 0.0, "threshold": 1.0, "expar": 0.0,
           "sigmoid": 0.0, "softplus": 1.0, "bump": 0.0, "relu": 1.0}


def _pick(rng, weights: dict, size):
    keys = list(weights)
    p = np.array([weights[k] for k in keys], float)
    return np.array(keys, dtype=object)[rng.choice(len(keys), size=size, p=p / p.sum())]


# ----------------------------------------------------------------------------- graphs
def _summary_graph(rng, K: int, topo: str):
    """Boolean S[i, j] = j causes i (j != i).  Nodes are in causal order 0..K-1;
    edges j -> i with j > i only appear in 'feedback' and are lagged-only."""
    S = np.zeros((K, K), bool)
    if topo == "chain":
        for i in range(1, K):
            S[i, i - 1] = True
    elif topo == "fork":
        S[1:, 0] = True
        for i in range(2, K):
            for j in range(1, i):
                S[i, j] |= rng.random() < 0.15
    elif topo == "collider":
        S[K - 1, :K - 1] = True
        for i in range(1, K - 1):
            for j in range(i):
                S[i, j] |= rng.random() < 0.15
    elif topo == "scalefree":
        deg = np.ones(K)
        for i in range(1, K):
            m = min(i, int(rng.integers(1, 3)))
            par = rng.choice(i, size=m, replace=False, p=deg[:i] / deg[:i].sum())
            S[i, par] = True
            deg[par] += 1
    else:  # erdos / feedback
        p = rng.uniform(0.2, 0.6)
        for i in range(1, K):
            for j in range(i):
                S[i, j] = rng.random() < p
        if topo == "feedback":
            for i in range(K - 1):
                for j in range(i + 1, K):
                    S[i, j] = rng.random() < p / 2
    return S


def _ancestors_count(S: np.ndarray) -> np.ndarray:
    K = len(S)
    R = S.copy()
    for _ in range(K):
        R = R | ((R.astype(int) @ R.astype(int)) > 0)
    np.fill_diagonal(R, False)
    return R.sum(1)


# ----------------------------------------------------------------------------- drivers
def _driver(ctx: Context, rng, n: int) -> tuple[np.ndarray, str]:
    kind = str(rng.choice(["gp", "season", "trend", "events", "calendar"],
                          p=[0.35, 0.25, 0.15, 0.15, 0.10]))
    if kind == "gp":
        x, _ = sample_gp(Context(n, ctx.freq, ctx.periods), rng, max_kernels=3)
    elif kind == "season":
        x = periodic_sample(ctx.sample_period(rng), float(loguniform(rng, 0.5, 2.5)), n, rng)
    elif kind == "trend":
        k = int(rng.integers(1, 5))
        knots = np.sort(rng.choice(np.arange(1, n - 1), size=k, replace=False))
        slopes = rng.normal(0, 1, k + 1)
        seg = np.searchsorted(knots, np.arange(n))
        x = np.cumsum(slopes[seg])
    elif kind == "events":              # promotions / holidays / outages
        x = np.zeros(n)
        for _ in range(int(rng.integers(1, 1 + max(1, n // 150)))):
            t0 = int(rng.integers(0, n))
            d = int(loguniform(rng, 1, max(2, n / 20)))
            x[t0:t0 + d] += rng.choice([-1, 1]) * rng.uniform(0.5, 2)
    else:                               # fixed weekday/hour-of-day profile
        p = max(2, int(round(ctx.sample_period(rng, jitter=0.0))))
        prof = rng.normal(0, 1, p)
        x = np.tile(prof, n // p + 1)[:n]
    return standardize(x), kind


# ----------------------------------------------------------------------------- noise
def _noise(rng, kind: str, n: int) -> np.ndarray:
    if kind == "student":
        df = rng.uniform(2.2, 8.0)
        return rng.standard_t(df, n) * np.sqrt((df - 2) / df)
    if kind == "laplace":
        return rng.laplace(0, 1 / np.sqrt(2), n)
    if kind == "skew":
        k = rng.uniform(1.0, 4.0)
        z = rng.gamma(k, 1.0, n)
        return rng.choice([-1, 1]) * (z - k) / np.sqrt(k)
    if kind == "uniform":
        return rng.uniform(-np.sqrt(3), np.sqrt(3), n)
    return rng.standard_normal(n)


# ----------------------------------------------------------------------------- sampler
def _companion_radius(Wl: np.ndarray, slope: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Wl: (B, L, K, K) lag blocks; returns spectral radius of the linearised VAR(L)."""
    B, L, K, _ = Wl.shape
    A = M[:, None] @ (slope[:, None, :, None] * Wl)          # (B, L, K, K)
    C = np.zeros((B, L * K, L * K))
    C[:, :K, :] = A.transpose(0, 2, 1, 3).reshape(B, K, L * K)
    if L > 1:
        C[:, K:, :-K] = np.eye((L - 1) * K)
    return np.abs(np.linalg.eigvals(C)).max(-1)


def sample_scm_batch(ctxs: list[Context], rng: np.random.Generator,
                     cfg: SCMConfig | None = None):
    """Simulate len(ctxs) systems of common length; return list of (series, meta).

    Each system yields 1..cfg.n_obs_max observed nodes, so the output can hold
    more series than systems.  Siblings share ``meta['system']`` (index within the
    batch) - keep them in the same split if you hold data out.
    """
    cfg = cfg or SCMConfig()
    B, T = len(ctxs), ctxs[0].length
    Ks = rng.integers(cfg.min_nodes, cfg.max_nodes + 1, size=B)
    K = int(Ks.max())
    L = int(cfg.max_lag)
    Ls = rng.integers(1, L + 1, size=B)                       # per-system max lag
    burn = cfg.burn_in
    TT = T + burn

    W = np.zeros((B, L, K, K))
    A0 = np.zeros((B, K, K))
    active = np.arange(K)[None, :] < Ks[:, None]
    topos = _pick(rng, cfg.topology_weights, B)
    mech = np.zeros((B, K), int)
    a = np.zeros((B, K)); beta = np.zeros((B, K))
    kin = np.ones((B, K)); bnl = np.zeros((B, K)); kappa = np.zeros((B, K))
    n_anc = np.zeros((B, K))
    mech_names = _pick(rng, cfg.mechanism_weights if cfg.use_nonlinear else {"linear": 1}, (B, K))

    for b in range(B):
        k_b, l_b = Ks[b], Ls[b]
        S = _summary_graph(rng, k_b, topos[b])
        n_anc[b, :k_b] = _ancestors_count(S)
        for i in range(k_b):
            if rng.random() < cfg.p_self_loop:
                S_self = True
            else:
                S_self = False
            parents = list(np.flatnonzero(S[i])) + ([i] if S_self else [])
            for j in parents:
                nl = int(rng.integers(1, min(3, l_b) + 1))
                lags = rng.choice(np.arange(1, l_b + 1), size=nl, replace=False)
                for lag in lags:
                    w = rng.normal(0, 1) * 0.7 ** (lag - 1)
                    if j == i and lag == lags.min():
                        w = abs(w) * (1 if rng.random() < 0.8 else -1)
                    W[b, lag - 1, i, j] = w
                if (cfg.use_instantaneous and j < i and rng.random() < cfg.p_instantaneous):
                    A0[b, i, j] = rng.normal(0, 0.5)
            name = mech_names[b, i]
            mech[b, i] = MECHANISMS.index(name)
            u = rng.random()
            if name == "linear" or u < 0.2:
                a[b, i], beta[b, i] = 1.0, 0.0
            elif u < 0.55:
                a[b, i], beta[b, i] = 0.0, 1.0
            else:
                a[b, i] = rng.uniform(0.2, 0.8); beta[b, i] = 1 - a[b, i]
            kin[b, i] = loguniform(rng, 0.3, 3.0)
            bnl[b, i] = rng.normal(0, 0.7)
            kappa[b, i] = rng.uniform(-0.6, 0.6)
        if not S[k_b - 1].any() and W[b, :, k_b - 1].sum() == 0:
            W[b, 0, k_b - 1, k_b - 1] = 0.5

    M = np.linalg.inv(np.eye(K)[None] - A0)

    # effective slope of each mechanism for the stability calculation
    eps = 1e-4
    slope = np.zeros((B, K))
    for code in np.unique(mech):
        m = mech == code
        loc = (_g(code, bnl + eps, kappa) - _g(code, bnl - eps, kappa)) / (2 * eps)  # g'(b)
        s_loc = a + beta * loc
        s_grow = a + beta * _GROWTH[MECHANISMS[code]]
        s_eff = np.where(np.abs(s_loc) >= np.abs(s_grow), s_loc, s_grow)
        slope = np.where(m, s_eff, slope)
    slope = np.where(np.abs(slope) < 0.05, 0.05 * np.sign(slope + 1e-12), slope)

    # seasonal AR
    s_lag = np.ones(B, int)
    Phi = np.zeros((B, K))
    for b in range(B):
        if cfg.use_seasonal_ar and rng.random() < cfg.p_seasonal_ar:
            per = ctxs[b].usable_periods(max_frac=0.25)
            per = [p for p in per if p <= 2000]
            if per:
                s_lag[b] = int(round(float(rng.choice(per))))
                nodes = rng.random(Ks[b]) < 0.5
                nodes[rng.integers(Ks[b])] = True
                Phi[b, :Ks[b]] = nodes * rng.uniform(0.3, 0.85, Ks[b])
    burn = max(burn, int(3 * s_lag.max()))
    TT = T + burn

    # per-node time constants: x_t = leak * x_{t-1} + (1 - leak) * mechanism.  A convex
    # mix of x_{t-1} and a stable map stays stable and gives every latent node its own
    # time scale (fast nodes: leak = 0, slow nodes: leak -> 1).
    leak = np.where(rng.random((B, K)) < cfg.p_no_leak, 0.0,
                    1.0 - loguniform(rng, *cfg.leak_one_minus, size=(B, K))) * active
    rho = 1.0 - loguniform(rng, *cfg.rho_one_minus, size=B)
    rho_short = np.clip(rho - Phi.max(1), 0.05, None)
    r0 = _companion_radius(W, slope, M)
    alpha = np.clip(rho_short / np.maximum(r0, 1e-6), 0.1, 4.0)
    W = W * alpha[:, None, None, None] ** np.arange(1, L + 1)[None, :, None, None]
    Wflat = W[:, ::-1].transpose(0, 2, 1, 3).reshape(B, K, L * K)   # oldest lag first

    # noise
    noise_kind = _pick(rng, cfg.noise_weights, (B, K))
    hetero = _pick(rng, cfg.hetero_weights if cfg.use_hetero else {"const": 1}, (B, K))
    Z = np.zeros((B, TT, K))
    for b in range(B):
        for i in range(Ks[b]):
            Z[b, :, i] = _noise(rng, noise_kind[b, i], TT)
    sigma = loguniform(rng, 0.1, 1.0, size=(B, K))
    het_code = np.zeros((B, K), int)
    for c, name in enumerate(["const", "garch", "state", "latent"]):
        het_code[hetero == name] = c
    g_a = rng.uniform(0.03, 0.2, (B, K)); g_b = rng.uniform(0.6, 0.95, (B, K))
    g_b = np.minimum(g_b, 0.98 - g_a); g_w = 1 - g_a - g_b
    st_k = loguniform(rng, 0.2, 3.0, size=(B, K))
    vol_node = rng.integers(0, np.maximum(Ks, 1)[:, None], size=(B, K))
    vol_eta = rng.uniform(0.5, 1.5, (B, K))

    # drivers
    drv = np.zeros((B, TT, K)); Dg = np.zeros((B, K))
    drv_kinds: list[list[str]] = [[] for _ in range(B)]
    if cfg.use_drivers:
        for b in range(B):
            for i in range(Ks[b]):
                p = cfg.p_driver_root if n_anc[b, i] == 0 else cfg.p_driver_other
                if rng.random() < p:
                    drv[b, :, i], kind = _driver(ctxs[b], rng, TT)
                    Dg[b, i] = loguniform(rng, 0.2, 2.0) * rng.choice([-1, 1])
                    drv_kinds[b].append(kind)

    # regimes (sticky Markov chain)
    regime = np.zeros((B, TT), int)
    n_reg = np.ones(B, int)
    R = cfg.max_regimes
    gain = np.ones((B, R)); rbias = np.zeros((B, R, K)); rscale = np.ones((B, R))
    if cfg.use_regimes:
        for b in range(B):
            if rng.random() < cfg.p_regimes:
                n_reg[b] = int(rng.integers(2, R + 1))
                stay = 1 - loguniform(rng, 1 / T, 0.05)
                t, r = 0, 0
                while t < TT:
                    d = int(rng.geometric(1 - stay))
                    regime[b, t:t + d] = r
                    t += d
                    r = int((r + rng.integers(1, n_reg[b])) % n_reg[b])
                gain[b, 1:] = rng.uniform(0.3, 1.0, R - 1)
                rbias[b, 1:] = rng.normal(0, 1.0, (R - 1, K))
                rscale[b, 1:] = loguniform(rng, 0.4, 2.5, R - 1)

    # interventions (soft shifts, hard clamps, persistent level changes)
    shift = None; clamp = None
    n_int = np.zeros(B, int)
    if cfg.use_interventions:
        for b in range(B):
            if rng.random() < cfg.p_intervention:
                if shift is None:
                    shift = np.zeros((B, TT, K)); clamp = np.full((B, TT, K), np.nan)
                n_int[b] = int(rng.integers(1, 4))
                for _ in range(n_int[b]):
                    i = int(rng.integers(Ks[b])); t0 = burn + int(rng.integers(0, T))
                    kind = rng.choice(["soft", "hard", "level"], p=[0.5, 0.2, 0.3])
                    if kind == "level":
                        shift[b, t0:, i] += rng.normal(0, 1.5)
                    else:
                        d = int(loguniform(rng, 1, max(2, T / 4)))
                        if kind == "soft":
                            shift[b, t0:t0 + d, i] += rng.normal(0, 2.0)
                        else:
                            clamp[b, t0:t0 + d, i] = rng.normal(0, 1.0)

    # ------------------------------------------------------------------ simulate
    # everything that does not depend on the state is precomputed outside the loop
    base = Dg[:, None, :] * drv + np.take_along_axis(rbias, regime[:, :, None], 1)
    if shift is not None:
        base += shift
    gainT = np.take_along_axis(gain, regime, 1)                       # (B, TT)
    E = sigma[:, None, :] * np.take_along_axis(rscale, regime, 1)[:, :, None] * Z
    E *= active[:, None, :]
    leak1 = 1.0 - leak
    use_M = bool(np.abs(A0).sum() > 0)
    has_het = (het_code > 0).any()
    has_garch = (het_code == 1).any()
    H = np.zeros((B, TT + L, K))          # L zero rows of initial history
    h2 = np.ones((B, K))
    ar = np.arange(B)
    C_clip = 1e3
    codes = [int(c) for c in np.unique(mech)]
    g_at_b = {c: _g(c, bnl, kappa) for c in codes}
    masks = {c: mech == c for c in codes}
    has_seas = bool(Phi.any())
    for t in range(TT):
        tt = t + L
        lag = H[:, tt - L:tt, :].reshape(B, L * K, 1)
        u = (Wflat @ lag)[:, :, 0] * gainT[:, t, None] + base[:, t]
        v = kin * u + bnl
        if len(codes) == 1:
            c = codes[0]
            gv = _g(c, v, kappa) - g_at_b[c]
        else:
            gv = np.zeros_like(u)
            for c in codes:
                np.copyto(gv, _g(c, v, kappa) - g_at_b[c], where=masks[c])
        m = a * u + beta * gv / kin
        prev = H[:, tt - 1, :]
        if has_seas:
            m += Phi * H[ar, tt - s_lag, :]
        e = E[:, t, :]
        if has_het:
            sc = np.ones((B, K))
            if has_garch:
                np.copyto(sc, np.sqrt(h2), where=het_code == 1)
            np.copyto(sc, (1 + st_k * np.abs(prev)) / (1 + st_k), where=het_code == 2)
            np.copyto(sc, np.exp(vol_eta * np.tanh(np.take_along_axis(prev, vol_node, 1))),
                      where=het_code == 3)
            e = e * sc
        m += e
        if use_M:
            m = (M @ m[:, :, None])[:, :, 0]
        x = leak * prev + leak1 * m
        x = C_clip * np.tanh(x / C_clip)
        if clamp is not None:
            cv = clamp[:, t, :]
            x = np.where(np.isnan(cv), x, cv)
        H[:, tt, :] = x
        if has_garch:
            h2 = g_w + g_a * (Z[:, t, :] ** 2) * h2 + g_b * h2

    H = H[:, L + burn:, :]
    out = []
    for b in range(B):
        k_b = Ks[b]
        w = 1.0 + n_anc[b, :k_b]
        n_obs = int(rng.integers(1, min(cfg.n_obs_max, k_b) + 1))
        obs = rng.choice(k_b, size=n_obs, replace=False, p=w / w.sum())
        for i in obs:
            meta = {
                "_ctx": b, "system": b, "topology": str(topos[b]), "n_nodes": int(k_b), "max_lag": int(Ls[b]),
                "observed_node": int(i), "n_ancestors": int(n_anc[b, i]),
                "mechanism": str(MECHANISMS[mech[b, i]]), "noise": str(noise_kind[b, i]),
                "hetero": str(hetero[b, i]), "rho": round(float(rho[b]), 4),
                "seasonal_lag": int(s_lag[b]) if Phi[b].any() else 0,
                "n_regimes": int(n_reg[b]), "n_interventions": int(n_int[b]),
                "drivers": drv_kinds[b], "saturated": bool(np.abs(H[b, :, i]).max() > 0.9 * C_clip),
            }
            out.append((H[b, :, i].copy(), meta))
    return out

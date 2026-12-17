"""HybridGenerator: the mixture prior, scheduling, quality control, observation.

Design rules
------------
* One *chunk* = one family, one length, one RNG stream derived from
  ``SeedSequence([seed, family_index, chunk_index])``.  The dataset is therefore
  bit-reproducible and independent of the number of worker processes.
* Family proportions are allocated exactly (not sampled), so ablations differ
  only in what they switch off.
* Every family returns *latent* series; quality control runs on the latent
  series, then the shared observation model and light augmentations run.
"""
from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

from . import baselines, dynamics, primitives, symbolic
from .context import DEFAULT_FREQ_WEIGHTS, Context, sample_context, standardize, weighted_choice
from .gp import gp_family
from .observation import ObservationConfig, observe
from .quality import QualityConfig, check
from .scm import SCMConfig, sample_scm_batch

DEFAULT_FAMILY_WEIGHTS = {
    "temporal_scm": 0.32,   # lagged causal graphs + latent nodes + GP drivers   (core)
    "gp": 0.12,             # KernelSynth-like, frequency-aware, fast
    "cauker_static": 0.06,  # CauKer-style instantaneous DAG over GP roots
    "ode": 0.10,            # continuous nonlinear dynamics (ODE / SDE)
    "symbolic": 0.08,       # SymTime-style symbolic maps and symbolic NAR
    "primitive": 0.20,      # trend x season, OU, ARIMA, GARCH, fGn, steps / spikes
    "intermittent": 0.04,   # sparse count demand
    "mixup": 0.08,          # convex mixes of the above (TSMixup on synthetic data)
}
CHUNK = {"temporal_scm": 64, "ode": 64, "symbolic": 16}   # batch sizes for batched families


@dataclass
class AugmentConfig:
    p_flip_y: float = 0.10
    p_flip_time: float = 0.0       # TempoPFN uses time flips; off by default (arrow of time)
    p_smooth: float = 0.05
    mixup_k: tuple = (2, 3)


@dataclass
class GeneratorConfig:
    length: int | tuple = 1024
    family_weights: dict = field(default_factory=lambda: dict(DEFAULT_FAMILY_WEIGHTS))
    freq_weights: dict = field(default_factory=lambda: dict(DEFAULT_FREQ_WEIGHTS))
    chunk_size: int = 64
    scm: SCMConfig = field(default_factory=SCMConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    max_attempts: int = 20

    @classmethod
    def from_dict(cls, d: dict) -> "GeneratorConfig":
        cfg = cls()
        sub = {"scm": SCMConfig, "observation": ObservationConfig,
               "quality": QualityConfig, "augment": AugmentConfig}
        for k, v in d.items():
            if k in sub:
                base = dataclasses.asdict(getattr(cfg, k))
                base.update(v)
                for kk, vv in base.items():   # JSON lists -> tuples where the default is a tuple
                    if isinstance(getattr(getattr(cfg, k), kk), tuple):
                        base[kk] = tuple(vv)
                setattr(cfg, k, sub[k](**base))
            elif k == "family_weights":
                # replace_family_weights=True: only the listed families; otherwise update the defaults
                cfg.family_weights = dict(v) if d.get("replace_family_weights") else {**DEFAULT_FAMILY_WEIGHTS, **v}
            elif k == "length":
                cfg.length = tuple(v) if isinstance(v, list) else v
            elif k != "replace_family_weights":
                setattr(cfg, k, v)
        return cfg

    @classmethod
    def from_json(cls, path: str) -> "GeneratorConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


# ----------------------------------------------------------------------------- families
def _latent_batch(family: str, ctxs: list[Context], rng, cfg: GeneratorConfig):
    """Return a list of (latent_series, meta) for one family."""
    if family == "temporal_scm":
        return sample_scm_batch(ctxs, rng, cfg.scm)
    if family == "ode":
        return dynamics.sample_ode_batch(ctxs, rng)
    if family == "symbolic":
        return symbolic.sample_symbolic_batch(ctxs, rng)
    out = []
    for c in ctxs:
        if family == "gp":
            out.append(gp_family(c, rng))
        elif family == "cauker_static":
            out.extend(baselines.cauker_fast(c, rng))
        elif family == "intermittent":
            out.append(primitives.intermittent(c, rng))
        elif family == "primitive":
            name = weighted_choice(rng, {k: w for k, (_, w) in primitives.PRIMITIVES.items()})
            x, meta = primitives.PRIMITIVES[name][0](c, rng)
            out.append((x, {"primitive": name, **meta}))
        elif family == "kernelsynth":       # faithful baseline, not in the default mix
            out.append(baselines.kernelsynth(c, rng))
        elif family == "cauker":            # faithful baseline, not in the default mix
            out.extend(baselines.cauker(c, rng, n_obs=1))
        else:
            raise ValueError(f"unknown family {family}")
    return out


class HybridGenerator:
    def __init__(self, config: GeneratorConfig | None = None, seed: int = 0):
        self.cfg = config or GeneratorConfig()
        self.seed = int(seed)
        self.stats: dict[str, int] = {}

    # ------------------------------------------------------------------ planning
    def plan(self, n: int) -> list[tuple[str, int, int]]:
        """Deterministic list of (family, chunk_index, count) summing to n."""
        w = {k: v for k, v in self.cfg.family_weights.items() if v > 0}
        tot = sum(w.values())
        raw = {k: n * v / tot for k, v in w.items()}
        counts = {k: int(math.floor(r)) for k, r in raw.items()}
        for k in sorted(raw, key=lambda k: raw[k] - counts[k], reverse=True)[: n - sum(counts.values())]:
            counts[k] += 1
        chunks = []
        for fam, c in counts.items():
            cs = self.cfg.chunk_size
            for j in range(math.ceil(c / cs)):
                chunks.append((fam, j, min(cs, c - j * cs)))
        order = np.random.default_rng(np.random.SeedSequence([self.seed, 999])).permutation(len(chunks))
        return [chunks[i] for i in order]

    # ------------------------------------------------------------------ one chunk
    def _rng(self, family: str, j: int) -> np.random.Generator:
        fi = sorted(DEFAULT_FAMILY_WEIGHTS.keys() | {"kernelsynth", "cauker"}).index(family)
        return np.random.default_rng(np.random.SeedSequence([self.seed, fi, j]))

    def _contexts(self, rng, m: int, length: int) -> list[Context]:
        return [sample_context(rng, length, self.cfg.freq_weights) for _ in range(m)]

    def _accepted_latents(self, family: str, count: int, rng, length: int):
        """Draw latent series of one family until ``count`` pass quality control."""
        cfg = self.cfg
        got: list[tuple[np.ndarray, dict, Context]] = []
        for _ in range(cfg.max_attempts):
            need = count - len(got)
            if need <= 0:
                break
            bs = max(4, min(CHUNK.get(family, need), need + 4)) if family in CHUNK else need
            ctxs = self._contexts(rng, bs, length)
            batch = _latent_batch(family, ctxs, rng, cfg)
            for k, (x, meta) in enumerate(batch):
                ci = meta.pop("_ctx", k if len(batch) == len(ctxs) else 0)
                ctx = ctxs[ci]
                ok, why = check(x, x, family, meta, rng, cfg.quality)
                key = f"{family}:{why}"
                self.stats[key] = self.stats.get(key, 0) + 1
                if ok:
                    got.append((np.asarray(x, float), meta, ctx))
        return got[:count]

    def generate_chunk(self, family: str, j: int, count: int) -> list[dict]:
        rng = self._rng(family, j)
        length = sample_context(rng, self.cfg.length).length   # one length per chunk
        if family == "mixup":
            return self._mixup_chunk(rng, count, length)
        recs = []
        for x, meta, ctx in self._accepted_latents(family, count, rng, length):
            recs.append(self._finish(x, meta, ctx, family, rng))
        return recs

    def _mixup_chunk(self, rng, count, length):
        """Convex mixes of standardised latents drawn from a per-chunk pool."""
        pool_w = {k: v for k, v in self.cfg.family_weights.items() if k != "mixup" and v > 0}
        if not pool_w:   # mixup-only config: mix the default families
            pool_w = {k: v for k, v in DEFAULT_FAMILY_WEIGHTS.items() if k != "mixup"}
        lo, hi = self.cfg.augment.mixup_k
        tot = sum(pool_w.values())
        pool = {f: self._accepted_latents(f, math.ceil(count * hi * w / tot) + 1, rng, length)
                for f, w in pool_w.items()}
        pool = {f: p for f, p in pool.items() if p}
        fams, w = list(pool), np.array([pool_w[f] for f in pool])
        recs = []
        for _ in range(count):
            k = int(rng.integers(lo, hi + 1))
            picks = [fams[i] for i in rng.choice(len(fams), size=k, p=w / w.sum())]
            parts = [pool[f][rng.integers(len(pool[f]))] for f in picks]
            lam = rng.dirichlet(np.full(k, rng.uniform(0.5, 2.0)))
            x = sum(l * standardize(p[0]) for l, p in zip(lam, parts))
            meta = {"components": picks, "weights": [round(float(v), 3) for v in lam]}
            recs.append(self._finish(x, meta, parts[0][2], "mixup", rng))
        return recs

    def _finish(self, x, meta, ctx: Context, family, rng) -> dict:
        y, ops = observe(x, ctx, rng, self.cfg.observation, family)
        a = self.cfg.augment
        if rng.random() < a.p_smooth:
            w = int(rng.integers(2, 8)); y = np.convolve(y, np.ones(w) / w, mode="same"); ops.append("smooth")
        signed = family != "intermittent" and not ({"poisson", "exp", "softplus"} & set(ops))
        if signed and rng.random() < a.p_flip_y:
            y = -y; ops.append("flip_y")
        if rng.random() < a.p_flip_time:
            y = y[::-1]; ops.append("flip_time")
        return {"target": np.ascontiguousarray(y, dtype=np.float32), "family": family,
                "freq": ctx.freq, "meta": meta, "obs_ops": ops}

    # ------------------------------------------------------------------ public API
    def iter_chunks(self, n: int, n_jobs: int = 1) -> Iterator[list[dict]]:
        plan = self.plan(n)
        if n_jobs == 1:
            for fam, j, c in plan:
                yield self.generate_chunk(fam, j, c)
        else:
            from joblib import Parallel, delayed
            par = Parallel(n_jobs=n_jobs, return_as="generator")
            yield from par(delayed(_run_chunk)(self.cfg, self.seed, fam, j, c) for fam, j, c in plan)

    def generate(self, n: int, n_jobs: int = 1) -> list[dict]:
        out: list[dict] = []
        for recs in self.iter_chunks(n, n_jobs):
            out.extend(recs)
        return out


def _run_chunk(cfg, seed, fam, j, c):
    return HybridGenerator(cfg, seed).generate_chunk(fam, j, c)

"""Command line:  python -m hyprior generate --n 100000 --out data/ --jobs 8"""
from __future__ import annotations

import argparse
import json
import os
import time

from .generator import GeneratorConfig, HybridGenerator
from .io import write


def _parse_weights(s: str) -> dict:
    return {k: float(v) for k, v in (kv.split("=") for kv in s.split(","))}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hyprior")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="generate a synthetic corpus")
    g.add_argument("--n", type=int, required=True)
    g.add_argument("--out", required=True, help="output directory")
    g.add_argument("--format", choices=["npz", "arrow"], default="npz")
    g.add_argument("--shard-size", type=int, default=100_000)
    g.add_argument("--length", type=int, default=None)
    g.add_argument("--length-range", type=int, nargs=2, default=None)
    g.add_argument("--families", type=str, default=None,
                   help="override weights, e.g. temporal_scm=1,gp=0.5 (others set to 0)")
    g.add_argument("--config", type=str, default=None, help="JSON config file")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args(argv)

    cfg = GeneratorConfig.from_json(a.config) if a.config else GeneratorConfig()
    if a.length:
        cfg.length = a.length
    if a.length_range:
        cfg.length = tuple(a.length_range)
    if a.families:
        cfg.family_weights = _parse_weights(a.families)
    os.makedirs(a.out, exist_ok=True)
    gen = HybridGenerator(cfg, seed=a.seed)
    buf, shard, done, t0 = [], 0, 0, time.time()
    ext = ".arrow" if a.format == "arrow" else ".npz"
    for recs in gen.iter_chunks(a.n, n_jobs=a.jobs):
        buf.extend(recs)
        done += len(recs)
        while len(buf) >= a.shard_size:
            write(buf[:a.shard_size], os.path.join(a.out, f"shard_{shard:05d}{ext}"))
            buf, shard = buf[a.shard_size:], shard + 1
        print(f"\r{done}/{a.n} series  {done / (time.time() - t0):.0f}/s", end="", flush=True)
    if buf:
        write(buf, os.path.join(a.out, f"shard_{shard:05d}{ext}"))
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump({"seed": a.seed, "n": a.n, "config": cfg.to_dict()}, f, indent=1, default=str)
    print(f"\nwrote {done} series to {a.out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

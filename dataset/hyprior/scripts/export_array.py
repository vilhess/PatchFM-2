"""Generate N univariate series and save only the values as one (N, length) float32 array.

    python scripts/export_array.py --n 10000 --out data/hyprior_10k.npy
    python scripts/export_array.py --n 10000 --out data/hyprior_10k.npz --jobs 8 --shuffle --no-nan

``.npy`` -> ``np.load(path)`` gives the array directly; ``.npz`` -> ``np.load(path)["X"]``.
No family / freq / meta is saved.
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from hyprior import GeneratorConfig, HybridGenerator

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, required=True, help="number of series N")
ap.add_argument("--out", required=True, help="output file, .npy or .npz")
ap.add_argument("--length", type=int, default=1024)
ap.add_argument("--config", type=str, default=None, help="JSON config file (length is overridden)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--jobs", type=int, default=1)
ap.add_argument("--shuffle", action="store_true", help="shuffle rows (generation is ordered by family)")
ap.add_argument("--no-nan", action="store_true", help="disable the NaN missing-value blocks")
a = ap.parse_args()

cfg = GeneratorConfig.from_json(a.config) if a.config else GeneratorConfig()
cfg.length = a.length                       # fixed length so every row has the same shape
if a.no_nan:
    cfg.observation.p_missing = 0.0

X = np.empty((a.n, a.length), dtype=np.float32)
i, t0 = 0, time.time()
for recs in HybridGenerator(cfg, seed=a.seed).iter_chunks(a.n, n_jobs=a.jobs):
    for r in recs:
        X[i] = r["target"]
        i += 1
    print(f"\r{i}/{a.n} series  {i / (time.time() - t0):.0f}/s", end="", flush=True)
assert i == a.n, (i, a.n)
if a.shuffle:
    X = X[np.random.default_rng(a.seed).permutation(a.n)]

os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
if a.out.endswith(".npz"):
    np.savez_compressed(a.out, X=X)
else:
    out = a.out if a.out.endswith(".npy") else a.out + ".npy"
    np.save(out, X)
    a.out = out
print(f"\nsaved {X.shape} {X.dtype} to {a.out}  (NaN rows: {int(np.isnan(X).any(1).sum())})")

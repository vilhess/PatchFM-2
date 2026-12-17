"""Plot randomly chosen rows of an array saved by export_array.py.

    python scripts/plot_array.py data/hyprior_10k.npz --k 16 --out out/samples.png
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("path", help=".npy or .npz (key X) file")
ap.add_argument("--k", type=int, default=16, help="number of series to plot")
ap.add_argument("--cols", type=int, default=4)
ap.add_argument("--seed", type=int, default=None, help="omit for a different draw each run")
ap.add_argument("--out", default="out/samples.png")
a = ap.parse_args()

X = np.load(a.path)
X = X["X"] if a.path.endswith(".npz") else X
idx = np.sort(np.random.default_rng(a.seed).choice(len(X), size=min(a.k, len(X)), replace=False))
rows = int(np.ceil(len(idx) / a.cols))
fig, axes = plt.subplots(rows, a.cols, figsize=(3.2 * a.cols, 1.8 * rows), squeeze=False)
for ax, i in zip(axes.flat, idx):
    ax.plot(X[i], lw=0.7, color="#2b5d8a")
    ax.set_title(f"#{i}", fontsize=8)
    ax.set_xticks([]); ax.tick_params(labelsize=6)
for ax in axes.flat[len(idx):]:
    ax.axis("off")
fig.suptitle(f"{a.path}  {X.shape}", fontsize=9)
plt.tight_layout()
plt.savefig(a.out, dpi=110)
print("saved", a.out, "indices:", idx.tolist())

"""Plot a grid of samples per family: python scripts/gallery.py --out gallery.png"""
import argparse, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hyprior import HybridGenerator, GeneratorConfig

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="gallery.png")
ap.add_argument("--per", type=int, default=6)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--length", type=int, default=512)
ap.add_argument("--families", default="temporal_scm,gp,cauker_static,ode,symbolic,primitive,intermittent,mixup")
a = ap.parse_args()
fams = a.families.split(",")
fig, axes = plt.subplots(len(fams), a.per, figsize=(2.6 * a.per, 1.5 * len(fams)))
for r, fam in enumerate(fams):
    cfg = GeneratorConfig(length=a.length, family_weights={fam: 1.0})
    recs = HybridGenerator(cfg, seed=a.seed + 101 * r).generate(a.per)
    for c, rec in enumerate(recs):
        ax = axes[r, c]
        ax.plot(rec["target"], lw=0.7, color="#2b5d8a")
        m = rec["meta"]
        tag = m.get("topology") or m.get("system") or m.get("primitive") or m.get("mode") or ""
        ax.set_title(f"{rec['freq']} {tag}"[:28], fontsize=7)
        ax.set_xticks([]); ax.tick_params(labelsize=5)
    axes[r, 0].set_ylabel(fam, fontsize=8)
plt.tight_layout()
plt.savefig(a.out, dpi=110)
print("saved", a.out)

"""Step-1 style benchmark: throughput, diversity / redundancy, and synthetic-vs-real fit.

    python scripts/benchmark.py --real-dir /path/to/csvs --out out/bench

Real data are optional and used only for *diagnostics* (feature-space MMD,
precision / recall / coverage); keep the datasets you later evaluate zero-shot
on out of this folder so the generator is never tuned on them.
Supported real files: ETT-style wide CSVs (date column + numeric columns) and
M4-style CSVs (one series per row, first column an id).
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd

from hyprior import GeneratorConfig, HybridGenerator
from hyprior.features import FEATURES, compute_many
from hyprior.metrics import compare, diversity, scaler, shape_redundancy

HERE = os.path.dirname(__file__)


def load_real(real_dir, L, per_file=150, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for f in sorted(glob.glob(os.path.join(real_dir, "*.csv"))):
        name = os.path.splitext(os.path.basename(f))[0]
        df = pd.read_csv(f)
        series = []
        if df.columns[0].lower() in ("date", "timestamp"):          # wide ETT-style
            vals = df.drop(columns=df.columns[0]).to_numpy(float).T
            for v in vals:
                for _ in range(per_file // len(vals) + 1):
                    t0 = rng.integers(0, len(v) - L)
                    series.append(v[t0:t0 + L])
        else:                                                         # M4-style rows
            rows = df.drop(columns=df.columns[0]).to_numpy(float)
            rng.shuffle(rows)
            for r in rows:
                r = r[np.isfinite(r)]
                if len(r) >= L:
                    series.append(r[-L:])
                if len(series) >= per_file:
                    break
        out[name] = series[:per_file]
    return out


def throughput(cfg_name, n, length, seed=0):
    cfg = GeneratorConfig.from_json(os.path.join(HERE, "..", "configs", f"{cfg_name}.json"))
    cfg.length = length
    g = HybridGenerator(cfg, seed)
    t = time.time()
    recs = g.generate(n)
    return recs, len(recs) / (time.time() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-dir", default=None)
    ap.add_argument("--out", default="out/bench")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--length", type=int, default=512)
    ap.add_argument("--speed-length", type=int, default=1024)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    gens = ["kernelsynth_faithful", "cauker_faithful", "gp_only", "scm_only", "full"]
    fams = ["temporal_scm", "gp", "cauker_static", "ode", "symbolic", "primitive", "intermittent", "mixup"]

    # ---------------------------------------------------------------- throughput
    speed = {}
    for g in gens:
        n = 40 if "faithful" in g else 200
        _, sp = throughput(g, n, a.speed_length)
        speed[g] = sp
        print(f"speed {g:24s} {sp:8.1f} series/s @ L={a.speed_length}")
    for fam in fams:
        cfg = GeneratorConfig(length=a.speed_length, family_weights={fam: 1.0})
        t = time.time(); r = HybridGenerator(cfg, 1).generate(128)
        speed[f"family:{fam}"] = len(r) / (time.time() - t)
        print(f"speed family:{fam:17s} {speed[f'family:{fam}']:8.1f} series/s")

    # ---------------------------------------------------------------- datasets
    data = {}
    for g in gens:
        recs, _ = throughput(g, a.n if "faithful" not in g else min(a.n, 300), a.length, seed=11)
        data[g] = [r["target"] for r in recs]
    real = load_real(a.real_dir, a.length) if a.real_dir else {}
    real_all = [s for v in real.values() for s in v]
    F = {k: compute_many(v) for k, v in data.items()}
    F_real = compute_many(real_all) if real_all else None
    sc = scaler(F_real if F_real is not None else F["full"])

    report = {"speed_series_per_s": speed, "length": a.length, "real_sets": {k: len(v) for k, v in real.items()},
              "generators": {}}
    for g in gens:
        row = {**diversity(F[g], sc), "shape_redundancy": shape_redundancy(data[g])}
        if F_real is not None:
            c = compare(real_all, data[g], F_real=F_real, F_synth=F[g])
            row.update({k: c[k] for k in ("mmd", "precision", "recall", "density", "coverage")})
            row["ks_mean"] = float(np.mean(list(c["ks"].values())))
            row["ks"] = c["ks"]
            row["per_real_set_coverage"] = {
                k: compare(v, data[g], F_synth=F[g])["coverage"] for k, v in real.items()}
        report["generators"][g] = row
    if F_real is not None:
        report["real_reference"] = {**diversity(F_real, sc), "shape_redundancy": shape_redundancy(real_all)}
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)

    # ---------------------------------------------------------------- table
    cols = ["speed", "mean_pairwise_dist", "logdet_cov", "near_duplicate_frac", "shape_redundancy"]
    if F_real is not None:
        cols += ["mmd", "precision", "recall", "coverage", "ks_mean"]
    lines = ["| generator | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    rows = list(gens) + (["real_reference"] if F_real is not None else [])
    for g in rows:
        r = report["generators"].get(g, report.get("real_reference", {}))
        vals = []
        for c in cols:
            v = speed.get(g) if c == "speed" else r.get(c)
            vals.append("-" if v is None else f"{v:.3g}")
        lines.append(f"| {g} | " + " | ".join(vals) + " |")
    table = "\n".join(lines)
    open(os.path.join(a.out, "table.md"), "w").write(table + "\n")
    print(table)

    # ---------------------------------------------------------------- plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = ["acf1", "spec_entropy", "seas_strength", "trend_strength", "lin_pred_r2", "nonlin_gain",
            "kurt_log", "hurst", "arch_acf1"]
    fig, axes = plt.subplots(3, 3, figsize=(12, 9))
    palette = {"kernelsynth_faithful": "#9aa5b1", "cauker_faithful": "#c99a5b", "gp_only": "#6f9fd8",
               "scm_only": "#3f8f6b", "full": "#1f3f7a"}
    for ax, feat in zip(axes.ravel(), show):
        i = FEATURES.index(feat)
        allv = np.concatenate([F[g][:, i] for g in gens] + ([F_real[:, i]] if F_real is not None else []))
        allv = allv[np.isfinite(allv)]
        bins = np.linspace(*np.percentile(allv, [1, 99]), 40)
        if F_real is not None:
            ax.hist(F_real[:, i][np.isfinite(F_real[:, i])], bins=bins, density=True, color="#e5e5e5",
                    label="real (diagnostic)")
        for g in gens:
            v = F[g][:, i]
            ax.hist(v[np.isfinite(v)], bins=bins, density=True, histtype="step", lw=1.4,
                    color=palette[g], label=g)
        ax.set_title(feat, fontsize=10)
        ax.tick_params(labelsize=7)
    axes[0, 0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "features.png"), dpi=110)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

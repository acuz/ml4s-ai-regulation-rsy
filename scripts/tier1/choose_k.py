"""Compute the elbow, the silhouette and the sensitivity at k = 10 / 12 / 15 that justify k = 12 (task B5).

B5. Choice of k: elbow of the k-means inertia, silhouette, and sensitivity at k = 10 / 12 / 15.

Same computation as `python -m tier1.crr elbow` (k = 4..30 step 2, k-means with n_init=3 and random_state=0, silhouette
in cosine on 5,000 units drawn with seed 0), run on the corpus WITHOUT headings and for every embedding model
given. The sensitivity part clusters at k = 10, 12, 15 with the CRR procedure (k-means, seeds 0 1 2, seed s > 0
fitted on 80 % of the units) and reports cluster stability and sizes; no LLM.

The LLM part of the sensitivity (grid groups found at r0 for k = 10 / 12 / 15, Colab runs) is not recomputed:
give the validation summaries of those runs with --r0 k=path (validation_r0_summary.csv) to add them.

    python scripts/tier1/choose_k.py --run data/processed/tier1/rebuild/laws --models mpnet bge e5 \\
        --out results/tier1/k/

Inputs:  <run>/emb_<model>.npy for each --models; optional --r0 validation_r0_summary.csv files
Outputs: <out>/elbow_silhouette.csv, <out>/k_sensitivity.csv, <out>/choose_k.png, <out>/command.json
Seed:    elbow k-means random_state 0, silhouette sample seed 0; sensitivity --seeds (default 0 1 2)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from common import mean_std, out_file, pairwise_ari, write_run_info
from tier1 import crr


def main():
    """Compute the elbow / silhouette curves and the k sensitivity table, write them and the figure."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="folder with emb_<model>.npy (and corpus.csv)")
    ap.add_argument("--models", nargs="+", default=["mpnet"])
    ap.add_argument("--k-range", nargs=3, type=int, default=[4, 30, 2], metavar=("START", "STOP", "STEP"))
    ap.add_argument("--k-sens", nargs="+", type=int, default=[10, 12, 15])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--r0", action="append", default=[], help="k=path/to/validation_r0_summary.csv (optional)")
    ap.add_argument("--out", type=Path, default=Path("results/tier1/k"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ks = list(range(a.k_range[0], a.k_range[1] + 1, a.k_range[2]))

    rows, sens = [], []
    for model in a.models:
        emb = np.load(a.run / f"emb_{model}.npy")
        sub = np.random.default_rng(0).choice(len(emb), min(5000, len(emb)), replace=False)
        for k in ks:
            km = KMeans(k, n_init=3, random_state=0).fit(emb)
            rows.append({"model": model, "k": k, "inertia": km.inertia_,
                         "silhouette": silhouette_score(emb[sub], km.labels_[sub], metric="cosine")})
        for k in a.k_sens:
            labs = [crr.cluster(emb, "kmeans", k, s) for s in a.seeds]
            m, sd, lo, hi = mean_std(pairwise_ari(labs))
            big = mean_std([np.bincount(l).max() / len(l) for l in labs])
            small = mean_std([np.bincount(l).min() / len(l) for l in labs])
            sens.append({"model": model, "k": k, "seeds": len(labs), "cluster_ari_mean": m, "cluster_ari_std": sd,
                         "cluster_ari_min": lo, "cluster_ari_max": hi, "largest_share_mean": big[0],
                         "smallest_share_mean": small[0]})
        print(f"{model}: done", flush=True)
    elb = pd.DataFrame(rows)
    knees = {mo: crr.knee(g.k.tolist(), g.inertia.tolist()) for mo, g in elb.groupby("model")}
    best_sil = {mo: int(g.k[g.silhouette.idxmax()]) for mo, g in elb.groupby("model")}
    elb["elbow_k"] = elb.model.map(knees)
    elb["best_silhouette_k"] = elb.model.map(best_sil)
    sens = pd.DataFrame(sens)
    for spec in a.r0:                                 # optional: r0 groups found, from the Colab LLM runs
        k, path = spec.split("=", 1)
        v = pd.read_csv(path)
        v = v[(v.level.astype(str) == "11") & (v.threshold == crr.MATCH)]
        sens.loc[sens.k == int(k), "r0_groups_found_of_11"] = round(float(v.recall_mean.mean()) * 11, 1)

    a.out.mkdir(parents=True, exist_ok=True)
    elb.round(5).to_csv(out_file(a.out / "elbow_silhouette.csv", a.force), index=False)
    sens.round(4).to_csv(out_file(a.out / "k_sensitivity.csv", a.force), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for model, g in elb.groupby("model"):
        axes[0].plot(g.k, g.inertia / g.inertia.iloc[0], marker="o", ms=3, label=f"{model} (elbow k={knees[model]})")
        axes[1].plot(g.k, g.silhouette, marker="o", ms=3, label=f"{model} (best k={best_sil[model]})")
    axes[0].set(title="k-means inertia (relative to the smallest k), laws without headings", xlabel="k")
    axes[1].set(title="silhouette (cosine, 5,000 units)", xlabel="k")
    for ax in axes:
        ax.axvline(crr.K, color="grey", ls=":", lw=1)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_file(a.out / "choose_k.png", a.force), dpi=150)
    write_run_info(a.out, sys.argv)
    print("elbow:", knees, "| best silhouette:", best_sil)
    print(sens.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

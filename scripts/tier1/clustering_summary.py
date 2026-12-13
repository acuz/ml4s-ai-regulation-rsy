"""Summarise the stability of the saved clusterings over seeds (task B4).

B4. Stability of the clustering, with the spread over seeds (mean, std, min, max).

Same metrics as `python -m tier1.crr evaluate` (stability ARI between seeds, source purity, largest cluster, NMI with the
other embedding models), plus their standard deviation: ARI over all pairs of seeds, purity and largest cluster
over the seeds. Reads saved cluster labels only (no clustering, no LLM).

    python scripts/tier1/clustering_summary.py --out results/tier1/clustering_summary.csv \\
        --run laws_noheadings=data/processed/tier1/rebuild/laws \\
        --run laws_headings=data/processed/m3/laws

Each --run is NAME=<folder with corpus.csv and clusters/<model>_<method>_k<k>/seed*.npy>.
Also writes <out>_pairs.csv (one row per pair of seeds) and a figure <out>.png.

Inputs:  for each --run: <folder>/corpus.csv and <folder>/clusters/*/seed*.npy
Outputs: <out> (default results/tier1/clustering_summary.csv), <out>_pairs.csv, <out>.png, <out>.command.json
Seed:    not random
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from common import mean_std, out_file, purity, write_run_info


def summarise(name: str, run: Path) -> tuple[list[dict], list[dict]]:
    """Return one summary row per clustering configuration of a run, and one row per pair of seeds."""
    units = pd.read_csv(run / "corpus.csv")
    rows, pairs, seed0 = [], [], {}
    for d in sorted((run / "clusters").iterdir()):
        files = sorted(d.glob("seed*.npy"), key=lambda p: int(p.stem[4:]))
        if not files:
            continue
        labs = {int(p.stem[4:]): np.load(p) for p in files}
        model, rest = d.name.split("_", 1)
        method, k = rest.rsplit("_k", 1)
        seed0[(model, method, k)] = labs[min(labs)]
        aris = []
        for (s1, a), (s2, b) in itertools.combinations(labs.items(), 2):
            aris.append(adjusted_rand_score(a, b))
            pairs.append({"run": name, "model": model, "method": method, "k": int(k), "seed_a": s1, "seed_b": s2,
                          "ari": round(aris[-1], 4)})
        pur = [purity(units, l, "source") for l in labs.values()]
        big = [np.bincount(l[l >= 0]).max() / len(l) for l in labs.values()]
        row = {"run": name, "units": len(units), "model": model, "method": method, "k": int(k),
               "seeds": len(labs), "seed_list": " ".join(map(str, labs))}
        for key, xs in [("stability_ari", aris), ("source_purity", pur), ("largest", big)]:
            m, s, lo, hi = mean_std(xs)
            row |= {f"{key}_mean": m, f"{key}_std": s, f"{key}_min": lo, f"{key}_max": hi}
        if "genre" in units and units.genre.nunique() > 1:
            row["genre_purity_mean"] = mean_std([purity(units, l, "genre") for l in labs.values()])[0]
        rows.append(row)
    for r in rows:   # same method and k, other embedding models: do the clusters depend on the model?
        others = [normalized_mutual_info_score(seed0[(r["model"], r["method"], str(r["k"]))], lab)
                  for (mo, me, k), lab in seed0.items() if (me, k) == (r["method"], str(r["k"])) and mo != r["model"]]
        r["nmi_other_models"] = float(np.mean(others)) if others else np.nan
    return rows, pairs


def figure(t: pd.DataFrame, path: Path):
    """Draw the ARI between seeds (mean and std) per method and model, one panel per run, and save it to `path`."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = list(t.run.unique())
    fig, axes = plt.subplots(1, len(runs), figsize=(5.5 * len(runs), 3.8), squeeze=False, sharey=True)
    for ax, run in zip(axes[0], runs):
        g = t[(t.run == run)].copy()
        # one bar group per method and k (a saved run folder can hold several k for the same method)
        g["cfg"] = g.method if g.groupby("method").k.nunique().max() == 1 else g.method + " k" + g.k.astype(str)
        methods, models = list(dict.fromkeys(g.cfg)), list(dict.fromkeys(g.model))
        w = 0.8 / max(len(models), 1)
        for j, mo in enumerate(models):
            s = g[g.model == mo].drop_duplicates("cfg").set_index("cfg").reindex(methods)
            ax.bar(np.arange(len(methods)) + j * w, s.stability_ari_mean, w, yerr=s.stability_ari_std,
                   capsize=3, label=mo)
        ax.set_xticks(np.arange(len(methods)) + w * (len(models) - 1) / 2, methods)
        ax.set_title(f"{run}: ARI between seeds (mean ± std)")
        ax.legend(fontsize=8)
    axes[0][0].set_ylabel("adjusted Rand index")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    """Summarise every --run and write the table, the pairs table and the figure."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="NAME=folder (repeat)")
    ap.add_argument("--out", type=Path, default=Path("results/tier1/clustering_summary.csv"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    rows, pairs = [], []
    for spec in a.run:
        name, path = spec.split("=", 1)
        r, p = summarise(name, Path(path))
        rows += r
        pairs += p
    t = pd.DataFrame(rows).round(4).sort_values(["run", "method", "model", "k"])
    t.to_csv(out_file(a.out, a.force), index=False)
    pd.DataFrame(pairs).to_csv(out_file(a.out.with_name(a.out.stem + "_pairs.csv"), a.force), index=False)
    figure(t, out_file(a.out.with_suffix(".png"), a.force))
    write_run_info(a.out, sys.argv)
    cols = ["run", "model", "method", "k", "seeds", "stability_ari_mean", "stability_ari_std", "source_purity_mean",
            "source_purity_std", "largest_mean", "nmi_other_models"]
    print(t[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()

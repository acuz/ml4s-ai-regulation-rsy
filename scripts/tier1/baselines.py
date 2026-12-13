"""Rerun the Tier 1 baselines in the CRR setting and score them with the same metrics as CRR (task B6).

B6. Tier 1 baselines rerun in the settings of CRR: laws WITHOUT headings, mpnet, k = 12, seeds 0 1 2.

Baselines (the code of src/tier1/approaches.py and src/tier1/crr.py, unchanged):
  kmeans_keywords  k-means clusters of CRR with no LLM: each cluster is named by its 8 top keywords
  ward             approach A: Ward clustering of the paragraph embeddings
  normative_ward   approach B: A fitted on normative paragraphs only, the rest attached afterwards
  topics_hdbscan   approach C: UMAP + HDBSCAN topics merged into k groups by Ward
  topdown_hleg7    approach F: each paragraph goes to the closest of the HLEG's 7 requirements
  topdown_jobin11  approach F: same with Jobin et al.'s 11 principles
  random           each paragraph gets one of k groups at random (floor for stability and purity)
and, if --m3-run is given, CRR itself (r0, rc, r1 of the saved run; rows named M3_r0, M3_rc, M3_r1) with the
same metrics.

Metrics, per seed then mean / min / max over seeds: number of dimensions, source purity, largest dimension,
recall and precision against the validation grid (levels 11 / 18 / 23, thresholds 0.4 / 0.5 / 0.6, matching rule
of crr.validate: dimension description "label: definition" for CRR, "top-3 keywords: 8 keywords" for the
keyword baselines, the category name for top-down); stability = ARI between seeds.

    python scripts/tier1/baselines.py --run data/processed/tier1/rebuild/laws --out results/tier1/baselines \\
        [--m3-run data/processed/m3/laws_nohead --m3-cfg mpnet_kmeans_k12] --device cuda

Inputs:  <run>/corpus.csv, <run>/emb_mpnet.npy; with --m3-run: its corpus.csv and
         rounds/<cfg>/r0|rc|r1/seed*/dimensions.json (and labels.npy when present)
Outputs: <out>/per_seed.csv, <out>/summary.csv, <out>/descriptions.json, <out>/labels/<approach>_seed<s>.csv,
         <out>/command.json
Seed:    --seeds (default 0 1 2); seed s > 0 fits on a random 80% of the units; top-down baselines are deterministic
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import (grid_scores, mean_std, out_file, pairwise_ari, provide_memory_pressure, purity,
                    write_run_info)
import tier1.approaches as ap_
from tier1 import crr


PRIMARY = ("11", crr.MATCH)


def keyword_dims(units, dims):
    """Return one description per cluster ("kw1 / kw2 / kw3: all 8 keywords") and the keywords of each cluster."""
    kw = ap_.keywords(units.text, dims)
    return [f"{' / '.join(kw[d][:3])}: {', '.join(kw[d])}" for d in sorted(kw)], {int(d): kw[d] for d in kw}


def run_baselines(units, emb, seeds, k, encode):
    """Run every baseline for every seed; return {name: {seed: (labels, dimension descriptions)}}."""
    out = {}                                          # name -> {seed: (labels, descriptions)}
    for s in seeds:
        lab = crr.cluster(emb, "kmeans", k, s)
        out.setdefault("kmeans_keywords", {})[s] = (lab, keyword_dims(units, lab)[0])
        lab, _ = ap_.approach_A(units, emb, s)
        out.setdefault("ward", {})[s] = (lab, keyword_dims(units, lab)[0])
        lab, _ = ap_.approach_B(units, emb, s)
        out.setdefault("normative_ward", {})[s] = (lab, keyword_dims(units, lab)[0])
        lab, _ = ap_.approach_C(units, emb, s)
        out.setdefault("topics_hdbscan", {})[s] = (lab, keyword_dims(units, lab)[0])
        lab = np.random.default_rng(s).integers(0, k, len(units))
        out.setdefault("random", {})[s] = (lab, keyword_dims(units, lab)[0])
        print(f"seed {s}: done", flush=True)
    for fw, cats in ap_.FRAMEWORKS.items():           # deterministic: one "seed"
        lab = (emb @ encode([f"AI regulation: {c}" for c in cats]).T).argmax(1)
        out[f"topdown_{fw}"] = {0: (lab, list(cats))}
    return out


def m3_rounds(run: Path, cfg: str):
    """Load the dimensions (and labels, if saved) of rounds r0, rc, r1 of a saved CRR run, in the format of run_baselines."""
    out = {}
    for rnd in ["r0", "rc", "r1"]:
        for d in sorted((run / "rounds" / cfg / rnd).glob("seed*")):
            if (d / "dimensions.json").exists():
                dims = json.loads((d / "dimensions.json").read_text())
                lab = np.load(d / "labels.npy") if (d / "labels.npy").exists() else None   # *.npy are not in git
                out.setdefault(f"M3_{rnd}", {})[int(d.name[4:])] = (
                    lab, [f"{x.get('label')}: {x.get('definition', '')}" for x in dims])
    return out


def main():
    """Run the baselines, score them (and the CRR rounds) and write the per-seed and summary tables."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="folder with corpus.csv and emb_mpnet.npy")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--k", type=int, default=crr.K)
    ap.add_argument("--m3-run", type=Path, help="saved M3 run (laws_nohead) to add r0/rc/r1 rows")
    ap.add_argument("--m3-cfg", default="mpnet_kmeans_k12")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=Path("results/tier1/baselines"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    provide_memory_pressure()
    units = pd.read_csv(a.run / "corpus.csv")
    emb = np.load(a.run / "emb_mpnet.npy")
    assert len(units) == len(emb), "corpus.csv and emb_mpnet.npy differ in length"
    if "normative" not in units:
        from data import NORMATIVE
        units["normative"] = units.text.str.contains(NORMATIVE)
    ap_.K = a.k                                       # approaches A-C read the module constant K
    encode = lambda texts: crr.encode("mpnet", texts, "query", a.device)  # noqa: E731

    runs = run_baselines(units, emb, a.seeds, a.k, encode)
    if a.m3_run:
        m3r = m3_rounds(a.m3_run, a.m3_cfg)
        n = len(pd.read_csv(a.m3_run / "corpus.csv"))
        if n != len(units):
            print(f"warning: M3 run has {n} units, baselines {len(units)}: purity of M3 uses its own corpus")
        m3_units = pd.read_csv(a.m3_run / "corpus.csv")
    else:
        m3r, m3_units = {}, None

    per_seed, labels_out = [], a.out / "labels"
    labels_out.mkdir(parents=True, exist_ok=True)
    for name, seeds in {**runs, **m3r}.items():
        u = m3_units if name.startswith("M3_") else units
        for s, (lab, texts) in seeds.items():
            if lab is None:                           # CRR round without labels.npy: grid metrics only
                base = {"approach": name, "seed": s, "dims": len(texts), "source_purity": np.nan, "largest": np.nan}
            else:
                base = {"approach": name, "seed": s, "dims": len(set(lab[lab >= 0].tolist())),
                        "source_purity": purity(u, lab, "source"),
                        "largest": np.bincount(lab[lab >= 0]).max() / (lab >= 0).sum()}
            for g in grid_scores(texts, encode):
                per_seed.append({**base, **g})
            if not name.startswith("M3_"):
                pd.DataFrame({"unit_id": u.unit_id, "dim": lab}).to_csv(
                    out_file(labels_out / f"{name}_seed{s}.csv", a.force), index=False)
    per_seed = pd.DataFrame(per_seed)
    rows = []
    for name, seeds in {**runs, **m3r}.items():
        p = per_seed[(per_seed.approach == name)]
        labs = [lab for lab, _ in seeds.values() if lab is not None]
        stab = mean_std(pairwise_ari(labs)) if len(labs) > 1 else (np.nan,) * 4
        for (lvl, thr), g in p.groupby(["level", "threshold"]):
            rows.append({"approach": name, "level": lvl, "threshold": thr, "seeds": g.seed.nunique(),
                         "dims_mean": g.dims.mean(), "recall_mean": g.recall.mean(), "recall_min": g.recall.min(),
                         "recall_max": g.recall.max(), "found_mean": g.recall.mean() * int(lvl),
                         "precision_mean": g.precision.mean(), "precision_min": g.precision.min(),
                         "precision_max": g.precision.max(), "stability_ari_mean": stab[0],
                         "stability_ari_std": stab[1], "source_purity_mean": g.source_purity.mean(),
                         "largest_mean": g.largest.mean()})
    summary = pd.DataFrame(rows).round(4)
    per_seed.round(4).to_csv(out_file(a.out / "per_seed.csv", a.force), index=False)
    summary.to_csv(out_file(a.out / "summary.csv", a.force), index=False)
    out_file(a.out / "descriptions.json", a.force).write_text(json.dumps(
        {n: {str(s): t for s, (_, t) in seeds.items()} for n, seeds in {**runs, **m3r}.items()}, indent=1))
    write_run_info(a.out, sys.argv, {"seeds": a.seeds, "k": a.k})
    main_rows = summary[(summary.level == PRIMARY[0]) & (summary.threshold == PRIMARY[1])]
    print(main_rows[["approach", "dims_mean", "found_mean", "recall_mean", "precision_mean", "stability_ari_mean",
                     "stability_ari_std", "source_purity_mean"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()

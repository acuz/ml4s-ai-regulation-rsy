"""Write the table of the 11 final Tier 1 dimensions with their paragraph and text counts (task A10).

Table of the 11 final dimensions (task A10), from the r1 round of the final run (laws, no headings, mpnet,
k-means k = 12, seeds 0-2), as in notebooks/gpu/tier1_pipeline.ipynb section 6.

    python scripts/tier1/dimensions_table.py [--out results/tier1/dimensions_final.csv]

Columns: label, definition, sub-dimensions (reviewed list), paragraphs assigned per seed, number of the corpus
texts that give the dimension at least 3 paragraphs (per seed, then min-max: checks that a dimension is not the
voice of a single law), number of seeds in which r1 kept the dimension. A dimension that r1 added and that is
not in the reviewed list is listed too (in_reviewed_list = False). Deterministic (no seed).

Inputs:  data/processed/m3/laws_nohead/corpus.csv, its rounds/mpnet_kmeans_k12/r1/seed{0,1,2}/dimensions.json
         and labels.npy, data/reviewed/reviewed_noheadings.json
Outputs: results/tier1/dimensions_final.csv (or --out)
Seed:    deterministic
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "data/processed/m3/laws_nohead"
R1 = RUN / "rounds/mpnet_kmeans_k12/r1"
REVIEWED = REPO / "data/reviewed/reviewed_noheadings.json"
SEEDS = (0, 1, 2)
MIN_PARAGRAPHS = 3


def cluster_ids(lab: np.ndarray, dims: list[dict]) -> list[int]:
    """Label id of each kept dimension. labels.npy indexes the merged list before low-support dimensions were
    dropped, so when the ids do not line up the dimension is found by its number of paragraphs (as the notebook)."""
    ids = sorted(set(lab.tolist()) - {-1})
    if len(ids) != len(dims) or any(np.sum(lab == i) != d.get("n_units") for i, d in zip(ids, dims)):
        ids = [next(i for i in set(lab.tolist()) if np.sum(lab == i) == d.get("n_units")) for d in dims]
    return ids


def seed_counts(seed: int, sources: pd.Series) -> dict:
    """label (lower case) -> (paragraphs assigned, texts with >= 3 paragraphs) for one seed of r1."""
    dims = json.loads((R1 / f"seed{seed}/dimensions.json").read_text())
    lab = np.load(R1 / f"seed{seed}/labels.npy")
    out = {}
    for i, d in zip(cluster_ids(lab, dims), dims):
        per_text = sources[lab == i].value_counts()
        out[d["label"].strip().lower()] = (int(d.get("n_units")), int((per_text >= MIN_PARAGRAPHS).sum()))
    return out


def table() -> pd.DataFrame:
    """One row per reviewed dimension, with its r1 counts in each seed."""
    sources = pd.read_csv(RUN / "corpus.csv").source
    counts = {s: seed_counts(s, sources) for s in SEEDS}
    reviewed = json.loads(REVIEWED.read_text())
    # a dimension that r1 produced but the review did not keep is shown too, flagged, rather than hidden
    extra = sorted({k for c in counts.values() for k in c} - {d["label"].lower() for d in reviewed})
    reviewed += [{"label": k, "definition": "", "subdimensions": [], "extra": True} for k in extra]
    rows = []
    for d in reviewed:
        key, r = d["label"].lower(), {"label": d["label"], "definition": d["definition"],
                                      "subdimensions": "; ".join(x["label"] for x in d["subdimensions"]),
                                      "in_reviewed_list": not d.get("extra", False)}
        texts = []
        for s in SEEDS:
            n_par, n_texts = counts[s].get(key, (None, None))
            r[f"paragraphs_seed{s}"], r[f"texts_seed{s}"] = n_par, n_texts
            if n_texts is not None:
                texts.append(n_texts)
        r["texts_min_max"] = f"{min(texts)}-{max(texts)}" if texts else ""
        r["kept_in_seeds"] = len(texts)
        rows.append(r)
    t = pd.DataFrame(rows)
    print(f"corpus: {sources.nunique()} texts, {len(sources)} paragraphs")
    return t.astype({c: "Int64" for c in t.columns if c.startswith(("paragraphs_", "texts_seed"))})


def main():
    """Write the table (refuses to overwrite) and print it."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "results/tier1/dimensions_final.csv")
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: not overwritten")
    t = table()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out, index=False)
    with pd.option_context("display.width", 220):
        print(t.drop(columns=["definition", "subdimensions"]).to_string(index=False))


if __name__ == "__main__":
    main()

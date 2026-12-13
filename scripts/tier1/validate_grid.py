"""Score the CRR dimensions against the law-heading grid: recall and precision per round and seed (task A9).

Validation of CRR against the law-heading grid (task A9). The grid is used ONLY here.

    PYTHONPATH=src python scripts/tier1/validate_grid.py [--out results/tier1/m3]

Matching rule, fixed before the run (notebooks/gpu/tier1_pipeline.ipynb, section 7): each dimension ("label: definition")
is compared with each grid item using all-mpnet-base-v2 embeddings; a match is a cosine >= 0.5 (many-to-many).
Recall at 11 / 18 / 23 = share of grid items matched by at least one dimension; precision = share of dimensions
matching at least one item (reported at every level; the report uses level 11). Every seed is scored (a failed
seed with no dimension counts as recall 0), then the mean and min-max over the three seeds.
Runs: laws corpus, rounds r0, rc, r1, without headings (mpnet) and with headings (mpnet; BGE and E5 with headings
only, flagged in the `model` column). Deterministic (embeddings only, no seed).
Output: <out>/validation_<round>_<headings>.csv (per seed) and <out>/validation_summary.csv. Refuses to overwrite.

Inputs:  data/processed/m3/laws_nohead/ and data/processed/m3/laws/: rounds/<model>_kmeans_k12/r0|rc|r1/seed*/dimensions.json
Outputs: <out>/validation_<round>_<headings>.csv, <out>/validation_summary.csv (default --out results/tier1/m3)
Seed:    deterministic
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tier1.crr import GRID, GRID_18, MATCH

REPO = Path(__file__).resolve().parents[2]
M3 = REPO / "data/processed/m3"
ROOTS = {"no_headings": M3 / "laws_nohead", "with_headings": M3 / "laws"}
CONFIGS = {"no_headings": ["mpnet"], "with_headings": ["mpnet", "bge", "e5"]}
ROUNDS = ["r0", "rc", "r1"]
LEVELS = {"11": [f"{g}: {', '.join(l)}" for g, l in GRID.items()], "18": GRID_18,
          "23": [x for l in GRID.values() for x in l]}
# Numbers of the deck (laws x mpnet, 3 seeds): recall 11 / 18 / 23, precision at 11
DECK = {("no_headings", "r0"): (0.39, 0.20, 0.22, 0.97), ("no_headings", "rc"): (0.36, 0.15, 0.20, 0.82),
        ("no_headings", "r1"): (0.48, 0.33, 0.35, 0.91), ("with_headings", "r0"): (0.55, 0.24, 0.32, 0.79),
        ("with_headings", "rc"): (0.42, 0.15, 0.28, 0.79), ("with_headings", "r1"): (0.61, 0.33, 0.48, 0.90)}


def encoder():
    """all-mpnet-base-v2, normalised embeddings (cosine = dot product), as in the notebook."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cpu")
    return lambda texts: model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)


def seed_rows(dims_file: Path, grid_emb: dict, encode, tags: dict) -> list[dict]:
    """Recall and precision of one seed at the three grid levels."""
    texts = [f"{x.get('label')}: {x.get('definition', '')}" for x in json.loads(dims_file.read_text())]
    rows = []
    for level, items in LEVELS.items():
        if not texts:  # failed seed: kept, counts as nothing found
            rows.append({**tags, "level": level, "dims": 0, "recall": 0.0, "precision": np.nan})
            continue
        sim = grid_emb[level] @ encode(texts).T  # grid items x dimensions
        rows.append({**tags, "level": level, "dims": len(texts), "recall": float((sim.max(1) >= MATCH).mean()),
                     "precision": float((sim.max(0) >= MATCH).mean())})
    return rows


def per_seed(encode) -> pd.DataFrame:
    """One row per headings x model x round x seed x level."""
    grid_emb = {lvl: encode(items) for lvl, items in LEVELS.items()}
    rows = []
    for headings, root in ROOTS.items():
        for model in CONFIGS[headings]:
            for rnd in ROUNDS:
                for seed in (0, 1, 2):
                    f = root / f"rounds/{model}_kmeans_k12/{rnd}/seed{seed}/dimensions.json"
                    tags = {"headings": headings, "model": model, "flag": "" if model == "mpnet" else
                            "with headings only", "round": rnd, "seed": seed}
                    if f.exists():
                        rows += seed_rows(f, grid_emb, encode, tags)
    return pd.DataFrame(rows).round(3)


def summary(ps: pd.DataFrame) -> pd.DataFrame:
    """Mean and min-max over seeds, one row per headings x model x round x level."""
    return (ps.groupby(["headings", "model", "flag", "round", "level"], sort=False)
            .agg(seeds=("seed", "count"), dims=("dims", "mean"), recall=("recall", "mean"),
                 recall_min=("recall", "min"), recall_max=("recall", "max"), precision=("precision", "mean"),
                 precision_min=("precision", "min"), precision_max=("precision", "max"))
            .round(3).reset_index())


def deck_check(s: pd.DataFrame) -> pd.DataFrame:
    """Our numbers next to the deck's (laws x mpnet), difference rounded to 2 decimals as in the deck."""
    rows = []
    for (headings, rnd), deck in DECK.items():
        g = s[(s.headings == headings) & (s.model == "mpnet") & (s["round"] == rnd)].set_index("level")
        ours = (g.loc["11", "recall"], g.loc["18", "recall"], g.loc["23", "recall"], g.loc["11", "precision"])
        for name, o, d in zip(("recall 11", "recall 18", "recall 23", "precision 11"), ours, deck):
            rows.append({"headings": headings, "round": rnd, "metric": name, "ours": o, "deck": d,
                         "difference": round(round(o, 2) - d, 2)})
    return pd.DataFrame(rows)


def main():
    """Score every run, write the per-round files and the summary, print the deck comparison."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "results/tier1/m3")
    a = ap.parse_args()
    ps = per_seed(encoder())
    files = {f"validation_{r}_{h}.csv": g for (r, h), g in ps.groupby(["round", "headings"])}
    files["validation_summary.csv"] = s = summary(ps)
    existing = [f for f in files if (a.out / f).exists()]
    if existing:
        sys.exit(f"{existing} exist in {a.out}: not overwritten")
    a.out.mkdir(parents=True, exist_ok=True)
    for name, df in files.items():
        df.to_csv(a.out / name, index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(s.to_string(index=False))
        d = deck_check(s)
        print("\nvs deck:\n" + d.to_string(index=False))
        print(f"\n{int((d.difference != 0).sum())} of {len(d)} deck numbers differ")


if __name__ == "__main__":
    main()

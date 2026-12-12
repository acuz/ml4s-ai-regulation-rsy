"""C1. Method 3 on the "all" corpus without titles (laws + abstracts, mpnet + gc, k-means k = 12, seeds 0-2),
validated against the law-heading grid with exactly the rule of A9 (scripts/tier1/validate_grid.py): each
dimension ("label: definition") vs each grid item, all-mpnet-base-v2, match if cosine >= 0.5 (many-to-many);
recall at 11 / 18 / 23 and precision; per seed, then mean and min-max over the three seeds.
The grid is used ONLY here. Rounds r0, rc, r1 (saved run data/processed/m3/all_notitles/, config
mpnet+gc_kmeans_k12, run on 30 November with notebooks/tier1_final.ipynb), plus the reviewed list
(data/processed/m3/all_notitles/reviewed_all_notitles.json, review notes/m3_review_decisions_all_notitles.md),
which has one list for the three seeds (seed column = "reviewed"). Deterministic (embeddings only).

    PYTHONPATH=src python scripts/tier1/validate_grid_all.py [--out results/tier1/m3/all_noheadings]
Output: validation_per_seed.csv, validation_summary.csv, command.json. Refuses to overwrite.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_grid import LEVELS, encoder, seed_rows, summary  # noqa: E402  (same rule as A9)

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "data/processed/m3/all_notitles"
CFG = "mpnet+gc_kmeans_k12"
ROUNDS = ["r0", "rc", "r1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "results/tier1/m3/all_noheadings")
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: not overwritten")
    encode = encoder()
    grid_emb = {lvl: encode(items) for lvl, items in LEVELS.items()}
    tags = {"corpus": "all", "headings": "no_headings", "model": "mpnet+gc", "flag": ""}
    rows = []
    for rnd in ROUNDS:
        for seed in (0, 1, 2):
            f = RUN / f"rounds/{CFG}/{rnd}/seed{seed}/dimensions.json"
            if f.exists():
                rows += seed_rows(f, grid_emb, encode, {**tags, "round": rnd, "seed": seed})
    reviewed = RUN / "reviewed_all_notitles.json"
    rows += seed_rows(reviewed, grid_emb, encode, {**tags, "round": "reviewed", "seed": "reviewed"})
    ps = pd.DataFrame(rows).round(3)
    s = summary(ps.drop(columns=["corpus"]))
    a.out.mkdir(parents=True)
    ps.to_csv(a.out / "validation_per_seed.csv", index=False)
    s.to_csv(a.out / "validation_summary.csv", index=False)
    (a.out / "command.json").write_text(json.dumps({
        "command": "PYTHONPATH=src python scripts/tier1/validate_grid_all.py " + " ".join(sys.argv[1:]),
        "run": str(RUN.relative_to(REPO)), "config": CFG, "rule": "A9 (validate_grid.py), cosine >= 0.5",
        "seeds": [0, 1, 2]}, indent=1))
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(s.to_string(index=False))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()

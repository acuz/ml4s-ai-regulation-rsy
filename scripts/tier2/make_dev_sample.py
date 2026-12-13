"""Dev sample: about 100 Tier 1 paragraphs (no headings), 9 per dimension from the r1 seed-0 labels.

The sample has the columns of provisions.csv and the Tier 2 provision ids. Each Tier 1 paragraph gets the
codebook dimension of its Tier 1 r1 cluster label (silver label) and is matched to its Tier 2 provision by text.
Per dimension, paragraphs are drawn at random with at most --max-per-instrument per text (for variety); the
non-normative control texts are left out of the draw and get one random provision each.

    .venv/bin/python scripts/tier2/make_dev_sample.py \
        --units data/processed/tier2/units/units.csv \
        --tier1 data/processed/m3/laws_nohead \
        --out data/processed/tier2/dev_sample/dev_sample.csv

Inputs:  --units (units.csv), <tier1>/corpus.csv, <tier1>/rounds/<cfg>/r1/seed<seed>/{labels.npy,dimensions.json},
         docs/tier2/codebook.yaml
Outputs: --out (dev sample), tier1_silver_labels.csv next to it (silver dimension of every Tier 1 paragraph)
Seed:    --seed (default 0); it also selects the Tier 1 run folder seed<seed>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tier2.instruments import TIER1_SOURCE, dimension_ids, load_codebook


COLUMNS = ["provision_id", "instrument_id", "jurisdiction", "dimension", "rank", "text_en",
           "text_original", "language", "score_bm25", "score_dense", "score_hybrid"]


def main() -> None:
    """Map Tier 1 labels to codebook dimensions, draw the dev sample and write it with the silver labels."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", type=Path, required=True)
    ap.add_argument("--tier1", type=Path, required=True, help="Tier 1 saved run (corpus.csv + rounds/)")
    ap.add_argument("--cfg", default="mpnet_kmeans_k12")
    ap.add_argument("--per-dim", type=int, default=9)
    ap.add_argument("--max-per-instrument", type=int, default=2, help="per dimension, for variety")
    ap.add_argument("--controls", nargs="*", default=["INT_AISR_2025", "INT_AISR_2026"],
                    help="non-normative texts: left out of the draw, one provision each added as a control")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        sys.exit(f"{args.out} exists: not overwritten (choose a new path)")

    cb = load_codebook()
    dims = dimension_ids(cb)
    run = args.tier1 / "rounds" / args.cfg / "r1" / f"seed{args.seed}"  # the same --seed also seeds the draw below
    corpus = pd.read_csv(args.tier1 / "corpus.csv")
    labels = np.load(run / "labels.npy")
    tier1_dims = json.loads((run / "dimensions.json").read_text())
    assert len(labels) == len(corpus), "labels and corpus differ in length"

    # label value -> codebook dimension: sorted kept indices <-> dimensions.json order <-> codebook order
    kept = sorted(np.unique(labels))
    names = [d["label"].lower() for d in tier1_dims]
    code = [d["label"].lower() for d in cb["dimensions"]]
    assert names == code, f"Tier 1 r1 dimensions differ from the codebook:\n{names}\n{code}"
    corpus["dimension"] = [dims[kept.index(v)] for v in labels]

    units = pd.read_csv(args.units, keep_default_na=False)
    inv = {v: k for k, v in TIER1_SOURCE.items()}
    corpus["instrument_id"] = corpus.source.map(inv)
    m = corpus.merge(units, left_on=["instrument_id", "text"], right_on=["instrument_id", "text_en"], how="left")
    assert m.provision_id.notna().all(), f"{m.provision_id.isna().sum()} Tier 1 units not found in units.csv"

    rng = np.random.default_rng(args.seed)
    picked = []
    for d in dims:
        pool = m[(m.dimension == d) & ~m.instrument_id.isin(args.controls)]
        pool = pool.iloc[rng.permutation(len(pool))]
        take, count = [], {}
        for i, r in pool.iterrows():
            if count.get(r.instrument_id, 0) < args.max_per_instrument:
                take.append(i)
                count[r.instrument_id] = count.get(r.instrument_id, 0) + 1
            if len(take) == args.per_dim:
                break
        if len(take) < args.per_dim:  # not enough instruments: fill without the cap
            take += [i for i in pool.index if i not in take][: args.per_dim - len(take)]
        picked += take
    for c in args.controls:  # one control provision per non-normative text, with its silver dimension
        pool = m[m.instrument_id == c]
        picked.append(pool.index[rng.integers(len(pool))])

    dev = m.loc[picked].assign(rank="", score_bm25="", score_dense="", score_hybrid="")[COLUMNS]
    assert dev.provision_id.is_unique or dev[["provision_id", "dimension"]].drop_duplicates().shape[0] == len(dev)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dev.to_csv(args.out, index=False)
    m[["unit_id", "provision_id", "instrument_id", "dimension"]].to_csv(args.out.with_name("tier1_silver_labels.csv"), index=False)
    print(dev.groupby("dimension").size().to_string())
    print(dev.instrument_id.value_counts().to_string())
    print(f"{len(dev)} provisions -> {args.out}")


if __name__ == "__main__":
    main()

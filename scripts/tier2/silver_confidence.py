"""Add to each Tier 1 silver label its closeness to the dimension it was assigned to.

Recomputes the Tier 1 r1 assignment (crr.finalise: mpnet cosine between the paragraph and every
sub-dimension "label: sub-label: definition", argmax) and checks it reproduces labels.npy exactly.

    .venv/bin/python scripts/tier2/silver_confidence.py \
        --silver data/processed/tier2/dev_sample_v2/tier1_silver_labels.csv \
        --tier1 data/processed/m3/laws_nohead \
        --out data/processed/tier2/silver_core/tier1_silver_labels_sim.csv
Columns added: sim (cosine to the assigned sub-dimension), sim_rank_in_dim (0 = closest .. 1 = farthest).
check_retrieval.py --core-share uses sim_rank_in_dim to keep only the paragraphs closest to their dimension.

Inputs:  --silver (tier1_silver_labels.csv of make_dev_sample.py), <tier1>/corpus.csv, <tier1>/emb_mpnet.npy,
         <tier1>/rounds/<cfg>/r1/seed<seed>/{labels.npy,dimensions.json}
Outputs: --out (the silver labels with the two added columns)
Seed:    not random (--seed, default 0, only selects the Tier 1 run folder seed<seed>)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    """Recompute the Tier 1 assignment, check it, and write the silver labels with their similarity columns."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--silver", type=Path, required=True)
    ap.add_argument("--tier1", type=Path, required=True)
    ap.add_argument("--cfg", default="mpnet_kmeans_k12")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        sys.exit(f"{args.out} exists: not overwritten (choose a new path)")

    from sentence_transformers import SentenceTransformer

    run = args.tier1 / "rounds" / args.cfg / "r1" / f"seed{args.seed}"
    corpus = pd.read_csv(args.tier1 / "corpus.csv")
    emb = np.load(args.tier1 / "emb_mpnet.npy")
    labels = np.load(run / "labels.npy")
    dims = json.loads((run / "dimensions.json").read_text())
    assert len(emb) == len(labels) == len(corpus)

    subs = [(i, f"{d.get('label')}: {s.get('label', '')}: {s.get('definition', '')}")
            for i, d in enumerate(dims) for s in (d.get("subdimensions") or [d]) if isinstance(s, dict)]
    sub_emb = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cpu").encode(
        [t for _, t in subs], normalize_embeddings=True)
    sim = emb @ sub_emb.T
    pred = np.array([subs[j][0] for j in sim.argmax(1)])
    # labels.npy holds indices of the pre-drop taxonomy; with no dimension dropped they equal dimensions.json indices
    assert sorted(np.unique(labels)) == list(range(len(dims))), "a dimension was dropped: remap before comparing"
    assert (pred == labels).all(), f"recomputed assignment differs from labels.npy on {(pred != labels).sum()} units"

    conf = pd.DataFrame({"unit_id": corpus.unit_id, "sim": sim.max(1).round(4)})
    silver = pd.read_csv(args.silver).merge(conf, on="unit_id", how="left")
    assert silver.sim.notna().all()
    silver["sim_rank_in_dim"] = (1 - silver.groupby("dimension").sim.rank(pct=True)).round(4)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    silver.to_csv(args.out, index=False)
    print(silver.groupby("dimension").sim.describe()[["count", "25%", "50%", "75%"]].round(3).to_string())
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()

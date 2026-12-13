"""Check V4 (validation protocol): precision@5 and recall@5 of BM25, dense (bge-m3, mpnet) and hybrid retrieval.

The Tier 1 r1 paragraph labels are used as silver labels. Retrieval is re-run inside the Tier 1 units only
(the paragraphs that have a silver label), for each text x dimension that has at least one silver paragraph.
A paragraph is a hit for a dimension if its silver label is that dimension. Hybrid = reciprocal rank fusion
(RRF) of the BM25 and dense ranks; --rerank also re-orders the hybrid top N with a cross-encoder.

    .venv/bin/python scripts/tier2/check_retrieval.py \
        --scores data/processed/tier2/provisions/all_scores.csv \
        --silver data/processed/tier2/dev_sample_v2/tier1_silver_labels.csv \
        --out data/processed/tier2/retrieval_check/retrieval_check.csv

Inputs:  --scores (retrieval scores of every provision x dimension), --silver (Tier 1 silver labels;
         --core-share needs its sim_rank_in_dim column), and with --rerank: --units (texts),
         docs/tier2/codebook.yaml (dense queries), --rerank-cache (read and extended)
Outputs: --out (precision and recall at k per method x dimension, plus dimension "ALL"),
         retrieval_check_detail.csv next to it (one row per method x text x dimension)
Seed:    deterministic (ties broken by provision_id)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tier2.instruments import load_codebook
from tier2.retrieval import rerank_scores, rrf


def main() -> None:
    """Compute precision@k and recall@k of each retrieval method against the silver labels and write them."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--silver", type=Path, required=True)
    ap.add_argument("--core-share", type=float, default=None,
                    help="keep only the given share of silver paragraphs closest to their dimension, per dimension "
                         "(needs the sim_rank_in_dim column of silver_confidence.py), e.g. 0.5")
    ap.add_argument("--rerank", type=int, default=0, help="also test hybrid + cross-encoder on the top N (0 = off)")
    ap.add_argument("--units", type=Path, help="units.csv (texts for the reranker)")
    ap.add_argument("--rerank-cache", type=Path, help="csv cache of reranker scores (shared with retrieve.py)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        sys.exit(f"{args.out} exists: not overwritten (choose a new path)")

    silver = pd.read_csv(args.silver)
    if args.core_share is not None:  # candidates = the core paragraphs of every dimension only
        silver = silver[silver.sim_rank_in_dim < args.core_share]
        print(f"core silver: {len(silver)} paragraphs ({args.core_share:.0%} closest per dimension)")
    silver = silver[["provision_id", "dimension"]].rename(columns={"dimension": "silver"})
    s = pd.read_csv(args.scores).merge(silver, on="provision_id")  # labelled provisions only
    s["hit"] = s.dimension == s.silver

    grp = ["instrument_id", "dimension"]
    rank = lambda col: s.groupby(grp)[col].rank(ascending=False, method="min")  # noqa: E731
    s["hybrid"] = rrf(rank("score_bm25"), rank("score_dense"))
    s["hybrid_mpnet"] = rrf(rank("score_bm25"), rank("score_dense_mpnet"))
    METHODS = {"bm25": "score_bm25", "dense_bge-m3": "score_dense", "dense_mpnet": "score_dense_mpnet",
               "hybrid": "hybrid", "hybrid_mpnet": "hybrid_mpnet"}

    if args.rerank:  # top N by hybrid inside the labelled paragraphs, re-ordered by the cross-encoder
        units = pd.read_csv(args.units, keep_default_na=False)
        texts = dict(zip(units.provision_id, units.text_en))
        queries = {d["id"]: d["retrieval"]["dense_query"] for d in load_codebook()["dimensions"]}
        s["_r"] = s.groupby(grp).hybrid.rank(ascending=False, method="first")
        cand = s[s._r <= args.rerank]
        s["hybrid_rerank"] = -np.inf  # outside the top N: never above a reranked paragraph
        s.loc[cand.index, "hybrid_rerank"] = rerank_scores(cand, texts, queries, args.rerank_cache)
        METHODS["hybrid_rerank"] = "hybrid_rerank"

    rows = []
    for (ins, dim), g in s.groupby(grp):
        n_silver = int(g.hit.sum())
        if n_silver == 0:
            continue
        for m, col in METHODS.items():
            top = g.sort_values([col, "provision_id"], ascending=[False, True]).head(args.k)
            hits = int(top.hit.sum())
            rows.append({"method": m, "instrument_id": ins, "dimension": dim, "n_silver": n_silver,
                         "precision_at_5": hits / min(args.k, len(g)), "recall_at_5": hits / min(args.k, n_silver)})
    detail = pd.DataFrame(rows)

    summary = detail.groupby(["method", "dimension"]).agg(precision_at_5=("precision_at_5", "mean"),
                                                         recall_at_5=("recall_at_5", "mean"),
                                                         n_texts=("instrument_id", "size")).reset_index()
    overall = detail.groupby("method").agg(precision_at_5=("precision_at_5", "mean"), recall_at_5=("recall_at_5", "mean"),
                                           n_texts=("instrument_id", "size")).reset_index().assign(dimension="ALL")
    res = pd.concat([summary, overall])[["method", "dimension", "precision_at_5", "recall_at_5", "n_texts"]].round(3)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    detail.to_csv(args.out.with_name("retrieval_check_detail.csv"), index=False)
    print(res[res.dimension == "ALL"].to_string(index=False))
    print(res.pivot(index="dimension", columns="method", values="precision_at_5").to_string())
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()

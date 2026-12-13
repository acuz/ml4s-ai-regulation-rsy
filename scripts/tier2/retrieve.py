"""provisions.csv: top 5 provisions per instrument x dimension by hybrid retrieval (BM25 + bge-m3, RRF).

Also writes all_scores.csv (every provision x dimension, raw scores of BM25, bge-m3, mpnet) for the V4 check.
Ranks are computed within each instrument, and RRF (reciprocal rank fusion) combines the BM25 rank and the
dense rank. The provision embeddings come from embed.py; only the queries are encoded here (on CPU).

v1 (default):   dense query = codebook dense_query; top 5 by RRF.
v2 (--sub-queries --rerank 20): dense score = max over dense_query and one query per sub-dimension;
                the top 20 by RRF are re-ordered by the cross-encoder BAAI/bge-reranker-v2-m3; top 5 kept.
                score_hybrid stays the RRF score; the reranker score is in reranked.csv.
v3 (--sub-queries --dense-model mpnet): fusion of BM25 + mpnet (best in V4), no reranker. Used for Tier 2.

    .venv/bin/python scripts/tier2/retrieve.py --units data/processed/tier2/units/units.csv \
        --emb data/processed/tier2/emb/ --out data/processed/tier2/provisions/
    .venv/bin/python scripts/tier2/retrieve.py --units data/processed/tier2/units/units.csv \
        --emb data/processed/tier2/emb/ --sub-queries --rerank 20 --out data/processed/tier2/provisions_v2/

Inputs:  --units (units.csv), <emb>/emb_{bge-m3,mpnet}.npy and emb_{bge-m3,mpnet}_ids.txt,
         docs/tier2/codebook.yaml (dense queries, sub-dimensions, BM25 keywords)
Outputs: <out>/provisions.csv, <out>/all_scores.csv; with --rerank also <out>/reranked.csv and
         <out>/rerank_cache.csv
Seed:    deterministic
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tier2.instruments import load_codebook
from tier2.retrieval import (bm25_scores, dense_scores, dense_scores_multi, ranks_within, rerank_scores,
                             rrf, score_table, top_k)


COLUMNS = ["provision_id", "instrument_id", "jurisdiction", "dimension", "rank", "text_en",
           "text_original", "language", "score_bm25", "score_dense", "score_hybrid"]
MODEL_NAMES = {"bge-m3": "BAAI/bge-m3", "mpnet": "sentence-transformers/all-mpnet-base-v2"}


def main() -> None:
    """Score every provision x dimension with BM25 and dense retrieval, fuse them, and keep the top k per cell."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", type=Path, required=True)
    ap.add_argument("--emb", type=Path, required=True, help="folder with emb_bge-m3.npy and emb_mpnet.npy")
    ap.add_argument("--sub-queries", action="store_true", help="dense score = max over dense_query + sub-dimensions")
    ap.add_argument("--dense-model", choices=["bge-m3", "mpnet"], default="bge-m3",
                    help="dense model used in the fusion (and in score_dense)")
    ap.add_argument("--rerank", type=int, default=0, help="re-order the top N by the cross-encoder (0 = off)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out_prov = args.out / "provisions.csv"
    if out_prov.exists():
        sys.exit(f"{out_prov} exists: not overwritten (choose a new folder)")

    cb = load_codebook()
    dims = cb["dimensions"]
    dim_ids = [d["id"] for d in dims]
    units = pd.read_csv(args.units, keep_default_na=False)

    from sentence_transformers import SentenceTransformer

    dense = {}
    for name in ("bge-m3", "mpnet"):
        emb = np.load(args.emb / f"emb_{name}.npy")
        ids = (args.emb / f"emb_{name}_ids.txt").read_text().split("\n")
        assert ids == units.provision_id.tolist(), f"emb_{name} rows do not match units.csv"
        model = SentenceTransformer(MODEL_NAMES[name], device="cpu")
        if args.sub_queries:
            dense[name] = dense_scores_multi(emb, lambda q: model.encode(q, normalize_embeddings=True), dims)
        else:
            dense[name] = dense_scores(emb, model.encode([d["retrieval"]["dense_query"] for d in dims],
                                                         normalize_embeddings=True))

    bm25 = bm25_scores(units.text_en.tolist(), dims)
    g = units.instrument_id
    hybrid = rrf(ranks_within(g, bm25), ranks_within(g, dense[args.dense_model]))

    table = score_table(units, dim_ids, score_bm25=bm25, score_dense=dense[args.dense_model],
                        score_dense_bge=dense["bge-m3"], score_dense_mpnet=dense["mpnet"], score_hybrid=hybrid)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "all_scores.csv", index=False)

    if args.rerank:
        cand = top_k(table, "score_hybrid", args.rerank)
        texts = dict(zip(units.provision_id, units.text_en))
        queries = {d["id"]: d["retrieval"]["dense_query"] for d in dims}
        cand["score_rerank"] = rerank_scores(cand, texts, queries, args.out / "rerank_cache.csv")
        cand.to_csv(args.out / "reranked.csv", index=False)
        top = top_k(cand.drop(columns="rank"), "score_rerank", args.k)
    else:
        top = top_k(table, "score_hybrid", args.k)

    prov = top.merge(units[["provision_id", "jurisdiction", "text_en", "text_original", "language"]], on="provision_id")
    prov = prov.sort_values(["instrument_id", "dimension", "rank"])[COLUMNS]
    for c in ("score_bm25", "score_dense", "score_hybrid"):
        prov[c] = prov[c].round(6)
    prov.to_csv(out_prov, index=False)

    n_pairs = prov.groupby(["instrument_id", "dimension"]).ngroups
    print(f"{len(prov)} rows, {prov.provision_id.nunique()} distinct provisions, {n_pairs} instrument x dimension pairs")
    print(f"-> {out_prov}")


if __name__ == "__main__":
    main()

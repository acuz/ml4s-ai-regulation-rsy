"""Hybrid retrieval per instrument x dimension: BM25 (codebook bm25_keywords) + dense (codebook dense_query),
fused by reciprocal rank fusion RRF(p) = sum_r 1 / (K + rank_r(p)).

The module provides the score functions (BM25, dense, multi-query dense, cross-encoder rerank), the ranking
within each instrument x dimension, the RRF fusion, and the long table / top-k selection used to build the
provisions file. K_RRF = 60 is the usual constant of the RRF paper.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

K_RRF = 60
TOKEN = re.compile(r"\w+")


def tokens(text: str) -> list[str]:
    """Return the lower-cased word tokens of `text` (for BM25)."""
    return TOKEN.findall(text.lower())


def bm25_scores(texts: list[str], dimensions: list[dict]) -> np.ndarray:
    """(n_texts, n_dims). One BM25 index over all provisions, so IDF is stable even for short instruments."""
    bm25 = BM25Okapi([tokens(t) for t in texts])
    return np.stack([bm25.get_scores(tokens(" ".join(d["retrieval"]["bm25_keywords"]))) for d in dimensions], 1)


def dense_scores(emb: np.ndarray, query_emb: np.ndarray) -> np.ndarray:
    """Cosine similarity (embeddings are L2-normalised). (n_texts, n_dims)."""
    return emb @ query_emb.T


def dense_queries(dim: dict) -> list[str]:
    """The codebook dense_query plus one query per sub-dimension ("label: definition")."""
    return [dim["retrieval"]["dense_query"]] + [f"{s['label']}: {s['definition']}" for s in dim.get("subdimensions", [])]


def dense_scores_multi(emb: np.ndarray, encode, dims: list[dict]) -> np.ndarray:
    """Max cosine over the queries of each dimension. `encode(list[str]) -> normalised array`. (n_texts, n_dims)."""
    return np.stack([(emb @ encode(dense_queries(d)).T).max(1) for d in dims], 1)


RERANKER = "BAAI/bge-reranker-v2-m3"


def rerank_scores(pairs: pd.DataFrame, texts: dict, queries: dict, cache: Path, device: str | None = None) -> pd.Series:
    """Cross-encoder score of each (provision_id, dimension) row of `pairs`. Scores are cached in `cache` (csv)
    so a second call, or an interrupted run, only computes the missing pairs."""
    done = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["provision_id", "dimension", "score_rerank"])
    key = pairs[["provision_id", "dimension"]].drop_duplicates()
    todo = key.merge(done, how="left", on=["provision_id", "dimension"])
    todo = todo[todo.score_rerank.isna()][["provision_id", "dimension"]]
    if len(todo):
        import torch
        from sentence_transformers import CrossEncoder
        device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        model = CrossEncoder(RERANKER, device=device, max_length=512)
        cache.parent.mkdir(parents=True, exist_ok=True)
        for start in range(0, len(todo), 256):
            part = todo.iloc[start:start + 256]
            s = model.predict([(queries[d], texts[p]) for p, d in zip(part.provision_id, part.dimension)], batch_size=16)
            part.assign(score_rerank=np.round(s, 6)).to_csv(cache, mode="a", header=not cache.exists(), index=False)
            print(f"  rerank {min(start + 256, len(todo))}/{len(todo)} ({device})", flush=True)
        done = pd.read_csv(cache)
    return pairs.merge(done, how="left", on=["provision_id", "dimension"]).score_rerank.values


def ranks_within(groups: pd.Series, scores: np.ndarray) -> np.ndarray:
    """Rank (1 = best) of each row within its group, per column. Ties share the best rank."""
    df = pd.DataFrame(scores)
    return df.groupby(groups.values).rank(ascending=False, method="min").to_numpy()


def rrf(*ranks: np.ndarray, k: int = K_RRF) -> np.ndarray:
    """Return the reciprocal rank fusion score sum_r 1 / (k + rank_r) of one or more rank arrays."""
    return sum(1.0 / (k + r) for r in ranks)


def score_table(units: pd.DataFrame, dims: list[str], **scores: np.ndarray) -> pd.DataFrame:
    """Long table: one row per provision x dimension, one column per score."""
    n, d = len(units), len(dims)
    out = pd.DataFrame({"provision_id": np.repeat(units.provision_id.values, d),
                        "instrument_id": np.repeat(units.instrument_id.values, d),
                        "dimension": np.tile(dims, n)})
    for name, s in scores.items():
        out[name] = s.reshape(-1)
    return out


def top_k(table: pd.DataFrame, by: str, k: int = 5) -> pd.DataFrame:
    """Top k rows per instrument x dimension by column `by` (ties broken by provision order)."""
    t = table.sort_values(["instrument_id", "dimension", by, "provision_id"], ascending=[True, True, False, True])
    t = t.groupby(["instrument_id", "dimension"], sort=False).head(k).copy()
    t["rank"] = t.groupby(["instrument_id", "dimension"], sort=False).cumcount() + 1
    return t

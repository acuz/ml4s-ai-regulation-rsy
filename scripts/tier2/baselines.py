"""Trivial baselines (task A4): methods that do not read the text, to show which checks reject them.

Each baseline scores every provision and every validation input in the shared score format, then is validated
on the TEST side and indexed with the same code as the six real methods (tier2.check_runner). The script prints
the failed checks of each baseline and a table of checks passed next to the six methods. CPU only.

1. constant: every row relevant; each axis = the most frequent level among the rules' relevant rows
   (results/tier2/method_runs/rules/scores_rules.csv, all 1,320 rows; the levels are printed). Evidence = first sentence.
2. bm25_rank: relevant if the provision is in the top 2 of its text x dimension by the retrieval BM25 score
   (score_bm25 of provisions.csv); S = B = E = 3 for BM25 rank 1, 2 for rank 2. Why this rule: it is the
   cheapest "method" the pipeline already contains - it assumes that the provision that matches the dimension's
   keywords best is also the strictest one, so it only uses retrieval, never the wording of the duty.
   A counterfactual edit keeps the BM25 score of its original provision (the edit does not change retrieval),
   so the baseline cannot react to it. Calibration examples and off-topic controls have no BM25 score for
   their dimension (they were not retrieved for it), so they are never in a top 2: not relevant.
3. random: relevant with probability 0.35 (the rules' relevant share); each axis uniform in {0, 1, 2, 3}.
   The draw of a row depends only on seed 0 and its (provision_id, dimension) (crc32), so a rerun gives the same
   scores and an edited provision (id__CF<n>) gets a new, independent draw.

    PYTHONPATH=src python scripts/tier2/baselines.py [--out-root results/tier2/final]

Inputs:  data/processed/tier2/provisions_v3/provisions.csv (all provisions, with score_bm25),
         data/processed/tier2/split_v1/test/validation_inputs/{calibration,counterfactuals,controls_irrelevant,
         v5_sample}.csv, results/tier2/method_runs/rules/scores_rules.csv,
         results/tier2/method_runs/<method>/validation_report/validation_summary.csv (the six methods)
Outputs: results/tier2/final/baseline_<name>/ (scores in the shared format on all provisions and all validation
         inputs, validation_report/ on the TEST side, index/), for name in constant, bm25_rank, random
Seed:    0 (random baseline: one generator per row, seeded by [0, crc32(provision_id|dimension)])
"""
from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from tier2 import check_runner as C
from tier2.format_check import SCORE_COLUMNS
from tier2.m1_rules import SENT, MAX_EVIDENCE_WORDS

SEED = 0
P_RELEVANT = 0.35
AXES = ["strength", "breadth", "enforcement"]
RULES = C.REPO / "results/tier2/method_runs/rules/scores_rules.csv"
SIX = {"rules": "rules", "qwen": "qwen", "nli": "nli", "llama": "llama_try5", "mistral": "mistral", "m3": "ws_validation"}


def first_sentence(text: str) -> str:
    """First sentence of the provision (M1's splitter), at most 40 words: valid evidence under the V2 rule."""
    sents = [s for s in SENT.split(" ".join(text.split())) if s.strip()] or [text]
    return " ".join(sents[0].split()[:MAX_EVIDENCE_WORDS])


def rows(prov: pd.DataFrame, name: str, relevant, levels: pd.DataFrame) -> pd.DataFrame:
    """Shared-format scores from a relevance vector and a (strength, breadth, enforcement) frame."""
    df = pd.DataFrame({"provision_id": prov.provision_id, "dimension": prov.dimension, "method": name,
                       "relevant": np.asarray(relevant, dtype=bool)})
    for a in AXES:  # format rule: not relevant -> all axes 0
        df[a] = np.where(df.relevant, levels[a].to_numpy(), 0).astype(int)
    df["enforcement_text"] = df.enforcement
    df["enforcement_source"] = "text"
    ev = prov.text_en.map(first_sentence)
    df["evidence_strength"] = np.where(df.strength > 0, ev, "")
    df["evidence_breadth"] = np.where(df.breadth > 0, ev, "")
    df["evidence_enforcement"] = np.where(df.enforcement_text > 0, ev, "")
    df["confidence"] = "low"
    df["notes"] = f"baseline {name}"
    return df[SCORE_COLUMNS]


def constant_levels() -> dict:
    """Most frequent level of each axis among the rules' relevant rows."""
    r = pd.read_csv(RULES, keep_default_na=False)
    r = r[r.relevant.astype(str) == "True"]
    return {a: int(r[a].value_counts().idxmax()) for a in AXES}


def constant(prov: pd.DataFrame, lv: dict) -> pd.DataFrame:
    """Every row relevant with the constant levels."""
    return rows(prov, "constant", [True] * len(prov), pd.DataFrame({a: [lv[a]] * len(prov) for a in AXES}))


def bm25_ranks() -> dict:
    """(provision_id, dimension) -> BM25 rank within its text x dimension (1 = best), from provisions.csv."""
    p = pd.read_csv(C.PROVISIONS, keep_default_na=False)
    p["r"] = p.groupby(["instrument_id", "dimension"]).score_bm25.rank(ascending=False, method="first")
    return {(a, d): int(r) for a, d, r in zip(p.provision_id, p.dimension, p.r)}


def bm25_rank(prov: pd.DataFrame, ranks: dict) -> pd.DataFrame:
    """Top 2 by BM25 relevant; level 3 for rank 1, 2 for rank 2 on every axis."""
    original = prov.provision_id.str.replace(r"__CF\d+$", "", regex=True)  # an edit keeps its provision's rank
    r = pd.Series([ranks.get((p, d), 99) for p, d in zip(original, prov.dimension)])
    level = r.map({1: 3, 2: 2}).fillna(0).astype(int)
    return rows(prov, "bm25_rank", r <= 2, pd.DataFrame({a: level for a in AXES}))


def random_scores(prov: pd.DataFrame) -> pd.DataFrame:
    """Relevant with probability 0.35, axes uniform 0-3; one generator per row, seeded by (0, crc32 of its key)."""
    draws = []
    for p, d in zip(prov.provision_id, prov.dimension):
        g = np.random.default_rng([SEED, zlib.crc32(f"{p}|{d}".encode())])
        draws.append([g.random() < P_RELEVANT, *g.integers(0, 4, size=3)])
    d = pd.DataFrame(draws, columns=["relevant"] + AXES)
    return rows(prov, "random", d.relevant, d[AXES])


def six_methods() -> dict:
    """Checks passed by the six methods (their existing validation_report/)."""
    return {m: C.passed(pd.read_csv(C.REPO / f"results/tier2/method_runs/{f}/validation_report/validation_summary.csv",
                                    keep_default_na=False)) for m, f in SIX.items()}


def main():
    """Build, validate and index the three baselines; print the checks-passed table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=C.REPO / "results/tier2/final")
    a = ap.parse_args()
    lv, ranks = constant_levels(), bm25_ranks()
    print("constant levels (most frequent among the rules' relevant rows):", lv)
    makers = {"constant": lambda p: constant(p, lv), "bm25_rank": lambda p: bm25_rank(p, ranks),
              "random": random_scores}
    table = six_methods()
    for name, make in makers.items():
        folder = a.out_root / f"baseline_{name}"
        C.write_scores(folder, name, make)
        s = C.validate(folder, name)
        C.index(folder, name)
        table[f"baseline {name}"] = C.passed(s)
        failed = s[s["pass"].astype(str) == "False"]
        print(f"\n{name}: failed checks\n" + failed[["check", "metric", "value"]].to_string(index=False))
    print("\nchecks passed (TEST side):")
    print(pd.Series(table, name="checks passed").to_string())


if __name__ == "__main__":
    main()

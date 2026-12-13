"""Count units and words of each Tier 1 corpus, per genre, bloc and text (task B3).

B3. Corpus counts: units and words per corpus, per origin (genre, bloc) and per text.

    python scripts/tier1/corpus_stats.py --out results/tier1/corpus_stats.csv \\
        --corpus laws=data/processed/tier1/rebuild/laws/corpus.csv \\
        --corpus laws_with_headings=data/processed/m3/laws/corpus.csv \\
        --corpus abstracts=data/processed/tier1/rebuild/abstracts/corpus.csv \\
        --corpus all=data/processed/tier1/rebuild/all/corpus.csv

One row per (corpus, level, group): level = corpus | genre | bloc | source. A second file
<out>_by_text.csv keeps only the law texts (level = source) with their bloc, for the report table.

Inputs:  the corpus.csv files given with --corpus
Outputs: <out> (default results/tier1/corpus_stats.csv), <out>_by_text.csv, <out>.command.json
Seed:    not random
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from common import out_file, write_run_info


def counts(df: pd.DataFrame, corpus: str) -> pd.DataFrame:
    """Return one row per (level, group) of a corpus with its units, words and texts."""
    if "n_words" not in df:
        df = df.assign(n_words=df.text.str.split().str.len())
    rows = []
    levels = [("corpus", None)] + [(c, c) for c in ("genre", "bloc", "source") if c in df.columns]
    for level, col in levels:
        groups = [("all", df)] if col is None else list(df.groupby(col, sort=True))
        for g, d in groups:
            rows.append({"corpus": corpus, "level": level, "group": g, "units": len(d),
                         "share_units": round(len(d) / len(df), 4), "words": int(d.n_words.sum()),
                         "mean_words": round(d.n_words.mean(), 1), "median_words": float(d.n_words.median()),
                         "texts": d.source.nunique() if "source" in d else None})
    return pd.DataFrame(rows)


def main():
    """Count every --corpus and write the full table and the per-text table of the law texts."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", action="append", required=True, help="NAME=path/to/corpus.csv (repeat)")
    ap.add_argument("--out", type=Path, default=Path("results/tier1/corpus_stats.csv"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    tables = []
    for spec in a.corpus:
        name, path = spec.split("=", 1)
        tables.append(counts(pd.read_csv(path), name))
    t = pd.concat(tables, ignore_index=True)
    t.to_csv(out_file(a.out, a.force), index=False)
    by_text = t[(t.level == "source")]
    laws = []
    for spec in a.corpus:
        name, path = spec.split("=", 1)
        df = pd.read_csv(path, usecols=lambda c: c in {"source", "bloc", "genre"})
        if "genre" in df:
            df = df[df.genre == "law"]
        laws.append(df.drop_duplicates("source").assign(corpus=name)[["corpus", "source", "bloc"]])
    by_text = by_text.merge(pd.concat(laws), left_on=["corpus", "group"], right_on=["corpus", "source"])
    by_text = by_text[["corpus", "bloc", "group", "units", "words", "mean_words", "median_words"]].rename(
        columns={"group": "text"}).sort_values(["corpus", "bloc", "units"], ascending=[True, True, False])
    by_text.to_csv(out_file(a.out.with_name(a.out.stem + "_by_text.csv"), a.force), index=False)
    write_run_info(a.out, sys.argv)
    print(t[t.level.isin(["corpus", "genre", "bloc"])].to_string(index=False))


if __name__ == "__main__":
    main()

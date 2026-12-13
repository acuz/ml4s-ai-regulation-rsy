"""V13 expert spot-check: compare Angelo's scores on the 35-item sample with the six methods.

    PYTHONPATH=src python scripts/tier2/v13_compare.py \
        [--sheet results/tier2/final/v13_sample/v13_sheet_v2_codified.xlsx] \
        [--key results/tier2/final/v13_sample/v13_key.csv] [--out results/tier2/final/v13]

The sample is stratified on the risky cases (see results/tier2/final/v13_sample/v13_README.md), so the numbers describe
those cases, not the accuracy of a method on all provisions; the protocol reports V13 with no threshold.
Conventions, fixed before looking at the method scores:
- relevance: expert "yes" / "no" against each method's `relevant`;
- axes: as in V1, a row judged not relevant has 0 on every axis. Two views: (a) rows that the expert AND the
  method judge relevant, (b) all rows with that convention;
- items whose answer is inconsistent are left out of the axis comparisons (kept for relevance): item 12 (expert
  "no" but scores given) and item 13 (expert "yes" but no scores);
- LLM majority (stratum E) = the value given by at least 2 of qwen, llama, mistral; no majority -> not used.
Outputs contain no law text (only ids, dimensions, strata and scores), so they can be committed. Deterministic.

Inputs:  --sheet (expert's codified sheet), --key (item key, rebuilt by scripts/tier2/make_v13_key.py)
Outputs: <out>/v13_items.csv, <out>/v13_agreement.csv, <out>/v13_by_stratum.csv, <out>/v13_disagreement_axis.csv
         (default <out> = results/tier2/final/v13)
Seed:    deterministic
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from tier2.v13 import (EXCLUDED_FROM_AXES, REPO, SAMPLE, agreement, by_stratum, disagreement_axis, items_table,
                       llm_majority, load)


def main():
    """Compute the tables, refuse to overwrite, write them and print the main numbers."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", type=Path, default=SAMPLE / "v13_sheet_v2_codified.xlsx")
    ap.add_argument("--key", type=Path, default=SAMPLE / "v13_key.csv")
    ap.add_argument("--out", type=Path, default=REPO / "results/tier2/final/v13")
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: not overwritten")
    d = llm_majority(load(a.sheet, a.key))
    tables = {"v13_items.csv": items_table(d), "v13_agreement.csv": agreement(d),
              "v13_by_stratum.csv": by_stratum(d), "v13_disagreement_axis.csv": disagreement_axis(d)}
    a.out.mkdir(parents=True)
    for name, t in tables.items():
        t.round(3).to_csv(a.out / name, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        for name in ("v13_agreement.csv", "v13_by_stratum.csv", "v13_disagreement_axis.csv"):
            print(f"\n{name}\n{tables[name].round(2).to_string(index=False)}")
    print(f"\nwritten to {a.out}; items excluded from the axes: {EXCLUDED_FROM_AXES}")


if __name__ == "__main__":
    main()

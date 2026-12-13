"""Rebuild the V13 key (results/tier2/final/v13_sample/v13_key.csv) from the committed item table.

This lets V13 be recomputed from the repository with the expert's sheet.

The key holds, per item of the expert's sheet: the ids (provision, text, jurisdiction, dimension), the stratum the
item was drawn from, and the frozen scores of the six methods at drawing time. src/tier2/v13.py joins it with the
sheet on `item`. The original key was kept out of git; every column it needs is in results/tier2/final/v13/v13_items.csv
(written by scripts/tier2/v13_compare.py from that key), apart from two law-text columns that v13.load() drops.
The columns computed from the sheet (expert answers, items left out of the axes, LLM majority) are not copied.

    PYTHONPATH=src python scripts/tier2/make_v13_key.py [--items results/tier2/final/v13/v13_items.csv] \
        [--out results/tier2/final/v13_sample/v13_key.csv]
Check: scripts/tier2/v13_compare.py with the sheet and this key gives results/tier2/final/v13/ again (identical files).

Inputs:  --items (default results/tier2/final/v13/v13_items.csv)
Outputs: --out (default results/tier2/final/v13_sample/v13_key.csv)
Seed:    not random
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from tier2.v13 import REPO, SAMPLE

FROM_SHEET = ("axes_used", "excluded_reason")   # recomputed by v13.load()


def key_columns(items: pd.DataFrame) -> list[str]:
    """Item table columns that come from the key: everything but the expert's answers and what is derived from them."""
    return [c for c in items.columns
            if not c.startswith(("expert_", "majority_")) and c not in FROM_SHEET]


def main() -> None:
    """Keep the key columns of the item table and write them as the V13 key (never overwrites)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", type=Path, default=REPO / "results/tier2/final/v13/v13_items.csv")
    ap.add_argument("--out", type=Path, default=SAMPLE / "v13_key.csv")
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: not overwritten")
    items = pd.read_csv(a.items)
    key = items[key_columns(items)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    key.to_csv(a.out, index=False)
    print(f"{len(key)} items, {len(key.columns)} columns -> {a.out}")


if __name__ == "__main__":
    main()

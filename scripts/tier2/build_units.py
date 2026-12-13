"""Cut every Tier 2 instrument into provisions (Tier 1 units, full text, no cap).

The cut is the one Tier 1 used for its units (tier2.units.build_units, which reuses data.units_of), but on the
full text: there is no 30,000-word cap on a text, and each unit still has at most 250 words. The script refuses
to overwrite an existing file and prints, per text, the number of provisions, words and the language.

    .venv/bin/python scripts/tier2/build_units.py --out data/processed/tier2/units/units.csv

Inputs:  the Tier 2 instruments listed in docs/tier2/codebook.yaml (texts read through the Tier 1 sources)
Outputs: --out (one row per provision, e.g. data/processed/tier2/units/units.csv)
Seed:    not random
"""
import argparse
import sys
from pathlib import Path

from tier2.units import build_units


def main() -> None:
    """Build the provisions table and write it to --out (never overwrites an existing file)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        sys.exit(f"{args.out} exists: not overwritten (choose a new path)")

    df = build_units()
    assert df.provision_id.is_unique
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.groupby("instrument_id").agg(n=("provision_id", "size"), words=("n_words", "sum"), lang=("language", "first")).to_string())
    print(f"{len(df)} provisions -> {args.out}")


if __name__ == "__main__":
    main()

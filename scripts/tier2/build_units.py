"""Cut every Tier 2 instrument into provisions (Tier 1 units, full text, no cap).

    .venv/bin/python scripts/tier2/build_units.py --out data/processed/tier2/units/units.csv
"""
import argparse
import sys
from pathlib import Path

from tier2.units import build_units


def main() -> None:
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

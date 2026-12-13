"""Build the V10 input where text_en and text_original cover the same content (codebook changelog 2026-12-07).

For the non-English rows of provisions.csv,
text_original is the whole original segment(s) the provision was translated from, so it holds more than
text_en (2-5 times longer). This writes the same rows with text_en replaced by the English translation of the
SAME segment(s) (Tier 1 translations, data/processed/translations/<source>.jsonl, field "english").
Scoring text_en of this file and text_original of provisions.csv compares the same content in two languages.

    .venv/bin/python scripts/tier2/make_v10_segments.py \
        --provisions data/processed/tier2/provisions_v3/provisions.csv \
        --out data/processed/tier2/v10_segments/provisions_v10.csv

Output: same columns as provisions.csv (text_en = English segment), plus text_en_provision (the old text_en).
Refuses to overwrite. Checks that the rebuilt text_en and text_original equal those of provisions.csv.

Inputs:  --provisions (provisions.csv), the Tier 2 instrument texts (via docs/tier2/codebook.yaml and the Tier 1
         sources), data/processed/translations/<source>.jsonl
Outputs: --out (non-English rows only, e.g. data/processed/tier2/v10_segments/provisions_v10.csv)
Seed:    not random
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from data import TRANSLATIONS, english_blocks
from tier2.instruments import instruments
from tier2.units import units_with_blocks


def english_segments() -> dict[str, tuple[str, str, str]]:
    """provision_id -> (text_en of the provision, original segment(s), English of the same segment(s)).
    Same loop and numbering as tier2.units.build_units."""
    out = {}
    for ins in instruments():
        src = ins["source"]
        if src.lang == "en":
            continue
        blocks = english_blocks(src)
        recs = [json.loads(line) for line in (TRANSLATIONS / f"{src.id}.jsonl").open()]
        seg_of_block = [r["segment"] for r in recs for ln in r["english"].split("\n") if ln.strip()]
        assert len(seg_of_block) == len(blocks), src.id
        seen, n = set(), 0
        for text, ix in units_with_blocks(blocks):
            if text in seen:
                continue
            seen.add(text)
            n += 1
            segs = list(dict.fromkeys(seg_of_block[i] for i in ix))
            out[f"{ins['id']}_p{n:04d}"] = (text, "\n".join(recs[s]["source"] for s in segs),
                                           "\n".join(recs[s]["english"].strip() for s in segs))
    return out


if __name__ == "__main__":
    # no main() function: the command-line part of the script runs here
    ap = argparse.ArgumentParser()
    ap.add_argument("--provisions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: not overwritten")
    p = pd.read_csv(a.provisions, keep_default_na=False)
    p = p[p.language != "en"].copy()
    seg = english_segments()
    missing = set(p.provision_id) - set(seg)
    assert not missing, f"{len(missing)} provisions not rebuilt: {sorted(missing)[:5]}"
    bad_en = [i for i, t in zip(p.provision_id, p.text_en) if seg[i][0] != t]
    bad_or = [i for i, t in zip(p.provision_id, p.text_original) if seg[i][1] != t]
    assert not bad_en and not bad_or, f"text_en differs: {bad_en[:5]}; text_original differs: {bad_or[:5]}"
    p["text_en_provision"] = p.text_en
    p["text_en"] = p.provision_id.map(lambda i: seg[i][2])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    p.to_csv(a.out, index=False)
    r = (p.text_en.str.len() / p.text_en_provision.str.len())
    print(f"{len(p)} rows -> {a.out}; English segment / English provision length: median {r.median():.1f}, "
          f"min {r.min():.1f}")

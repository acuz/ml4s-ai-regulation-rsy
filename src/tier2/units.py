"""Split each Tier 2 instrument into provisions, exactly as Tier 1 cut its units (data.units_of),
but on the full text (no 30,000-word cap) and keeping, for translated texts, the original segment(s).

build_units() returns one row per provision; units_with_blocks() reproduces data.units_of while tracking which
text blocks each unit comes from, and block_segments() maps those blocks back to the original-language segments.
"""
from __future__ import annotations

import json

import pandas as pd

from tier2.instruments import instruments
from data import MAX_WORDS, MIN_WORDS, SKIP, TRANSLATIONS, english_blocks, strip_heading, units_of


def units_with_blocks(blocks: list[str]) -> list[tuple[str, list[int]]]:
    """Same output as data.units_of, plus the indices of the blocks each unit was built from."""
    units, cur, idx = [], [], []
    for i, b in enumerate(blocks):
        if SKIP.search(b):
            continue
        b = strip_heading(b)
        if not b:
            continue
        cur.append(b)
        idx.append(i)
        if len(" ".join(cur).split()) >= MIN_WORDS:
            units.append((" ".join(cur), idx))
            cur, idx = [], []
    out = [(" ".join(w[k:k + MAX_WORDS]), ix) for u, ix in units for w in [u.split()] for k in range(0, len(w), MAX_WORDS)]
    # safety net: Tier 2 must cut provisions exactly like Tier 1, so fail loudly if the two codes ever differ
    assert [u for u, _ in out] == units_of(blocks), "drifted from data.units_of"
    return out


def block_segments(source_id: str, n_blocks: int) -> tuple[list[int], list[str]]:
    """For a translated text: segment index of each English block, and the original text of each segment."""
    recs = [json.loads(line) for line in (TRANSLATIONS / f"{source_id}.jsonl").open()]
    seg_of_block = [r["segment"] for r in recs for ln in r["english"].split("\n") if ln.strip()]
    if len(seg_of_block) != n_blocks:
        raise ValueError(f"{source_id}: {len(seg_of_block)} translated lines vs {n_blocks} English blocks")
    return seg_of_block, [r["source"] for r in recs]


def build_units() -> pd.DataFrame:
    """One row per provision of every codebook instrument (full text, headings removed)."""
    rows = []
    for ins in instruments():
        src = ins["source"]
        blocks = english_blocks(src)
        if blocks is None:
            raise FileNotFoundError(f"{ins['id']}: no English text for {src.id}")
        seg_of_block, originals = block_segments(src.id, len(blocks)) if src.lang != "en" else (None, None)
        seen = set()
        n = 0
        for text, ix in units_with_blocks(blocks):
            if text in seen:  # duplicate paragraph inside one instrument: keep the first
                continue
            seen.add(text)
            n += 1
            orig = ""
            if seg_of_block is not None:
                segs = list(dict.fromkeys(seg_of_block[i] for i in ix))
                orig = "\n".join(originals[s] for s in segs)
            rows.append({"provision_id": f"{ins['id']}_p{n:04d}", "instrument_id": ins["id"],
                         "jurisdiction": ins["jurisdiction"], "tier1_source": src.id,
                         "language": src.lang, "text_en": text, "text_original": orig,
                         "n_words": len(text.split())})
    return pd.DataFrame(rows)

"""V10 original vs translation (validation_protocol.tex): compare scores on text_original with scores on text_en.

This is done for the five non-English texts. Krippendorff's alpha (ordinal) per axis, as V5 in validate.py,
threshold 0.67; plus the list of provisions whose strength differs.

    python scripts/tier2/v10_originals.py --scores results/tier2/method_runs/qwen/scores_qwen.csv \
        --original results/tier2/method_runs/qwen/scores_qwen_original.csv --out results/tier2/method_runs/qwen/validation_report

Writes v10_summary.csv and v10_strength_differs.csv in --out (refuses to overwrite).
--rows (optional): a provisions.csv whose (provision_id, dimension) rows are kept, e.g. the test side of the split.

Inputs:  --scores (scores on text_en), --original (scores on text_original), optionally --rows
Outputs: <out>/v10_summary.csv, <out>/v10_strength_differs.csv (only printed when --out is not given)
Seed:    not random
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from tier2.validate import alpha


AXES = ("strength", "breadth", "enforcement")
KEY = ["provision_id", "dimension"]


def v10(scores: Path, original: Path, rows: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the V10 summary rows (alpha per axis, share of same relevance) and the rows whose strength differs."""
    o = pd.read_csv(original, keep_default_na=False)
    e = pd.read_csv(scores, keep_default_na=False)
    m = o.merge(e, on=KEY, suffixes=("_orig", "_en"))
    assert len(m) == len(o), f"{len(o) - len(m)} original rows have no English score"
    if rows:
        m = m.merge(pd.read_csv(rows, keep_default_na=False)[KEY])
    method = str(o["method"].iloc[0]) if "method" in o else ""
    lang = m.provision_id.str.split("_").str[0]  # prefix of the instrument id (e.g. IT, CN), not a language code
    out = []
    for ax in AXES:
        a = alpha(m[f"{ax}_orig"].astype(int).values, m[f"{ax}_en"].astype(int).values)
        out.append((method, "V10", f"alpha {ax} original vs English (n={len(m)})", round(a, 4), ">= 0.67", a >= 0.67))
    same_rel = (m.relevant_orig.astype(str).str.lower() == m.relevant_en.astype(str).str.lower()).mean()
    out.append((method, "V10", f"same relevance judgement (n={len(m)})", round(same_rel, 4), "info", ""))
    summary = pd.DataFrame(out, columns=["method", "check", "metric", "value", "threshold", "pass"])
    diff = m[m.strength_orig.astype(int) != m.strength_en.astype(int)][
        KEY + ["strength_orig", "strength_en", "evidence_strength_orig", "evidence_strength_en"]]
    return summary, diff.assign(jurisdiction_prefix=lang[diff.index])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--rows", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    s, d = v10(a.scores, a.original, a.rows)
    print(s.to_string(index=False))
    print(f"strength differs on {len(d)} rows")
    if a.out:
        outputs = {a.out / "v10_summary.csv": s, a.out / "v10_strength_differs.csv": d}
        for f in outputs:                     # check both before writing either, so a stop leaves no partial output
            if f.exists():
                raise SystemExit(f"{f} exists: not overwritten")
        a.out.mkdir(parents=True, exist_ok=True)
        for f, df in outputs.items():
            df.to_csv(f, index=False)
        print("->", a.out)

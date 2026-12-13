"""M1 rules -> scores_rules.csv (one row per provision x dimension of the input file, English text only).

The rules (src/tier2/m1_rules.py) use the switches of the chosen scoring version (v3 final or v2 frozen). The
output is checked against the shared score format before it is written.

    .venv/bin/python scripts/tier2/run_m1.py --provisions data/processed/tier2/dev_sample_v2/dev_sample.csv \
        --out data/processed/tier2/m1_dev/scores_rules.csv --report
--report: agreement with the codebook calibration examples, distribution of scores, most frequent cues.

Inputs:  --provisions (columns of provisions.csv), docs/tier2/codebook.yaml (lexicons, calibration examples)
Outputs: --out (scores in the shared format)
Seed:    deterministic
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from tier2.format_check import SCORE_COLUMNS, check_scores
from tier2.m1_rules import M1
from tier2.scoring_version import VERSIONS, m1_switches, set_version


def main() -> None:
    """Score every row of --provisions with M1, write the scores and optionally print the report."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--provisions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--version", choices=VERSIONS, help="M1 rules: v3 (tier2/scoring_version.py M1_V3, final) or v2 (frozen rules v2); default TIER2_VERSION, else v3")
    args = ap.parse_args()
    print('scoring version:', set_version(args.version))
    if args.out.exists():
        sys.exit(f"{args.out} exists: not overwritten (choose a new path)")

    m1 = M1(**m1_switches())
    prov = pd.read_csv(args.provisions, keep_default_na=False)
    rows = [{"provision_id": r.provision_id, "dimension": r.dimension, "method": "rules",
             **m1.score(r.text_en, r.dimension, r.instrument_id)} for r in prov.itertuples()]
    scores = pd.DataFrame(rows)[SCORE_COLUMNS]

    problems = check_scores(scores, prov)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.out, index=False)
    print("format check:", "; ".join(problems) or "OK")
    print(f"{len(scores)} rows -> {args.out}")

    if args.report:
        ok = n = 0
        for ex in m1.cb["examples_calibration"]:
            got = m1.score(ex["text"], ex["dimension"], "NONE")
            for a in ("strength", "breadth"):
                n += 1
                ok += got[a] == ex["gold"][a]
            n += 1
            ok += got["enforcement_text"] == ex["gold"]["enforcement"]
            print(f"  {ex['dimension']} gold S{ex['gold']['strength']} B{ex['gold']['breadth']} E{ex['gold']['enforcement']}"
                  f"  got S{got['strength']} B{got['breadth']} E{got['enforcement_text']}  {ex['text'][:60]}")
        print(f"calibration examples: {ok}/{n} axis scores agree")
        print("relevant share:", scores.relevant.mean().round(2), "| confidence:", scores.confidence.value_counts().to_dict())
        for a in ("strength", "breadth", "enforcement_text", "enforcement"):
            print(f"  {a}:", scores[a].value_counts().sort_index().to_dict())
        print("  enforcement_source:", scores.enforcement_source.value_counts().to_dict())
        cues = Counter()
        for t in prov.text_en.str.lower():
            for lex in ("modal_strong", "modal_prohibition", "modal_soft", "enforcement_fine", "enforcement_order",
                        "enforcement_supervision", "scope_sector", "scope_category", "authority_subject"):
                for w in {w for w, _ in m1.has(t, lex)}:
                    cues[f"{lex}:{w}"] += 1
        print("most frequent cues (provisions containing them):")
        for c, k in cues.most_common(30):
            print(f"  {k:3d} {c}")


if __name__ == "__main__":
    main()

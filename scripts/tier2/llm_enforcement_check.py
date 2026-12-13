"""Check that `enforcement_text` in an LLM scores file is the model's own answer, and where `enforcement` comes from.

Reads the raw answers the LLM returned (the run's cache, one JSON line per provision x dimension) and the scores
file built from them, and writes three small tables:
  enforcement_check_summary.csv   rows, keys matched, rows where enforcement_text differs from the raw answer
  enforcement_levels.csv          number of rows per level: raw answer, enforcement_text, enforcement (final)
  enforcement_source.csv          final enforcement > 0, split by enforcement_source (text = the model, law = the
                                  instrument's general enforcement level, codebook enforcement.law_level_backstop)
Standard library only, no GPU. Never overwrites an existing --out folder.

    python scripts/tier2/llm_enforcement_check.py \
        --cache results/tier2/method_runs/llama_try5/raw_answers/scores_llama.cache.jsonl \
        --scores results/tier2/method_runs/llama_try5/scores_llama.csv \
        --out results/tier2/method_runs/llama_try5/enforcement_check

Inputs:  --cache (raw LLM answers, *.cache.jsonl), --scores (scores file in the shared format)
Outputs: <out>/enforcement_check_summary.csv, <out>/enforcement_levels.csv, <out>/enforcement_source.csv,
         <out>/command.json
Seed:    not random
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path


def raw_enforcement(rec: dict):
    """Enforcement level as the model wrote it (the raw JSON text, before any check); None if not parseable."""
    try:
        value = json.loads(rec["raw"]).get("enforcement")
        return int(value)
    except (ValueError, TypeError, AttributeError, KeyError):
        return None


def load(cache: Path, scores_path: Path) -> tuple[dict, dict]:
    """Return (raw enforcement per (provision, dimension) from the cache, score row per key from the scores file)."""
    raw = {}
    with open(cache, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            raw[(rec["provision_id"], rec["dimension"])] = raw_enforcement(rec)
    with open(scores_path, encoding="utf-8", newline="") as f:
        scores = {(r["provision_id"], r["dimension"]): r for r in csv.DictReader(f)}
    return raw, scores


def tables(raw: dict, scores: dict) -> dict[str, list[dict]]:
    """Build the three tables: summary counts, level counts per column, and enforcement sources of levels > 0."""
    keys = sorted(set(raw) & set(scores))
    differs = [k for k in keys if raw[k] is not None and raw[k] != int(scores[k]["enforcement_text"])]
    unparsed = [k for k in keys if raw[k] is None]
    summary = [{"rows_cache": len(raw), "rows_scores": len(scores), "rows_matched": len(keys),
                "rows_raw_not_parseable": len(unparsed),
                "rows_enforcement_text_differs_from_raw": len(differs)}]
    levels = []
    for name, get in [("raw_answer", lambda k: raw[k]),
                      ("enforcement_text", lambda k: int(scores[k]["enforcement_text"])),
                      ("enforcement_final", lambda k: int(scores[k]["enforcement"]))]:
        counts = collections.Counter(get(k) for k in keys)
        levels.append({"column": name, **{f"level_{lv}": counts.get(lv, 0) for lv in range(4)},
                       "not_parseable": counts.get(None, 0)})
    source = collections.Counter(scores[k]["enforcement_source"] for k in keys if int(scores[k]["enforcement"]) > 0)
    sources = [{"enforcement_source": s, "rows_enforcement_above_0": n} for s, n in sorted(source.items())]
    return {"enforcement_check_summary": summary, "enforcement_levels": levels, "enforcement_source": sources}


def write(out: Path, tabs: dict[str, list[dict]]) -> None:
    """Write each table as <out>/<name>.csv, plus command.json with the command line."""
    out.mkdir(parents=True)
    for name, rows in tabs.items():
        with open(out / f"{name}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")   # same bytes on every OS
            w.writeheader()
            w.writerows(rows)
    (out / "command.json").write_text(json.dumps({"command": "python " + " ".join(sys.argv)}, indent=1))


def main():
    """Compare the raw enforcement answers with the scores file and write the three tables and command.json."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, required=True, help="raw answers of the run (*.cache.jsonl)")
    ap.add_argument("--scores", type=Path, required=True, help="scores file in the shared format")
    ap.add_argument("--out", type=Path, required=True, help="new folder for the three tables")
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: not overwritten (choose a new --out)")
    tabs = tables(*load(a.cache, a.scores))
    write(a.out, tabs)
    print(json.dumps(tabs["enforcement_check_summary"][0]), "\n", tabs["enforcement_levels"], "\n",
          tabs["enforcement_source"])


if __name__ == "__main__":
    main()

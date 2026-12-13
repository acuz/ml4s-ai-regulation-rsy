"""Copy the Tier 1 LLM outputs of a saved CRR run into results/, with the model tag and a SHA-256 manifest (task B7).

B7. Save the Tier 1 LLM outputs of a run in results/, with the exact Ollama model tag.

Copies, from a saved CRR run (e.g. data/processed/m3/laws_nohead/):
  rounds/<cfg>/_cache/read_seed*.json   the rules read by the LLM in each cluster (raw answers)
  rounds/<cfg>/r0|rc|r1/seed*/          dimensions.json (merged dimensions) and meta.json
  rounds/<cfg>/rc/consensus_rules.json  the consensus rules
  tokens.jsonl                          the LLM call log (tokens, times), if present
and converts each labels.npy to labels.csv (unit_id, dimension, dimension_label). review.md files hold
example paragraphs of the laws: they are copied only with --with-review-md.
MANIFEST.csv lists every file with its size and SHA-256; model.json records the model tag.

    ollama show qwen2.5:7b > ollama_show.txt; ollama list > ollama_list.txt   # on the machine that ran it
    python scripts/tier1/export_llm_outputs.py --run data/processed/m3/laws_nohead --cfg mpnet_kmeans_k12 \\
        --ollama-tag "qwen2.5:7b" --ollama-info ollama_list.txt ollama_show.txt \\
        --out results/tier1/m3/llm_outputs/laws_nohead

Inputs:  <run>/corpus.csv, every file under <run>/rounds/<cfg>/, <run>/tokens.jsonl, the --ollama-info files
Outputs: <out>/rounds/... (copies, labels.csv), <out>/tokens.jsonl, <out>/model.json, <out>/MANIFEST.csv,
         <out>/command.json
Seed:    not random
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import sha256, write_run_info


def main():
    """Copy the run's LLM outputs to an empty --out, convert labels.npy to CSV, and write model.json and the manifest."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--cfg", default="mpnet_kmeans_k12")
    ap.add_argument("--ollama-tag", required=True, help='e.g. "qwen2.5:7b" (as pulled)')
    ap.add_argument("--ollama-info", nargs="*", type=Path, default=[],
                    help="text files with the output of `ollama list` / `ollama show <model>` (digest)")
    ap.add_argument("--with-review-md", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        sys.exit(f"{a.out} is not empty: not overwritten (choose a new --out)")
    src = a.run / "rounds" / a.cfg
    if not src.exists():
        sys.exit(f"no rounds in {src}")
    units = pd.read_csv(a.run / "corpus.csv", usecols=["unit_id"])
    copied = []
    for p in sorted(src.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(src)
        dest = a.out / "rounds" / rel
        if p.suffix == ".npy" and p.name == "labels.npy":
            lab = np.load(p)
            dims_file = p.parent / "dimensions.json"
            names = [d.get("label") for d in json.loads(dims_file.read_text())] if dims_file.exists() else []
            ids = sorted(set(lab.tolist()) - {-1})
            # labels index the merged list before low-support dimensions were dropped (see notebooks/gpu/tier1_pipeline.ipynb)
            name_of = dict(zip(ids, names)) if len(ids) == len(names) else {}
            dest = dest.with_suffix(".csv")
            dest.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"unit_id": units.unit_id, "dimension": lab,
                          "dimension_label": [name_of.get(int(x), "") for x in lab]}).to_csv(dest, index=False)
        elif p.suffix in {".json", ".jsonl", ".txt", ".csv"} or (p.name == "review.md" and a.with_review_md):
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
        else:
            continue
        copied.append(dest)
    log = a.run / "tokens.jsonl"
    if log.exists():
        shutil.copy2(log, a.out / "tokens.jsonl")
        copied.append(a.out / "tokens.jsonl")
    info = {"llm": a.ollama_tag, "runtime": "Ollama", "temperature": 0, "run": a.run.as_posix(), "config": a.cfg,
            "ollama_info": {p.name: p.read_text() for p in a.ollama_info}}
    if not a.ollama_info:
        print("warning: no `ollama list` / `ollama show` output given: the model digest is not recorded")
    (a.out / "model.json").write_text(json.dumps(info, indent=1))
    pd.DataFrame([{"file": p.relative_to(a.out).as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p)}
                  for p in copied]).to_csv(a.out / "MANIFEST.csv", index=False)
    write_run_info(a.out, sys.argv)
    print(f"{len(copied)} files -> {a.out}")


if __name__ == "__main__":
    main()

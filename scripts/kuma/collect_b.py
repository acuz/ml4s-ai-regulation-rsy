"""Collect the outputs of person B's cluster jobs into the layout of results/tier2/, then compare with git.

The jobs (scripts/kuma/*.sbatch) never write into results/. This script rebuilds, in a NEW folder (--out), the
folders results/tier2/nli/ and llama_try5/ from the job outputs, with the same steps that made the
committed ones, and then compares every file with the committed file (after normalising line endings: the NLI
writer uses \\r\\n, git stores \\n).

    python scripts/kuma/collect_b.py                         # default inputs below, --out results/tier2_rerun
    python scripts/kuma/collect_b.py --only nli              # one method
    python scripts/kuma/collect_b.py --tier1-rerun results/tier1_rerun   # Tier 1 B3-B7 (b_tier1.sbatch with RES=...)

Steps (each reproduces how the committed files were made):
  nli        scores_nli.csv, scores_nli_original.csv               copied from b_final.sbatch (final_B_rel0.5/)
             scores_nli_v10_segments.csv                           copied from b_v10_segments.sbatch
             validation/, v5/paraphrase/                           rows of the TEST side of split_v1 only
             validation_report/                                    src/tier2/validate.py on the TEST side, then
                                                                   scripts/tier2/v10_originals.py (V10 same content)
  llama_try5 scores, originals, validation/, v5/, validation_report/  copied from b_llama_final.sbatch (already TEST
             side), + V10 as above, + raw_answers/ (the vLLM cache) and enforcement_check/
validation_report_v2/ (all six methods) is made by scripts/tier2/run_validation_all.py (person A, task A1).
Never overwrites: stops if --out/<method> exists.
"""
from __future__ import annotations

import argparse
import io
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T2 = ROOT / "data/processed/tier2"
TEST = T2 / "split_v1/test"
COMMITTED = ROOT / "results/tier2"
KEY = ["provision_id", "dimension"]


def lf_bytes(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def copy_lf(src: Path, dst: Path) -> None:
    """Copy a text file with \\n line endings (the bytes git stores)."""
    if not src.exists():
        sys.exit(f"missing {src}: run the job that makes it first (scripts/kuma/README.md)")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(lf_bytes(src))


def test_side(src: Path, keys_file: Path, dst: Path) -> None:
    """Keep the rows of src whose (provision_id, dimension) are in keys_file, in the order of src."""
    if not src.exists():
        sys.exit(f"missing {src}")
    df = pd.read_csv(io.BytesIO(lf_bytes(src)), keep_default_na=False, dtype=str)
    keys = pd.read_csv(keys_file, keep_default_na=False, dtype=str, usecols=KEY)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.merge(keys, on=KEY, how="inner").to_csv(dst, index=False, lineterminator="\n")


def run(cmd: list[str]) -> None:
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([sys.executable, *map(str, cmd)], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stdout[-2000:] + r.stderr[-3000:])


def v10(out: Path, method: str) -> None:
    run(["scripts/tier2/v10_originals.py", "--scores", out / f"scores_{method}_v10_segments.csv",
         "--original", out / f"scores_{method}_original.csv", "--out", out / "validation_report"])


def collect_nli(src: Path, v10_dir: Path, out: Path) -> None:
    for f in ("scores_nli.csv", "scores_nli_original.csv"):
        copy_lf(src / f, out / f)
    copy_lf(v10_dir / "scores_nli_v10_segments.csv", out / "scores_nli_v10_segments.csv")
    for f in ("calibration", "controls_irrelevant", "counterfactuals"):
        test_side(src / f"validation/scores_{f}.csv", TEST / f"validation_inputs/{f}.csv",
                  out / f"validation/scores_{f}.csv")
    test_side(src / "v5/paraphrase/scores_nli.csv", TEST / "validation_inputs/v5_sample.csv",
              out / "v5/paraphrase/scores_nli.csv")
    tmp = out / "_test_scores_nli.csv"
    test_side(out / "scores_nli.csv", TEST / "provisions.csv", tmp)
    run(["src/tier2/validate.py", "--method", "nli", "--provisions", TEST / "provisions.csv", "--scores", tmp,
         "--inputs", TEST / "validation_inputs", "--input-scores", out / "validation",
         "--rerun-scores", out / "v5/paraphrase/scores_nli.csv", "--out", out / "validation_report"])
    tmp.unlink()
    v10(out, "nli")


def collect_llama(src: Path, v10_dir: Path, out: Path) -> None:
    for f in ("scores_llama.csv", "scores_llama_original.csv"):
        copy_lf(src / "all" / f, out / f)
    for p in sorted((src / "validation_report").glob("*.csv")):
        copy_lf(p, out / "validation_report" / p.name)
    for p in sorted((src / "validation").glob("scores_*.csv")):
        copy_lf(p, out / "validation" / p.name)
    for p in sorted((src / "v5").glob("*/scores_llama.csv")):
        copy_lf(p, out / "v5" / p.parent.name / p.name)
    copy_lf(v10_dir / "scores_llama_v10_segments.csv", out / "scores_llama_v10_segments.csv")
    v10(out, "llama")
    (out / "raw_answers").mkdir(parents=True)
    shutil.copyfile(src / "all/scores_llama.cache.jsonl", out / "raw_answers/scores_llama.cache.jsonl")
    run(["scripts/tier2/llm_enforcement_check.py", "--cache", out / "raw_answers/scores_llama.cache.jsonl",
         "--scores", out / "scores_llama.csv", "--out", out / "enforcement_check"])


def compare(out: Path, committed: Path, only_rerun_files: bool = False) -> int:
    """Print one line per file: same / DIFF / only in the rerun / only in git. Return the number of differences.
    only_rerun_files: compare only the files the rerun made (results/tier1/ also holds person A's files)."""
    new = {p.relative_to(out) for p in out.rglob("*") if p.is_file()}
    old = {p.relative_to(committed) for p in committed.rglob("*") if p.is_file()
           and "validation_report_v2" not in p.parts}                      # made by run_validation_all.py (A1)
    if only_rerun_files:
        old &= new
    bad = 0
    for rel in sorted(new | old, key=str):
        if rel.name == "command.json":
            continue                                                       # holds the paths of the run
        if rel not in old:
            print(f"  only in the rerun   {rel}")
        elif rel not in new:
            print(f"  only in git         {rel}"); bad += 1
        elif lf_bytes(out / rel) == lf_bytes(committed / rel):
            print(f"  same                {rel}")
        else:
            bad += 1
            msg = ""
            if rel.suffix == ".csv":
                a = pd.read_csv(io.BytesIO(lf_bytes(out / rel)), keep_default_na=False, dtype=str)
                b = pd.read_csv(io.BytesIO(lf_bytes(committed / rel)), keep_default_na=False, dtype=str)
                if a.shape == b.shape and list(a.columns) == list(b.columns):
                    msg = f"({int((a.values != b.values).any(axis=1).sum())} of {len(a)} rows differ)"
                else:
                    msg = f"(shape {a.shape} vs {b.shape})"
            print(f"  DIFF                {rel} {msg}")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nli-run", type=Path, default=T2 / "final_B_rel0.5")
    ap.add_argument("--v10-run", type=Path, default=T2 / "v10_segments")
    ap.add_argument("--llama-try5", type=Path, default=T2 / "llm_tries/llama/test/llama_bf16_try5_final")
    ap.add_argument("--out", type=Path, default=ROOT / "results/tier2_rerun")
    ap.add_argument("--only", nargs="+", choices=["nli", "llama_try5"],
                    help="default: both, unless only --tier1-rerun is given")
    ap.add_argument("--tier1-rerun", type=Path, help="results folder of b_tier1.sbatch (RES=...): compare with results/tier1")
    a = ap.parse_args()
    if a.only is None:
        a.only = [] if a.tier1_rerun else ["nli", "llama_try5"]
    if a.out.resolve() == COMMITTED.resolve():
        sys.exit("--out must not be results/tier2 (the committed results are never overwritten)")
    total = 0
    for name in a.only:
        out = a.out / name
        if out.exists():
            sys.exit(f"{out} exists: not overwritten (choose a new --out)")
        print(f"== {name} -> {out}", flush=True)
        if name == "nli":
            collect_nli(a.nli_run, a.v10_run, out)
        else:
            collect_llama(a.llama_try5, a.v10_run, out)
        print(f"== compare {out} with {COMMITTED / name}")
        total += compare(out, COMMITTED / name)
    if a.tier1_rerun:
        print(f"== compare {a.tier1_rerun} with {ROOT / 'results/tier1'} (files of the rerun only)")
        total += compare(a.tier1_rerun, ROOT / "results/tier1", only_rerun_files=True)
        print("  note: m3/llm_outputs/*/MANIFEST.csv and model.json in git were written on Windows (paths with \\);"
              " a rerun writes / (export_llm_outputs.py, 12 Dec): same files, other separators")
    print(f"\n{total} file(s) differ from git" + (": expected for LLM reruns on another GPU or library version; "
          "read the rows above" if total else ": the rerun reproduces the committed files"))


if __name__ == "__main__":
    main()

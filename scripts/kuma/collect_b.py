"""Collect the outputs of person B's cluster jobs into the layout of results/tier2/, then compare with git.

The jobs (scripts/kuma/*.sbatch) never write into results/. This script rebuilds, in a NEW folder (--out), the
folders results/tier2/method_runs/nli/ and llama_try5/ from the job outputs, with the same steps that made the
committed ones, and then compares every file with the committed file (after normalising line endings: the NLI
writer uses \\r\\n, git stores \\n).

    python scripts/kuma/collect_b.py                         # default inputs below, --out results/tier2_rerun
    python scripts/kuma/collect_b.py --only nli              # one method
    python scripts/kuma/collect_b.py --tier1-rerun results/tier1_rerun   # Tier 1 B3-B7 (b_tier1.sbatch with RES=...)
    TIER2_VERSION=v2 python scripts/kuma/collect_b.py --out results/tier2_rerun_v2   # a v2 run (or --version v2)

Scoring version (src/tier2/scoring_version.py; TIER2_VERSION, set by env.sh, or --version; default v3):
  v2  inputs final_B_rel0.5/, llama_bf16_try5_final/, *_v10_segments.csv; compared with results/tier2/method_runs/{nli,llama_try5}/
  v3  inputs with the suffix _v3 (as written by the jobs); compared with Sara's v3 scores
      results/tier2/final/scores/{nli,llama}/ (no originals, V10, raw answers there: listed "only in the rerun")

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
The comparison is also written to a file next to the rerun, to keep with the results:
  <out>/compare_with_git.csv            Tier 2: one row per file (method, file, status, rows differing, rows)
  <tier1-rerun>/compare_with_git.csv    Tier 1, same columns
  + compare_with_git.command.json       the command, the git commit and the scoring version of the comparison

Inputs:  the job outputs in data/processed/tier2/ (final_B_rel0.5[_v3]/, v10_segments/,
         llm_tries/llama/test/llama_bf16_try5_final[_v3]/), split_v1/test/,
         the committed results/tier2/ (and results/tier1/)
Outputs: --out/<method>/ (default results/tier2_rerun/), <out>/compare_with_git.csv and .command.json,
         <tier1-rerun>/compare_with_git.csv and .command.json
Seed:    not random (files are copied, filtered and validated; nothing is sampled)
"""
from __future__ import annotations

import argparse
import io
import json
import os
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
# committed folder of each method, per scoring version
REFERENCE = {"v2": {"nli": COMMITTED / "method_runs/nli", "llama_try5": COMMITTED / "method_runs/llama_try5"},
             "v3": {"nli": COMMITTED / "final/scores/nli", "llama_try5": COMMITTED / "final/scores/llama"}}
# committed sub-folders that the jobs do not make: validation_report_v2/ (run_validation_all.py, A1), index/ (A3)
NOT_FROM_JOBS = {"validation_report_v2", "index"}
SUF = ""   # "_v3" for a v3 run: set in main()


def lf_bytes(path: Path) -> bytes:
    """Return the bytes of a file with \r\n line endings replaced by \n."""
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
    """Run a Python script of the repository from the repository root; exit with its output if it fails."""
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([sys.executable, *map(str, cmd)], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stdout[-2000:] + r.stderr[-3000:])


def v10(out: Path, method: str) -> None:
    """Add the V10 check (same content on original and English text) to out/validation_report/."""
    run(["scripts/tier2/v10_originals.py", "--scores", out / f"scores_{method}_v10_segments.csv",
         "--original", out / f"scores_{method}_original.csv", "--out", out / "validation_report"])


def collect_nli(src: Path, v10_dir: Path, out: Path) -> None:
    """Rebuild the NLI folder: copy the scores, keep the test side of the validation inputs, run validate.py and V10."""
    for f in ("scores_nli.csv", "scores_nli_original.csv"):
        copy_lf(src / f, out / f)
    copy_lf(v10_dir / f"scores_nli_v10_segments{SUF}.csv", out / "scores_nli_v10_segments.csv")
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
    """Rebuild the Llama folder: copy the try outputs, add V10, the raw answers and the enforcement check."""
    for f in ("scores_llama.csv", "scores_llama_original.csv"):
        copy_lf(src / "all" / f, out / f)
    for p in sorted((src / "validation_report").glob("*.csv")):
        copy_lf(p, out / "validation_report" / p.name)
    for p in sorted((src / "validation").glob("scores_*.csv")):
        copy_lf(p, out / "validation" / p.name)
    for p in sorted((src / "v5").glob("*/scores_llama.csv")):
        copy_lf(p, out / "v5" / p.parent.name / p.name)
    copy_lf(v10_dir / f"scores_llama_v10_segments{SUF}.csv", out / "scores_llama_v10_segments.csv")
    v10(out, "llama")
    (out / "raw_answers").mkdir(parents=True)
    shutil.copyfile(src / "all/scores_llama.cache.jsonl", out / "raw_answers/scores_llama.cache.jsonl")
    run(["scripts/tier2/llm_enforcement_check.py", "--cache", out / "raw_answers/scores_llama.cache.jsonl",
         "--scores", out / "scores_llama.csv", "--out", out / "enforcement_check"])


REPORT = "compare_with_git"


def compare(out: Path, committed: Path, only_rerun_files: bool = False, rows: list | None = None) -> int:
    """Print one line per file: same / DIFF / only in the rerun / only in git. Return the number of differences.
    only_rerun_files: compare only the files the rerun made (results/tier1/ also holds person A's files).
    rows: if given, one dict per file is appended (written to compare_with_git.csv by main)."""
    new = {p.relative_to(out) for p in out.rglob("*") if p.is_file() and not p.name.startswith(REPORT)}
    old = {p.relative_to(committed) for p in committed.rglob("*") if p.is_file()
           and not NOT_FROM_JOBS & set(p.relative_to(committed).parts)}
    if only_rerun_files:
        old &= new
    bad = 0
    for rel in sorted(new | old, key=str):
        if rel.name.endswith("command.json"):
            continue                                       # command, date and commit of the run: always differ
        rec = {"run": out.name, "file": rel.as_posix(), "status": "", "rows_differing": "", "rows": ""}
        if rel not in old:
            rec["status"] = "only in the rerun"
            print(f"  only in the rerun   {rel}")
        elif rel not in new:
            rec["status"] = "only in git"
            print(f"  only in git         {rel}"); bad += 1
        elif lf_bytes(out / rel) == lf_bytes(committed / rel):
            rec["status"] = "same"
            print(f"  same                {rel}")
        elif rel.suffix.lower() in {".png", ".pdf", ".svg"}:
            rec["status"] = "image differs (look at both)"   # bytes change with the plotting library version
            print(f"  image differs       {rel} (not counted: compare the two pictures)")
        else:
            bad += 1
            rec["status"], msg = "DIFF", ""
            if rel.suffix == ".csv":
                a = pd.read_csv(io.BytesIO(lf_bytes(out / rel)), keep_default_na=False, dtype=str)
                b = pd.read_csv(io.BytesIO(lf_bytes(committed / rel)), keep_default_na=False, dtype=str)
                if a.shape == b.shape and list(a.columns) == list(b.columns):
                    n = int((a.values != b.values).any(axis=1).sum())
                    rec["rows_differing"], rec["rows"] = n, len(a)
                    msg = f"({n} of {len(a)} rows differ)"
                else:
                    msg = f"(shape {a.shape} vs {b.shape})"
                    rec["rows"] = f"{a.shape[0]} vs {b.shape[0]}"
            print(f"  DIFF                {rel} {msg}")
        if rows is not None:
            rows.append(rec)
    return bad


def write_report(folder: Path, rows: list) -> None:
    """compare_with_git.csv (+ .command.json) in the rerun folder; refuses to overwrite."""
    import subprocess
    csv_path = folder / f"{REPORT}.csv"
    if csv_path.exists():
        sys.exit(f"{csv_path} exists: not overwritten")
    pd.DataFrame(rows, columns=["run", "file", "status", "rows_differing", "rows"]).to_csv(
        csv_path, index=False, lineterminator="\n")
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (folder / f"{REPORT}.command.json").write_text(json.dumps({
        "command": "python " + " ".join(sys.argv), "git_commit": commit,
        "tier2_version": os.environ.get("TIER2_VERSION", "v3"), "compared_with": {
            k: v.relative_to(ROOT).as_posix() for k, v in REFERENCE[os.environ.get("TIER2_VERSION", "v3")].items()}},
        indent=1) + "\n")
    print(f"comparison saved: {csv_path}")


def main():
    """Collect the chosen methods into --out, compare them (and the Tier 1 rerun) with git, write the reports."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", choices=["v2", "v3"], help="scoring version of the run (default TIER2_VERSION, else v3)")
    ap.add_argument("--nli-run", type=Path, help="default data/processed/tier2/final_B_rel0.5[_v3]")
    ap.add_argument("--v10-run", type=Path, default=T2 / "v10_segments")
    ap.add_argument("--llama-try5", type=Path,
                    help="default data/processed/tier2/llm_tries/llama/test/llama_bf16_try5_final[_v3]")
    ap.add_argument("--out", type=Path, help="new folder for Tier 2 (default results/tier2_rerun)")
    ap.add_argument("--only", nargs="+", choices=["nli", "llama_try5"],
                    help="default: both, unless only --tier1-rerun is given")
    ap.add_argument("--tier1-rerun", type=Path, help="results folder of b_tier1.sbatch (RES=...): compare with results/tier1")
    a = ap.parse_args()
    global SUF
    version = a.version or os.environ.get("TIER2_VERSION", "v3")
    if version not in REFERENCE:
        sys.exit(f"scoring version {version!r}: expected v2 or v3")
    os.environ["TIER2_VERSION"] = version            # also used by validate.py and the report
    SUF = "" if version == "v2" else "_" + version
    a.nli_run = a.nli_run or T2 / f"final_B_rel0.5{SUF}"
    a.llama_try5 = a.llama_try5 or T2 / f"llm_tries/llama/test/llama_bf16_try5_final{SUF}"
    print(f"scoring version {version}: inputs {a.nli_run.name}, {a.llama_try5.name}; "
          f"compared with {', '.join(p.relative_to(ROOT).as_posix() for p in REFERENCE[version].values())}")
    if a.only is None:   # Tier 2 unless only --tier1-rerun was given (12 Dec: --out with --tier1-rerun did only Tier 1)
        a.only = [] if (a.tier1_rerun and a.out is None) else ["nli", "llama_try5"]
    a.out = a.out or ROOT / "results/tier2_rerun"
    if a.out.resolve() == COMMITTED.resolve():
        sys.exit("--out must not be results/tier2 (the committed results are never overwritten)")
    total, rows2 = 0, []
    for name in a.only:
        out = a.out / name
        if out.exists():
            sys.exit(f"{out} exists: not overwritten (choose a new --out)")
        print(f"== {name} -> {out}", flush=True)
        try:                                   # a failed or missing job: record it and go on with the others
            if name == "nli":
                collect_nli(a.nli_run, a.v10_run, out)
            else:
                collect_llama(a.llama_try5, a.v10_run, out)
        except SystemExit as e:
            print(f"!! {name} not collected: {e}")
            rows2.append({"run": name, "file": "", "status": f"NOT COLLECTED: {e}", "rows_differing": "", "rows": ""})
            total += 1
            continue
        ref = REFERENCE[version][name]
        print(f"== compare {out} with {ref}")
        total += compare(out, ref, rows=rows2)
    if a.only:
        a.out.mkdir(parents=True, exist_ok=True)
        write_report(a.out, rows2)
    if a.tier1_rerun:
        print(f"== compare {a.tier1_rerun} with {ROOT / 'results/tier1'} (files of the rerun only)")
        rows1: list = []
        if a.tier1_rerun.is_dir():
            total += compare(a.tier1_rerun, ROOT / "results/tier1", only_rerun_files=True, rows=rows1)
        else:
            print(f"!! {a.tier1_rerun} does not exist: the Tier 1 job did not write its results")
            rows1.append({"run": "tier1", "file": "", "status": "NOT FOUND (b_tier1 failed?)", "rows_differing": "", "rows": ""})
            total += 1
            a.tier1_rerun.mkdir(parents=True)
        write_report(a.tier1_rerun, rows1)
        print("  note: m3/llm_outputs/*/MANIFEST.csv and model.json in git were written on Windows (paths with \\);"
              " a rerun writes / (export_llm_outputs.py, 12 Dec): same files, other separators")
    print(f"\n{total} file(s) differ from git" + (": expected for LLM reruns on another GPU or library version; "
          "read the rows above" if total else ": the rerun reproduces the committed files"))


if __name__ == "__main__":
    main()

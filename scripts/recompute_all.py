"""Safety net: rerun every deterministic CPU step of docs/RESULTS.md and compare its outputs with git.

The steps run in a clean copy of a commit (git archive: nothing in this checkout is touched, results/ included).
For each step, its committed outputs are removed from the copy, the step's command is run there, and every output
file is compared with the committed one. Steps run in the order below, so a step that reads an earlier step's
output (bootstrap reads final/scores/, ...) reads the recomputed file.

    python scripts/recompute_all.py --work /tmp/recompute               # every step that can run here
    python scripts/recompute_all.py --work /tmp/recompute --only A1 C2  # some steps
    python scripts/recompute_all.py --list                              # the steps, their inputs and outputs
    python scripts/recompute_all.py --work /tmp/rc --worktree           # test uncommitted code (e.g. a cleanup)

What is not rerun here: model runs (LLM scores, NLI, M3 embeddings and label model, Tier 1 clustering): they need
a GPU, and part B's are checked by scripts/kuma/collect_b.py. A step whose input is not in git is SKIPPED, with the
reason: the embedding model all-mpnet-base-v2 (A9, B6 grid, C1; needs Hugging Face or its cache, e.g. on Kuma) and
Angelo's V13 sheet results/tier2/final/v13_sample/ (in git since 12 Dec, with the key rebuilt by make_v13_key.py).
Without the sheet, R3 and PE still run: their V13 columns stay empty ("differs as expected").

Known differences (KNOWN below; empty since 13 Dec, when A4, A5 and V13v were rerun) are listed with their reason
and not counted as problems.
Comparison: text files after normalising line endings; a CSV that differs is compared again as a table, with
numbers equal within 1e-9 counted as equal ("same (float noise)"). Images and *command.json files (they hold
paths and dates) are listed, not compared. The table is written to <work>/compare.csv; exit code 1 if any differs.

Inputs:  the files of --commit (default HEAD; with --worktree the code of this checkout as it is now),
         results/tier2/final/v13_sample/ of this checkout when present
Outputs: <work>/repo/ (work copy where the steps run), <work>/committed/ (reference copy of the commit),
         <work>/logs/<step>.log, <work>/compare.csv
Seed:    not random itself; each step uses the seed of its own script, and steps run with PYTHONHASHSEED=0
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import io
import os
import shutil
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
T2 = "results/tier2"
FINAL, RUNS, SUPP = f"{T2}/final", f"{T2}/method_runs", f"{T2}/supplementary"   # see results/README.md
STRI = ["--stri", "data/external/oecd_stri/oecd_digital_stri_2014_2025.csv", "--stri-country-col", "REF_AREA",
        "--stri-value-col", "OBS_VALUE", "--stri-year-col", "TIME_PERIOD", "--stri-filter", "MEASURE=STRI"]
INDEX_SCORES = {"rules": "rules/scores_rules.csv", "qwen": "qwen/scores_qwen.csv", "nli": "nli/scores_nli.csv",
                "llama": "llama_try5/scores_llama.csv", "mistral": "mistral/scores_mistral.csv", "m3": "ws/scores_ws.csv"}
V2_FOLDERS = ["rules", "qwen", "nli", "llama_try5", "mistral", "ws_validation"]
NOT_COMPARED = ("*.png", "*.pdf", "*command.json")
NOT_COMPARED_DIRS = ("snapshot",)   # copies of the code and codebook of the day (m1_try.py, rules_v3_try.py)
# lines dropped before a text comparison: index_and_stri.py writes the path of the STRI file there (an absolute
# path in older outputs; now relative to the repository when inside it)
PATH_LINES = (b"STRI file: ",)
PROBLEMS = ("DIFF", "FAILED", "MISSING in the rerun")          # statuses counted as problems (exit code 1)
EMBEDDINGS = "embedding model all-mpnet-base-v2"
# Steps whose committed outputs are known to differ from what the current code gives, for a documented reason.
# They are run and compared as usual; their differences are reported as "known" and not counted as problems.
KNOWN: dict[str, str] = {}   # none since 13 Dec: A4, A5 and V13v were rerun (old files in history/results/)
V13_SHEET = "V13 sheet results/tier2/final/v13_sample/"


@dataclass
class Step:
    """One step of docs/RESULTS.md: its commands, the outputs they write, and what it needs to run."""
    name: str
    what: str
    commands: list[list[str]]
    outputs: list[str]                       # paths or globs relative to the repository, removed before the run
    version: str = "v3"                      # TIER2_VERSION the committed outputs were made with
    needs: list[str] = field(default_factory=list)
    v13_columns: list[str] = field(default_factory=list)   # files whose V13 columns stay empty without the sheet


def steps() -> list[Step]:
    """Return every step, in the order they must run (later steps may read earlier outputs)."""
    py = sys.executable
    index = [[py, "scripts/tier2/index_and_stri.py", "--scores", f"{RUNS}/{f}", "--provisions",
              "data/processed/tier2/provisions_v3/provisions.csv", "--codebook", "docs/tier2/codebook.yaml",
              "--out", f"{RUNS}/index/{m}", "--method", m, *STRI] for m, f in INDEX_SCORES.items()]
    prov = "data/processed/tier2/provisions_v3/provisions.csv"
    return [
        Step("VI", "validation inputs (calibration, counterfactuals, controls), seed 0",
             [[py, "scripts/tier2/make_validation_inputs.py", "--provisions", prov,
               "--out", "data/processed/tier2/validation_inputs/"]], ["data/processed/tier2/validation_inputs"]),
        Step("SP", "tune / test split (30 % tune), seed 0",
             [[py, "scripts/tier2/make_split.py", "--provisions", prov, "--inputs",
               "data/processed/tier2/validation_inputs", "--tune", "0.3", "--out", "data/processed/tier2/split_v1"]],
             ["data/processed/tier2/split_v1"]),
        Step("M1", "M1 rules, frozen rules v2, run once on TEST (scores of all provisions in all/)",
             [[py, "scripts/tier2/m1_try.py", "--split", "data/processed/tier2/split_v1", "--side", "test", "--name",
               "final", "--root", "data/processed/tier2/scores_rules_v2", "--full-provisions", prov]],
             ["data/processed/tier2/scores_rules_v2/test/final"], version="v2"),
        Step("A1", "validation reports of the six methods (v2 scores)", [[py, "scripts/tier2/run_validation_all.py"]],
             [f"{RUNS}/{f}/validation_report_v2" for f in V2_FOLDERS], version="v2"),
        Step("A2", "V7 counts per edit", [[py, "scripts/tier2/v7_counts.py"]], [f"{SUPP}/v7_counts"], version="v2"),
        Step("A3", "index and OECD STRI comparison, six methods (v2 scores)", index, [f"{RUNS}/index"], version="v2"),
        Step("A4", "trivial baselines", [[py, "scripts/tier2/baselines.py"]],
             [f"{FINAL}/baseline_constant", f"{FINAL}/baseline_bm25_rank", f"{FINAL}/baseline_random"], version="v2"),
        Step("A5", "M1 ablation", [[py, "scripts/tier2/m1_ablation.py"]], [f"{SUPP}/rules_ablation"], version="v2"),
        Step("A6", "V10 same content", [[py, "scripts/tier2/v10_summary.py"]], [f"{FINAL}/v10"], version="v2"),
        Step("A8", "Tier 1 review applied from docs/tier1/crr_review_decisions.yaml", [[py, "-m", "tier1.review"]],
             ["results/tier1/m3/review/reviewed.json"]),
        Step("A9", "Tier 1 M3 vs the law-heading grid", [[py, "scripts/tier1/validate_grid.py"]],
             ["results/tier1/m3/validation_*.csv"], needs=[EMBEDDINGS]),
        Step("A10", "the 11 final dimensions", [[py, "scripts/tier1/dimensions_table.py"]],
             ["results/tier1/dimensions_final.csv"]),
        Step("B6g", "Tier 1 baselines scored on the grid", [[py, "scripts/tier1/baselines_grid.py"]],
             ["results/tier1/baselines_grid"], needs=[EMBEDDINGS]),
        Step("C1", "Tier 1 M3 on 'all' vs the grid", [[py, "scripts/tier1/validate_grid_all.py"]],
             ["results/tier1/m3/all_noheadings"], needs=[EMBEDDINGS]),
        Step("V13", "expert check (Angelo's 35 items)", [[py, "scripts/tier2/v13_compare.py"]], [f"{FINAL}/v13"],
             version="v2", needs=[V13_SHEET]),
        Step("V13v", "V13 variants (experiment, not adopted)", [[py, "scripts/tier2/v13_variants.py"]],
             ["results/supplementary/v13_variants"], version="v2", needs=[V13_SHEET]),
        Step("R3", "rules v3, run once on TEST", [[py, "scripts/tier2/rules_v3_try.py", "--side", "test", "--name",
             "final", "--switches", '{"law_level_enforcement": false, "binding_gate": true, "clean_text": true, '
             '"extra_keywords": true, "narrow_d07": true}']],
             ["data/processed/tier2/scores_rules_v3/test/final"]),
        Step("PE", "final v3 scores: enforcement per provision, six methods",
             [[py, "scripts/tier2/provision_enforcement.py"]], [f"{FINAL}/scores"],
             v13_columns=[f"{FINAL}/scores/summary.csv"]),
        Step("LE", "Llama enforcement_text vs raw answers", [[py, "scripts/tier2/llm_enforcement_check.py", "--cache",
             f"{RUNS}/llama_try5/raw_answers/scores_llama.cache.jsonl", "--scores", f"{RUNS}/llama_try5/scores_llama.csv",
             "--out", f"{RUNS}/llama_try5/enforcement_check"]], [f"{RUNS}/llama_try5/enforcement_check"]),
        Step("C2", "bootstrap intervals (final scores)", [[py, "scripts/tier2/bootstrap.py"]], [f"{FINAL}/bootstrap"]),
        Step("C4", "index of the six methods, V6, V12 (final and frozen)",
             [[py, "scripts/tier2/run_m3_agreement.py", "--set", s, "--steps", "agreement"] for s in ("final", "frozen")],
             [f"{FINAL}/agreement_final", f"{RUNS}/agreement_frozen"]),
    ]


# ---------------------------------------------------------------- work copy

def export_commit(commit: str, dest: Path) -> None:
    """Extract the files of a commit into dest (git archive only reads .git)."""
    data = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", commit], check=True,
                          capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(dest, filter="data")


def copy_worktree(dest: Path) -> None:
    """Copy the files of this checkout as they are now (tracked and new, not ignored): to test uncommitted code."""
    names = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                           check=True, capture_output=True).stdout.decode("utf-8").split("\0")
    for name in filter(None, names):
        src = REPO / name
        if src.is_file():
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / name)


def copy_local_inputs(copy: Path) -> None:
    """Copy the V13 sheet folder into the clean copy when it is present (it is in git since 12 Dec; kept for older
    commits, where it was not)."""
    sample = REPO / FINAL / "v13_sample"
    if sample.is_dir():
        shutil.copytree(sample, copy / FINAL / "v13_sample", dirs_exist_ok=True)


def expand(root: Path, pattern: str) -> list[Path]:
    """Return the existing paths under `root` that match `pattern` (a glob or a plain relative path)."""
    hits = sorted(root.glob(pattern)) if any(c in pattern for c in "*?[") else [root / pattern]
    return [p for p in hits if p.exists()]


def files_under(paths: list[Path], root: Path) -> list[str]:
    """Return every file in `paths` (files themselves, or all files inside folders), relative to `root`."""
    out = []
    for p in paths:
        items = [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file())
        out += [q.relative_to(root).as_posix() for q in items]
    return out


def remove(paths: list[Path]) -> None:
    """Delete the given files and folders."""
    for p in paths:
        shutil.rmtree(p) if p.is_dir() else p.unlink()


# ---------------------------------------------------------------- availability

def embeddings_available() -> bool:
    """Return True if all-mpnet-base-v2 can be loaded here (from Hugging Face or the local cache)."""
    try:
        from sentence_transformers import SentenceTransformer
        SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cpu")
        return True
    except Exception:
        return False


def check_imports(copy: Path) -> None:
    """Stop if the steps would import the project's code from anywhere but the work copy (e.g. an installed clone)."""
    env = {**os.environ, "PYTHONPATH": str(copy / "src")}
    out = subprocess.run([sys.executable, "-c", "import tier1, tier2, data; print(tier1.__file__); "
                          "print(tier2.__file__); print(data.__file__)"], cwd=copy, env=env, capture_output=True, text=True)
    files = [Path(x).resolve() for x in out.stdout.split()]
    if out.returncode or len(files) != 3 or not all(f.is_relative_to(copy.resolve()) for f in files):
        sys.exit(f"the steps would not import the code of the work copy {copy}:\n{out.stdout}{out.stderr}")


def missing_needs(step: Step, copy: Path, have_embeddings: bool) -> list[str]:
    """Return the needs of `step` that are not met (embedding model, V13 sheet); empty if it can run."""
    missing = []
    for need in step.needs:
        if need == EMBEDDINGS and not have_embeddings:
            missing.append(need)
        if need == V13_SHEET and not (copy / FINAL / "v13_sample" / "v13_sheet_v2_codified.xlsx").exists():
            missing.append(need)
    return missing


# ---------------------------------------------------------------- comparison

def text_of(p: Path) -> bytes:
    """File bytes with LF line endings, without the lines that hold the machine's absolute paths."""
    lines = p.read_bytes().replace(b"\r\n", b"\n").split(b"\n")
    return b"\n".join(x for x in lines if not x.startswith(PATH_LINES))


def same_text(a: Path, b: Path) -> bool:
    """Return True if both files have the same text after normalising line endings and dropping path lines."""
    return text_of(a) == text_of(b)


def rows_differing(x, y) -> int:
    """Rows of two tables of the same shape that differ (numbers within 1e-9 are equal)."""
    import numpy as np
    import pandas as pd
    differs = np.zeros(len(x), dtype=bool)
    for c in x.columns:
        u, v = x[c], y[c]
        numeric = all(pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) for s in (u, v))
        if numeric:
            ok = np.isclose(u.to_numpy(float), v.to_numpy(float), rtol=0, atol=1e-9, equal_nan=True)
        else:
            ok = (u.astype(str) == v.astype(str)).to_numpy()
        differs |= ~ok
    return int(differs.sum())


def csv_status(a: Path, b: Path) -> tuple[str, str]:
    """Compare two CSV files that differ as text, as tables; return (status, detail).

    Numbers within 1e-9 count as equal, and the rows are also compared after sorting, to accept ties in another order.
    """
    import pandas as pd
    try:
        x, y = pd.read_csv(a, low_memory=False), pd.read_csv(b, low_memory=False)
    except Exception as e:  # not a regular table
        return "DIFF", f"unreadable as a table: {e}"
    if x.shape != y.shape or list(x.columns) != list(y.columns):
        return "DIFF", f"shape {x.shape} vs {y.shape}"
    n = rows_differing(x, y)
    if n == 0:
        return "same (float noise)", ""
    cols = list(x.columns)   # same rows in another order (ties)? reorder by text keys, compare the original values
    xs = x.loc[x.astype(str).sort_values(cols).index].reset_index(drop=True)
    ys = y.loc[y.astype(str).sort_values(cols).index].reset_index(drop=True)
    if rows_differing(xs, ys) == 0:
        return "same (row order)", f"same rows, {n} in another order (ties)"
    return "DIFF", f"{n} of {len(x)} rows differ"


def compare(rel: str, new_root: Path, ref_root: Path) -> tuple[str, str]:
    """Compare one output file of the rerun with the committed one; return (status, detail)."""
    new, ref = new_root / rel, ref_root / rel
    if not new.exists():
        return "MISSING in the rerun", ""
    if not ref.exists():
        return "only in the rerun", ""
    if any(fnmatch.fnmatch(Path(rel).name, p) for p in NOT_COMPARED):
        return "not compared", "image or command log"
    if any(part in NOT_COMPARED_DIRS for part in Path(rel).parts):
        return "not compared", "snapshot of the code of the day"
    if same_text(new, ref):
        return "same", ""
    return csv_status(new, ref) if rel.endswith(".csv") else ("DIFF", "")


# ---------------------------------------------------------------- run

def run_step(step: Step, copy: Path, ref: Path, log_dir: Path) -> list[dict]:
    """Remove the step's outputs from the work copy, run its commands, and return one comparison row per file."""
    targets = [p for pat in step.outputs for p in expand(ref, pat)]
    committed = files_under(targets, ref)
    remove([p for pat in step.outputs for p in expand(copy, pat)])
    env = {**os.environ, "PYTHONPATH": str(copy / "src"), "TIER2_VERSION": step.version, "MPLBACKEND": "Agg",
           "PYTHONHASHSEED": "0"}
    t0, rc = time.time(), 0
    with open(log_dir / f"{step.name}.log", "w", encoding="utf-8") as log:
        for cmd in step.commands:
            log.write("$ " + " ".join(cmd) + "\n"); log.flush()
            rc = subprocess.run(cmd, cwd=copy, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            if rc:
                break
    made = files_under([p for pat in step.outputs for p in expand(copy, pat)], copy)
    rows = []
    no_sheet = not (copy / FINAL / "v13_sample" / "v13_sheet_v2_codified.xlsx").exists()
    for rel in sorted(set(committed) | set(made)):
        status, detail = compare(rel, copy, ref)
        if status == "DIFF" and no_sheet and rel in step.v13_columns:
            status, detail = "differs as expected", f"V13 columns empty without the sheet ({detail})"
        rows.append({"step": step.name, "file": rel, "status": status, "detail": detail})
    if rc:
        rows.insert(0, {"step": step.name, "file": "", "status": "FAILED", "detail": f"exit {rc}, see logs/{step.name}.log"})
    if step.name in KNOWN:
        for r in rows:
            if r["status"] in PROBLEMS:
                r["detail"] = f"{r['status']} {r['detail']}".strip() + " | " + KNOWN[step.name]
                r["status"] = "known difference"
    print(f"{step.name:4} {time.time() - t0:6.0f}s  " + summary(rows))
    return rows


def summary(rows: list[dict]) -> str:
    """Return a one-line count of the statuses in `rows` (all "same ..." statuses counted together)."""
    counts: dict[str, int] = {}
    for r in rows:
        key = r["status"].split(" (")[0] if r["status"].startswith("same") else r["status"]
        counts[key] = counts.get(key, 0) + 1
    return ", ".join(f"{v} {k}" for k, v in counts.items()) or "no output"


def main() -> int:
    """Build the work and reference copies, run the chosen steps, write compare.csv; return 1 if a problem was found."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, help="new folder: work copy, logs and compare.csv")
    ap.add_argument("--commit", default="HEAD", help="commit to check (default HEAD)")
    ap.add_argument("--worktree", action="store_true",
                    help="run the code of this checkout as it is now (uncommitted changes included); "
                         "outputs are still compared with --commit")
    ap.add_argument("--only", nargs="*", help="step names (see --list)")
    ap.add_argument("--list", action="store_true", help="list the steps and exit")
    a = ap.parse_args()

    all_steps = steps()
    if a.list:
        for s in all_steps:
            print(f"{s.name:4} {s.what} [TIER2_VERSION={s.version}]" + (f" needs: {', '.join(s.needs)}" if s.needs else ""))
            print("      " + "; ".join(s.outputs))
        return 0
    if a.work is None:
        ap.error("--work is required")
    a.work = a.work.resolve()   # absolute: PYTHONPATH must point to the copy from every step's working folder
    # (12 Dec on Kuma: a relative --work gave a relative PYTHONPATH, so the steps imported the installed clone)
    if a.work.exists() and any(a.work.iterdir()):
        ap.error(f"{a.work} exists and is not empty: give a new folder")
    chosen = [s for s in all_steps if not a.only or s.name in a.only]

    copy, ref, logs = a.work / "repo", a.work / "committed", a.work / "logs"
    for d in (copy, ref, logs):
        d.mkdir(parents=True)
    copy_worktree(copy) if a.worktree else export_commit(a.commit, copy)
    export_commit(a.commit, ref)
    copy_local_inputs(copy)
    have_emb = any(EMBEDDINGS in s.needs for s in chosen) and embeddings_available()
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", a.commit], capture_output=True, text=True).stdout.strip()
    print(f"code: {'this checkout (uncommitted changes included)' if a.worktree else commit} | compared with {commit}"
          f" | work copy {copy}")
    check_imports(copy)

    rows = []
    for s in chosen:
        missing = missing_needs(s, copy, have_emb)
        if missing:
            rows.append({"step": s.name, "file": "", "status": "SKIPPED", "detail": "needs " + ", ".join(missing)})
            print(f"{s.name:4}  SKIPPED: needs {', '.join(missing)}")
            continue
        rows += run_step(s, copy, ref, logs)

    with open(a.work / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["step", "file", "status", "detail"], lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    bad = [r for r in rows if r["status"] in PROBLEMS]
    for r in bad:
        print(f"  {r['step']:4} {r['status']:22} {r['file']} {r['detail']}")
    known = sorted({r["step"] for r in rows if r["status"] == "known difference"})
    for s in known:
        print(f"  {s:4} known difference: {KNOWN[s]}")
    print(f"\n{len(bad)} unexpected problem(s), {len(known)} step(s) with a known difference; table: {a.work / 'compare.csv'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

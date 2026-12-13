"""Scores with enforcement = the provision level (codebook changelog 2026-12-11), for every method.

    PYTHONPATH=src python scripts/tier2/provision_enforcement.py [--out results/tier2/final/scores]

Every scoring method computes enforcement_text (what the provision itself says) BEFORE the law-level backstop,
and nothing else depends on the backstop, so `enforcement := enforcement_text` gives the same file as a rerun with
the changed code (src/tier2/common.py, llm_scoring.py, m3_ws.py): no model is rerun. The law level is applied at
aggregation (index_and_stri.py, validate.py V8). Rules: results/tier2/method_runs/rules_v3/ is already provision-level and is
copied as it is.
For each method: a NEW folder <out>/<method>/ (layout of src/tier2/check_runner.py), validation on the TEST side,
index, a check that the index equals the index of the frozen scores (it must: max over provisions, then the law
level), V13 against the expert. Writes <out>/summary.csv. Deterministic. Refuses to overwrite.

Inputs:  results/tier2/method_runs/{nli,qwen,llama_try5,mistral,ws_validation}/ (main, validation/ and v5/ scores),
         results/tier2/method_runs/rules_v3/ (score files and index/), the TEST split and validation inputs
         (through tier2.check_runner), results/tier2/final/v13_sample/{v13_sheet_v2_codified.xlsx,v13_key.csv}
         (V13 columns are left empty if absent)
Outputs: <out>/<method>/ for rules, nli, qwen, llama, mistral, m3 (scores, validation_report/, index/),
         <out>/summary.csv (default <out> = results/tier2/final/scores)
Seed:    deterministic
"""
from __future__ import annotations

import argparse
import filecmp
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

from tier2 import check_runner as C
from tier2 import postprocess as P
from tier2 import v13
from tier2.format_check import SCORE_COLUMNS

RES = C.REPO / "results/tier2/method_runs"  # the method runs (scores as produced, inputs here)
# method -> (frozen folder, file name, main scores file with all 1,320 rows)
SOURCES = {"nli": ("nli", "nli", "scores_nli.csv"), "qwen": ("qwen", "qwen", "scores_qwen.csv"),
           "llama": ("llama_try5", "llama", "scores_llama.csv"), "mistral": ("mistral", "mistral", "scores_mistral.csv"),
           "m3": ("ws_validation", "ws", "scores_ws_all.csv")}
RULES_V3 = RES / "rules_v3"


def frozen_files(method: str) -> dict[str, Path]:
    """Relative path in the method folder -> frozen scores file (main, validation inputs, V5 variants)."""
    folder, name, main = SOURCES[method]
    src = RES / folder
    files = {f"scores_{name}.csv": src / main}
    files.update({f"validation/{f.name}": f for f in sorted((src / "validation").glob("scores_*.csv"))})
    files.update({str(f.relative_to(src)): f for f in sorted(src.glob(f"v5/*/scores_{name}.csv"))})
    return files


def write_method(folder: Path, method: str) -> None:
    """Every scores file of the method with enforcement := enforcement_text."""
    for rel, src in frozen_files(method).items():
        out = folder / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        scores = pd.read_csv(src, keep_default_na=False, dtype=str)
        P.provision_enforcement(scores)[SCORE_COLUMNS].to_csv(out, index=False)


def write_rules(folder: Path) -> None:
    """Rules v3 is already provision-level: copy its score files (not its reports, recomputed here)."""
    for f in RULES_V3.rglob("scores_*.csv"):
        rel = f.relative_to(RULES_V3)
        if rel.parts[0] in ("index", "validation_report"):
            continue
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, folder / rel)


def index_unchanged(folder: Path, method: str, name: str) -> bool:
    """Index of the new scores == index of the frozen scores (index.csv and results.csv, byte for byte)."""
    if method == "rules":  # v3 is a new method: compare with its own index (same scores, same code)
        ref = RULES_V3 / "index"
    else:
        with tempfile.TemporaryDirectory() as tmp:
            ref_folder = Path(tmp)
            shutil.copyfile(frozen_files(method)[f"scores_{name}.csv"], ref_folder / f"scores_{name}.csv")
            C.index(ref_folder, name)
            return all(filecmp.cmp(ref_folder / "index" / f, folder / "index" / f, shallow=False)
                       for f in ("index.csv", "results.csv"))
    return all(filecmp.cmp(ref / f, folder / "index" / f, shallow=False) for f in ("index.csv", "results.csv"))


V13_COLUMNS = ("agreement", "cohen_kappa", "strength_all_rows_exact", "breadth_all_rows_exact",
               "enforcement_all_rows_exact", "enforcement_all_rows_within_1")


def expert(folder: Path, method: str, name: str, d: pd.DataFrame | None) -> dict:
    """V13 on the 35 expert items (stratum D controls are in the controls file); empty without the sheet."""
    if d is None:
        return {f"V13 {k}": None for k in V13_COLUMNS}
    rd = lambda f: pd.read_csv(f, keep_default_na=False, dtype=str)  # noqa: E731
    scored = pd.concat([rd(folder / f"scores_{name}.csv"), rd(folder / "validation/scores_controls_irrelevant.csv")])
    row = v13.method_row(v13.with_scores(d, scored.drop_duplicates(["provision_id", "dimension"]), method), method)
    return {f"V13 {k}": round(row[k], 3) for k in V13_COLUMNS}


def main():
    """Write, validate, index and compare every method; print and save the summary."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=C.REPO / "results/tier2/final/scores")
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: not overwritten")
    d = v13.expert_sample()
    rows = []
    for method in ["rules", *SOURCES]:
        name = "rules" if method == "rules" else SOURCES[method][1]
        folder = a.out / method
        write_rules(folder) if method == "rules" else write_method(folder, method)
        s = C.validate(folder, name)
        C.index(folder, name)
        p = s["pass"].astype(str)
        rows.append({"method": method, "checks passed": C.passed(s),
                     "failed": " | ".join(f"{r.check} {r.metric} = {r.value}" for r in s[p == "False"].itertuples()),
                     "index identical to frozen scores": index_unchanged(folder, method, name),
                     **expert(folder, method, name, d)})
        print(rows[-1]["method"], rows[-1]["checks passed"], "index identical:",
              rows[-1]["index identical to frozen scores"], flush=True)
    pd.DataFrame(rows).to_csv(a.out / "summary.csv", index=False)


if __name__ == "__main__":
    main()

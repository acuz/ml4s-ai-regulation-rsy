"""Run and compare the LLM tries on the tune / test split (codebook changelog 2026-12-04).

Same code on the Mac and on Colab. One try = one version of the prompt (codebook.yaml + llm_prompt_paraphrase.yaml
+ llm_scoring.py), scored on one side of the split and validated with validate.py. Output: <root>/<side>/<try>/. A
snapshot of the prompt files is kept in <try>/prompt_snapshot/; resuming a try whose prompt files have changed is
refused (start a new try).

    TUNE: change the prompt as often as needed, one new try name each time, and compare the tries.
    TEST: run once, with the frozen prompt, on the held-out side (+ the full provisions.csv for the deliverable).
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

import tier2.llm_scoring as L
from tier2.instruments import CODEBOOK

SRC = Path(__file__).resolve().parents[1]
PROMPT_FILES = [CODEBOOK, L.PARAPHRASE, Path(L.__file__)]
STEPS = ("main", "inputs", "v5", "v10", "validate")


def snapshot(out: Path) -> None:
    """Copy the prompt files into the try folder; refuse to resume with other prompt files."""
    h = hashlib.sha256(b"".join(p.read_bytes() for p in PROMPT_FILES)).hexdigest()[:12]
    snap = out / "prompt_snapshot"
    if snap.exists():
        old = (snap / "hash.txt").read_text().strip()
        if old != h:
            raise SystemExit(f"{out}: the prompt files changed since this try started ({old} -> {h}). "
                             "Use a new try name.")
        return
    snap.mkdir(parents=True)
    for p in PROMPT_FILES:
        shutil.copy(p, snap / p.name)
    (snap / "hash.txt").write_text(h + "\n")


def run_try(split: Path, side: str, name: str, root: Path, method: str = "qwen",
            host: str = "http://localhost:11434", steps=("main", "inputs", "v5", "validate"),
            full_provisions: Path | None = None, backend: str = "ollama", workers: int = 1) -> Path:
    """Score one side of the split with the current prompt and validate it. Resumable, never overwrites.
    full_provisions (final run only): score the whole provisions.csv (the deliverable scores_<method>.csv),
    then validate on the rows of `side`."""
    assert side in ("tune", "test") and set(steps) <= set(STEPS), (side, steps)
    out, S = root / side / name, split / side
    snapshot(out)
    prov, inputs = S / "provisions.csv", S / "validation_inputs"
    run = lambda src, dst, **kw: L.score_file(src, dst, method=method, host=host, backend=backend,  # noqa: E731
                                              workers=workers, **kw)
    scores = out / f"scores_{method}.csv"
    if "main" in steps:
        print(f"== main ({side})", flush=True)
        if full_provisions:
            full = run(full_provisions, out / f"all/scores_{method}.csv")
            if not scores.exists():
                keys = pd.read_csv(prov, keep_default_na=False)[["provision_id", "dimension"]]
                full.merge(keys).to_csv(scores, index=False)
        else:
            run(prov, scores)
    if "inputs" in steps:
        print("== validation inputs", flush=True)
        for f in ("calibration", "controls_irrelevant", "counterfactuals"):
            run(inputs / f"{f}.csv", out / f"validation/scores_{f}.csv")
    if "v5" in steps:
        print("== V5 variants", flush=True)
        for v in ("base", "reverse_fewshot", "paraphrase"):
            run(inputs / "v5_sample.csv", out / f"v5/{'rerun' if v == 'base' else v}/scores_{method}.csv", variant=v)
    if "v10" in steps:
        print("== V10 originals", flush=True)
        assert full_provisions, "V10 runs on the full provisions.csv (final run)"
        run(full_provisions, out / f"all/scores_{method}_original.csv", text_col="text_original",
            only_languages=["ko", "zh", "it", "pt"])
    if "validate" in steps:
        report = out / "validation_report"
        if (report / "validation_summary.csv").exists():
            print(f"{report} exists: already validated")
        else:
            print("== validate", flush=True)
            reruns = [str(p) for p in sorted((out / "v5").glob(f"*/scores_{method}.csv"))]
            r = subprocess.run([sys.executable, str(SRC / "tier2/validate.py"), "--method", method, "--provisions",
                            str(prov), "--scores", str(scores), "--inputs", str(inputs), "--input-scores",
                            str(out / "validation"), "--out", str(report),
                            *(["--rerun-scores", *reruns] if reruns else [])], capture_output=True, text=True)
            print(r.stdout)  # captured, so that it shows in a notebook too
            if r.returncode:
                raise RuntimeError(r.stderr[-3000:])
    return out


def compare(root: Path, side: str = "tune") -> pd.DataFrame:
    """One column per try: every validation metric and whether it passes."""
    cols = []
    for f in sorted((root / side).glob("*/validation_report/validation_summary.csv")):
        s = pd.read_csv(f, keep_default_na=False)
        s = s[s.threshold != "info"].copy()
        s["metric"] = s.metric.str.replace(r"\s*\(n=\d+\)|,\s*n=\d+|\s*=\s*\d+$", "", regex=True)
        mark = s["pass"].astype(str).map({"True": " ok", "False": " FAIL"}).fillna("")
        cols.append((s.value.astype(str) + mark).rename(f.parents[1].name).set_axis(
            pd.MultiIndex.from_frame(s[["check", "metric", "threshold"]])))
    if not cols:
        return pd.DataFrame()
    table = pd.concat(cols, axis=1).fillna("-")
    passed = {k: f"{int(v.str.endswith(' ok').sum())}/{int(v.str.contains('ok|FAIL').sum())}" for k, v in table.items()}
    print("tests passed per try:", passed)
    return table

"""Experiment after the V13 expert check: try every fix at once, on a branch, and measure each one.

    PYTHONPATH=src python scripts/tier2/v13_variants.py [--out results/supplementary/v13_variants]

For each of the six methods (frozen scores, no LLM rerun), new method folders are written under
<out>/<method>/<variant>/ (layout of src/tier2/check_runner.py), then validated on the TEST side (V1-V11),
indexed, and compared with the expert (V13, src/tier2/v13.py):
  original                 the frozen scores, copied (the reference every variant is compared with)
  provision_enforcement    enforcement = what the provision itself says (no law-level backstop)
  binding_gate             rows of "not normative" instruments (AI Safety Reports) are not relevant
  qwen_gate                a row stays relevant only if Qwen also finds it relevant (not for qwen itself)
  all_post                 the three above together
Rules only (M1 rerun with the off-by-default switches of src/tier2/m1_rules.py, then the same post-processing):
  m1_text_fixes            "AA" PDF artefact removed and EXTRA_KEYWORDS for the relevance test
  m1_narrow_d07            D07 keywords restricted to registration / conformity
  m1_all                   both, no law-level enforcement, then binding_gate and qwen_gate
Also: V9 off-topic recomputed without control EU_GDPR_2016_p0659 x D03, judged relevant by the expert.
Caveat: the fixes were chosen after reading the 35 V13 items, so V13 after the fixes is optimistic; V1-V11 on
all TEST rows is the fairer measure. Deterministic (no random choice). Refuses to overwrite.

Inputs:  results/tier2/method_runs/{rules,nli,qwen,llama_try5,mistral,ws_validation}/ (frozen scores, validation/
         and v5/ files), data/processed/tier2/provisions_v3/provisions.csv and split_v1/test/validation_inputs/,
         docs/tier2/codebook.yaml (binding of each instrument),
         results/tier2/final/v13_sample/{v13_sheet_v2_codified.xlsx,v13_key.csv} (required here)
Outputs: <out>/<method>/<variant>/ (scores, validation_report/, index/), <out>/rules/_<variant>_m1_raw/ (M1 scores
         before post-processing, for m1_all), <out>/v13_variants.csv
         (default <out> = results/supplementary/v13_variants)
Seed:    deterministic
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from tier2 import check_runner as C
from tier2 import postprocess as P
from tier2 import v13
from tier2.format_check import SCORE_COLUMNS
from tier2.instruments import load_codebook
from tier2.m1_rules import M1

RES = C.REPO / "results/tier2/method_runs"  # the method runs (scores as produced); final v3 scores: results/tier2/final/
# method -> (frozen folder, file name, main scores file in that folder)
SOURCES = {"rules": ("rules", "rules", "scores_rules.csv"), "nli": ("nli", "nli", "scores_nli.csv"),
           "qwen": ("qwen", "qwen", "scores_qwen.csv"), "llama": ("llama_try5", "llama", "scores_llama.csv"),
           "mistral": ("mistral", "mistral", "scores_mistral.csv"),
           "m3": ("ws_validation", "ws", "scores_ws_all.csv")}  # all 1,320 rows (scores_ws.csv = TEST only)
INPUT_OF = {"calibration": C.INPUTS / "calibration.csv", "counterfactuals": C.INPUTS / "counterfactuals.csv",
            "controls_irrelevant": C.INPUTS / "controls_irrelevant.csv"}
EXPERT_RELEVANT_CONTROL = ("EU_GDPR_2016_p0659", "D03")


def files_of(method: str) -> dict[str, tuple[Path, Path]]:
    """Relative output path -> (frozen scores file, input file it scores) for one method."""
    folder, name, main = SOURCES[method]
    src = RES / folder
    out = {f"scores_{name}.csv": (src / main, C.PROVISIONS)}
    for kind, inp in INPUT_OF.items():
        out[f"validation/scores_{kind}.csv"] = (src / f"validation/scores_{kind}.csv", inp)
    for f in sorted(src.glob(f"v5/*/scores_{name}.csv")):
        out[str(f.relative_to(src))] = (f, C.INPUTS / "v5_sample.csv")
    return out


def qwen_gate_file(rel: str) -> Path:
    """Qwen's scores on the same input (the V5 files are gated by Qwen's main scores: same provisions)."""
    if rel.startswith("validation/"):
        return RES / "qwen" / rel
    return RES / "qwen/scores_qwen.csv"


def read(path: Path) -> pd.DataFrame:
    """A scores or input file, every column as text (no NaN), so files are written back unchanged."""
    return pd.read_csv(path, keep_default_na=False, dtype=str)


def transform(scores: pd.DataFrame, rel: str, inp: Path, steps: list[str], binding: dict) -> pd.DataFrame:
    """Apply the post-processing steps, in order, to one scores file."""
    for step in steps:
        if step == "provision_enforcement":
            scores = P.provision_enforcement(scores)
        elif step == "binding_gate":
            scores = P.binding_gate(scores, read(inp), binding)
        elif step == "qwen_gate":
            scores = P.relevance_gate(scores, read(qwen_gate_file(rel)))
    return scores


def write_post(folder: Path, files: dict, steps: list[str], binding: dict) -> None:
    """A NEW method folder: every scores file of the source, post-processed with `steps`."""
    if folder.exists():
        sys.exit(f"{folder} exists: not overwritten")
    for rel, (src, inp) in files.items():
        out = folder / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if steps:
            transform(read(src), rel, inp, steps, binding)[SCORE_COLUMNS].to_csv(out, index=False)
        else:
            shutil.copyfile(src, out)  # original: byte copy


def write_m1(folder: Path, switches: dict) -> None:
    """A NEW rules folder scored by M1 with the given switches (all provisions and validation inputs)."""
    m1 = M1(**switches)

    def score_file(prov: pd.DataFrame) -> pd.DataFrame:
        """Score every row of `prov` with this M1 and return the scores in the shared format."""
        rows = [{"provision_id": r.provision_id, "dimension": r.dimension, "method": "rules",
                 **m1.score(r.text_en, r.dimension, r.instrument_id)} for r in prov.itertuples()]
        return pd.DataFrame(rows)[SCORE_COLUMNS]
    C.write_scores(folder, "rules", score_file)


def metric(s: pd.DataFrame, check: str, starts: str) -> float:
    """Value of the first validation_summary row of `check` whose metric starts with `starts`."""
    row = s[(s.check == check) & s.metric.str.startswith(starts)]
    return float(row.value.iloc[0]) if len(row) else float("nan")


def v9_without_expert_control(folder: Path) -> float:
    """V9 off-topic share (controls judged not relevant) without the control the expert judged relevant."""
    c = read(folder / "validation/scores_controls_irrelevant.csv")
    c = c[~((c.provision_id == EXPERT_RELEVANT_CONTROL[0]) & (c.dimension == EXPERT_RELEVANT_CONTROL[1]))]
    return round(float((~P.is_true(c.relevant)).mean()), 4)


def evaluate(method: str, variant: str, folder: Path, d: pd.DataFrame, ref_idx: pd.DataFrame | None) -> tuple[dict, pd.DataFrame]:
    """Validate, index, V13: one row of the summary table."""
    name = SOURCES[method][1]
    s, idx = C.validate(folder, name), C.index(folder, name)
    ranked = [j for j in idx.index if j != "Italy+EU"]
    rho = 1.0 if ref_idx is None else spearmanr(ref_idx.loc[ranked, "index"], idx.loc[ranked, "index"]).statistic
    v11 = s[(s.check == "V11") & (s.threshold != "info")].value.astype(float)
    row = {"method": method, "variant": variant, "checks passed": C.passed(s),
           "V2 no valid evidence": metric(s, "V2", "share"), "V7 right": metric(s, "V7", "share right"),
           "V8 score": metric(s, "V8", "share of pairs respected (score"), "V9 AISR": metric(s, "V9", "AI Safety"),
           "V9 off-topic": metric(s, "V9", "irrelevant"), "V9 off-topic w/o GDPR control":
           v9_without_expert_control(folder), "V11 max share": round(v11.max(), 4),
           "index rho vs original": round(float(rho), 3)}
    # V13 items of stratum D are off-topic controls: their scores are in the controls file, not the main one
    scored = pd.concat([read(folder / f"scores_{name}.csv"), read(folder / "validation/scores_controls_irrelevant.csv")])
    m = v13.method_row(v13.with_scores(d, scored.drop_duplicates(["provision_id", "dimension"]), method), method)
    row.update({f"V13 {k}": v for k, v in m.items() if k != "method"})
    return row, idx


def plan(method: str) -> list[tuple[str, str, list[str]]]:
    """(variant, source, post-processing steps); source "frozen" or the name of an M1 variant folder."""
    post = [("original", "frozen", []), ("provision_enforcement", "frozen", ["provision_enforcement"]),
            ("binding_gate", "frozen", ["binding_gate"])]
    gate = [] if method == "qwen" else ["qwen_gate"]
    if gate:
        post.append(("qwen_gate", "frozen", gate))
    post.append(("all_post", "frozen", ["provision_enforcement", "binding_gate", *gate]))
    if method == "rules":
        post += [("m1_text_fixes", "m1", []), ("m1_narrow_d07", "m1", []),
                 ("m1_all", "m1", ["binding_gate", "qwen_gate"])]
    return post


M1_SWITCHES = {"m1_text_fixes": {"clean_text": True, "extra_keywords": True}, "m1_narrow_d07": {"narrow_d07": True},
               "m1_all": {"clean_text": True, "extra_keywords": True, "narrow_d07": True,
                          "law_level_enforcement": False}}


def build(out: Path, method: str, variant: str, source: str, steps: list[str], binding: dict) -> Path:
    """Write one variant folder (M1 variants: M1 rerun first, then the post-processing on top)."""
    folder = out / method / variant
    if source == "frozen":
        write_post(folder, files_of(method), steps, binding)
        return folder
    raw = out / method / f"_{variant}_m1_raw"
    write_m1(raw if steps else folder, M1_SWITCHES[variant])
    if steps:
        files = {str(f.relative_to(raw)): (f, inp) for rel, (_, inp) in files_of("rules").items()
                 for f in [raw / rel] if f.exists()}
        write_post(folder, files, steps, binding)
    return folder


def main():
    """Build, validate and compare every variant; write v13_variants.csv and print the main columns."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=C.REPO / "results/supplementary/v13_variants")
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: not overwritten (choose another --out)")
    binding = {i["id"]: i["binding"] for i in load_codebook()["instruments"]}
    d = v13.llm_majority(v13.load(v13.SAMPLE / "v13_sheet_v2_codified.xlsx", v13.SAMPLE / "v13_key.csv"))
    rows = []
    for method in SOURCES:
        ref_idx = None
        for variant, source, steps in plan(method):
            folder = build(a.out, method, variant, source, steps, binding)
            row, idx = evaluate(method, variant, folder, d, ref_idx)
            ref_idx = idx if ref_idx is None else ref_idx
            rows.append(row)
            print(f"{method:8s} {variant:22s} checks {row['checks passed']:6s} V13 relevance "
                  f"{row['V13 agreement']:.2f} kappa {row['V13 cohen_kappa']:.2f}", flush=True)
    pd.DataFrame(rows).round(3).to_csv(a.out / "v13_variants.csv", index=False)


if __name__ == "__main__":
    main()

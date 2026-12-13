"""C4. Rerun M3 (weak supervision), the index of every method, V6 (agreement) and V12 (index sensitivity).

All four are rerun from the repository. Each output is compared with the saved one, and the comparison log is
printed and stored in command.json.

Steps (each writes a new folder, nothing is overwritten):
  m3         src/tier2/m3_ws.run_m3 on the five methods' scores -> <out>/m3_<set>/ (scores_ws.csv, votes_*.csv,
             lf_summary.csv, end_vs_label.csv). Needs bge-m3 embeddings of the 1,320 provisions (text_en): computed
             with sentence-transformers BAAI/bge-m3 (normalised) unless --emb points to a saved .npy.
             Compared with the saved M3 of the set. --set frozen reproduces results/tier2/method_runs/ws/ (inputs of 7 December,
             rules v2): identical except `enforcement`, now per provision (codebook changelog 2026-12-11). --set
             final reruns M3 with rules v3 as a labeling function, which results/tier2/final/scores/m3/
             (converted from ws/, not rerun) did not do.
  agreement  src/tier2/aggregate on the six methods -> <out>/agreement_<set>/: index per jurisdiction (results_*.csv,
             index_*.csv), V12 (v12_*.csv), V6 Krippendorff alpha on the TEST rows and on all rows
             (agreement_*.csv), disagreements of >= 2 levels (disagreements_*.csv).
             The index is compared with scripts/tier2/index_and_stri.py (results/tier2/method_runs/index/<method>/index.csv).

    PYTHONPATH=src python scripts/tier2/run_m3_agreement.py [--set final] [--steps m3 agreement] \
        [--emb data/processed/tier2/emb_bge_m3.npy] [--out results/tier2/final]
(--out default: results/tier2/final/ for --set final, results/tier2/method_runs/ for --set frozen)
Output folders: <out>/m3_<set>/ and <out>/agreement_<set>/, each with command.json (command, seed, comparison log).
--set final  = results/tier2/final/scores/<method>/ (codebook changelog 2026-12-11, rules v3; default)
--set frozen = the scores of 7 December (rules v2, ws/), as in results/tier2/method_runs/aggregation/*_v2_*.csv
Seed 0 (Snorkel label model, held-out split, logistic regression). Refuses to overwrite.

Inputs:  the six methods' scores of the set (final: results/tier2/final/scores/<method>/scores_<name>.csv;
         frozen: results/tier2/method_runs/{rules,nli,qwen,llama_try5,mistral,ws}/scores_<name>.csv),
         data/processed/tier2/provisions_v3/provisions.csv, data/processed/tier2/split_v1/test/provisions.csv,
         docs/tier2/codebook.yaml, --emb (bge-m3 embeddings, computed and saved there if missing),
         saved index.csv files and (frozen) results/tier2/method_runs/aggregation/*_v2_*.csv for the comparisons
Outputs: <out>/m3_<set>/ and <out>/agreement_<set>/ (files listed above), each with command.json
Seed:    0 (fixed inside src/tier2/m3_ws.py)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from tier2 import aggregate as A
from tier2 import m3_ws as M3

REPO = Path(__file__).resolve().parents[2]

RESULTS = REPO / "results/tier2/method_runs"  # the method runs (scores as produced); final v3 scores: results/tier2/final/
PROV = REPO / "data/processed/tier2/provisions_v3/provisions.csv"
TEST = REPO / "data/processed/tier2/split_v1/test/provisions.csv"
CODEBOOK = REPO / "docs/tier2/codebook.yaml"
PE = REPO / "results/tier2/final/scores"
SETS = {
    "final": {"rules": PE / "rules/scores_rules.csv", "nli": PE / "nli/scores_nli.csv",
              "qwen": PE / "qwen/scores_qwen.csv", "llama": PE / "llama/scores_llama.csv",
              "mistral": PE / "mistral/scores_mistral.csv", "ws": PE / "m3/scores_ws.csv"},
    "frozen": {"rules": RESULTS / "rules/scores_rules.csv", "nli": RESULTS / "nli/scores_nli.csv",
               "qwen": RESULTS / "qwen/scores_qwen.csv", "llama": RESULTS / "llama_try5/scores_llama.csv",
               "mistral": RESULTS / "mistral/scores_mistral.csv", "ws": RESULTS / "ws/scores_ws.csv"},
}
INDEX_FOLDER = {"rules": "rules", "nli": "nli", "qwen": "qwen", "llama": "llama", "mistral": "mistral", "ws": "m3"}


def embeddings(prov: pd.DataFrame, path: Path | None) -> np.ndarray:
    """Return the bge-m3 embeddings of the provisions: load them from `path`, or compute them and save them there."""
    if path and path.exists():
        emb = np.load(path)
        assert len(emb) == len(prov), f"{path}: {len(emb)} rows, {len(prov)} provisions"
        return emb
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("BAAI/bge-m3")
    emb = model.encode(prov.text_en.tolist(), batch_size=16, normalize_embeddings=True, show_progress_bar=True)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, emb)
    return emb


def step_m3(prov, S, cb, emb_path, out: Path, set_name: str) -> list[str]:
    """Rerun M3 on the five methods' scores into `out`; return log lines comparing it with the saved M3 of the set."""
    general = {i["id"]: int(i["general_enforcement"]) for i in cb["instruments"]}
    inputs = {m: S[m] for m in ("rules", "nli", "qwen", "llama", "mistral")}
    ws = M3.run_m3(prov, inputs, embeddings(prov, emb_path), cb["lexicons"], general, out)
    ref = A.read(SETS[set_name]["ws"])
    m = ws.merge(ref, on=["provision_id", "dimension"], suffixes=("", "_saved"))
    lines = [f"m3: {len(ws)} rows written to {out}"]
    for c in ("relevant", "strength", "breadth", "enforcement_text", "enforcement"):
        same = (m[c].astype(str) == m[f"{c}_saved"].astype(str)).mean()
        lines.append(f"  {c}: identical to {SETS[set_name]['ws'].relative_to(REPO)} on {same:.4f} of rows")
    return lines


def test_rows(prov: pd.DataFrame) -> np.ndarray:
    """Boolean mask of the provision x dimension rows that are in the TEST side of the split."""
    test = A.read(TEST)[["provision_id", "dimension"]].drop_duplicates()
    keys = prov[["provision_id", "dimension"]].merge(test, how="left", indicator=True)  # left merge keeps prov order
    return keys["_merge"].eq("both").to_numpy()


def write_tables(prov, S, cb, out: Path, tag: str) -> pd.DataFrame:
    """Write results, index, V12, V6 agreement and disagreement tables into `out`; return the index table."""
    out.mkdir(parents=True)
    inst = {i["id"]: i for i in cb["instruments"]}
    dims = sorted(prov.dimension.unique())
    res, idx, v12 = [], [], []
    for m, df in S.items():
        r, i = A.results_table(df, prov, inst, dims, m)
        res.append(r); idx.append(i.reset_index()); v12.append(A.v12_sensitivity(df, prov, inst, dims, m))
    pd.concat(res).to_csv(out / f"results{tag}.csv", index=False)
    idx = pd.concat(idx)
    idx.to_csv(out / f"index{tag}.csv", index=False)
    pd.concat(v12).to_csv(out / f"v12{tag}.csv", index=False)
    pd.concat([A.agreement(S, test_rows(prov), "test"), A.agreement(S, np.ones(len(prov), bool), "all")]) \
        .to_csv(out / f"agreement{tag}.csv", index=False)
    A.disagreements(S, prov).to_csv(out / f"disagreements{tag}.csv", index=False)
    return idx


def compare_index(idx: pd.DataFrame, methods, set_name: str) -> list[str]:
    """Log lines: max difference between each method's index and its saved index.csv."""
    lines = []
    for m in methods:   # same index as scripts/tier2/index_and_stri.py
        ref_file = (PE / INDEX_FOLDER[m] / "index/index.csv" if set_name == "final"
                    else RESULTS / "index" / INDEX_FOLDER[m] / "index.csv")
        ref = pd.read_csv(ref_file).set_index("jurisdiction")["index"]
        ours = idx[idx.method == m].set_index("jurisdiction")["index"]
        diff = (ours - ref.reindex(ours.index)).abs().max()
        lines.append(f"  index {m}: max difference with {ref_file.relative_to(REPO)} = {diff:.2e}")
    return lines


def compare_frozen(out: Path, tag: str) -> list[str]:
    """Log lines: V6, index and V12 compared with the saved aggregation files (notebook of 7 December)."""
    tagv2 = "_v2_llama_mistral_nli_qwen_rules"
    rd = lambda f: pd.read_csv(RESULTS / f"aggregation/{f}{tagv2}.csv")  # noqa: E731
    new = lambda f: pd.read_csv(out / f"{f}{tag}.csv")  # noqa: E731
    ag = rd("agreement").merge(new("agreement"), on=["rows", "axis", "group"], suffixes=("_s", "_n"))
    lines = [f"  V6: max alpha difference with aggregation/agreement{tagv2}.csv = "
             f"{(ag.alpha_s - ag.alpha_n).abs().max():.4f}"]
    ix = rd("index").merge(new("index"), on=["method", "jurisdiction"], suffixes=("_s", "_n"))
    lines.append(f"  index: max difference = {(ix.index_s - ix.index_n).abs().max():.4f}, "
                 f"same ranks: {bool((ix.rank_s.fillna(0) == ix.rank_n.fillna(0)).all())}")
    v = rd("v12").merge(new("v12"), on=["method", "variant"], suffixes=("_s", "_n"))
    changed = v[(v.spearman_rho_s - v.spearman_rho_n).abs() > 1e-9]
    lines.append(f"  V12: {len(v) - len(changed)}/{len(v)} rho identical; same pass/fail for all: "
                 f"{bool((v['pass (>=0.8)_s'] == v['pass (>=0.8)_n']).all())}")
    lines += [f"    {r.method} / {r.variant}: rho {r.spearman_rho_s} -> {r.spearman_rho_n} "
              "(law level applied at aggregation, codebook changelog 2026-12-11)" for r in changed.itertuples()]
    return lines


def step_agreement(prov, S, cb, out: Path, set_name: str) -> list[str]:
    """Write the index, V12, V6 and disagreement tables into `out`; return log lines comparing them with saved ones."""
    tag = "_" + set_name
    idx = write_tables(prov, S, cb, out, tag)
    lines = [f"agreement: written to {out}"] + compare_index(idx, S, set_name)
    if set_name == "frozen":
        lines += compare_frozen(out, tag)
    return lines


def main():
    """Run the chosen steps on the chosen score set and write command.json in each output folder."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), default="final")
    ap.add_argument("--steps", nargs="+", default=["m3", "agreement"], choices=["m3", "agreement"])
    ap.add_argument("--emb", type=Path, default=REPO / "data/processed/tier2/emb_bge_m3.npy",
                    help="bge-m3 embeddings of provisions_v3 (recomputed and saved here if missing)")
    ap.add_argument("--out", type=Path, default=None,
                    help="parent folder of m3_<set>/ and agreement_<set>/ (default: results/tier2/final/ for --set final, "
                         "results/tier2/method_runs/ for --set frozen)")
    a = ap.parse_args()
    a.out = a.out or (PE.parent if a.set == "final" else RESULTS)
    targets = {s: a.out / f"{s}_{a.set}" for s in a.steps}
    if any(t.exists() for t in targets.values()):
        sys.exit(f"{[str(t) for t in targets.values() if t.exists()]} exist: not overwritten")
    cb = yaml.safe_load(CODEBOOK.read_text())
    prov = A.read(PROV)
    S = A.aligned(prov, {m: A.read(p) for m, p in SETS[a.set].items()})
    log = []
    if "m3" in a.steps:
        log += step_m3(prov, S, cb, a.emb, targets["m3"], a.set)
    if "agreement" in a.steps:
        log += step_agreement(prov, S, cb, targets["agreement"], a.set)
    for t in targets.values():
        (t / "command.json").write_text(json.dumps({
            "command": "PYTHONPATH=src python scripts/tier2/run_m3_agreement.py " + " ".join(sys.argv[1:]),
            "set": a.set, "seed": 0, "log": log}, indent=1))
    print("\n".join(log))


if __name__ == "__main__":
    main()

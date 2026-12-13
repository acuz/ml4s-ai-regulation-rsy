"""Build the inputs shared by every method for the validation protocol.

Each file has the columns of provisions.csv,
so every method scores it exactly like provisions.csv (same script, same settings):

  calibration.csv         V3  the 8 worked examples of the codebook (provision_id CAL_p0001..)
  counterfactuals.csv     V7  edited provisions, provision_id "<id>__CFn"; plus counterfactuals_log.csv
                              (text before / after, occurrences replaced)
  controls_irrelevant.csv V9  per dimension, 20 provisions retrieved for an unrelated dimension
  v5_sample.csv           V5  100 provisions drawn at random (seed), rescored for stability (rerun, variants);
                              until 12 Dec drawn in history/notebooks/tier2/m4_qwen.ipynb with the same line (identical file)

    .venv/bin/python scripts/tier2/make_validation_inputs.py \
        --provisions data/processed/tier2/provisions_v3/provisions.csv --out data/processed/tier2/validation_inputs/

Counterfactual edits (tier2.counterfactuals.TRANSFORMS) are applied to English rows only, at most 200 per edit type,
spread over texts. Irrelevant controls are English provisions retrieved for one of two dimensions fixed in advance
as unrelated (UNRELATED below) and not retrieved for the dimension itself.

Inputs:  --provisions (provisions.csv), docs/tier2/codebook.yaml (calibration examples)
Outputs: <out>/calibration.csv, <out>/counterfactuals.csv, <out>/counterfactuals_log.csv,
         <out>/controls_irrelevant.csv, <out>/v5_sample.csv
Seed:    --seed (default 0): one generator for the counterfactuals then the controls; V5 uses pandas
         sample(random_state=seed)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tier2.counterfactuals import TRANSFORMS
from tier2.format_check import PROVISION_COLUMNS
from tier2.instruments import load_codebook


MAX_PER_CF = 200
V5_N = 100
N_IRRELEVANT = 20
# V9: dimensions with no topical overlap (fixed in advance, 2026-12-02; see codebook changelog)
UNRELATED = {"D01": ["D03", "D08"], "D02": ["D03", "D06"], "D03": ["D06", "D08"], "D04": ["D08", "D10"],
             "D05": ["D03", "D08"], "D06": ["D03", "D08"], "D07": ["D05", "D06"], "D08": ["D05", "D06"],
             "D09": ["D05", "D06"], "D10": ["D03", "D08"], "D11": ["D06", "D10"]}


def parse_args() -> argparse.Namespace:
    """Read the command line; stop if --out already exists (results are never overwritten)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--provisions", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        sys.exit(f"{args.out} exists: not overwritten (choose a new folder)")
    return args


def as_provisions(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with exactly the provisions.csv columns, adding missing ones as empty strings."""
    for c in PROVISION_COLUMNS:
        if c not in df:
            df[c] = ""
    return df[PROVISION_COLUMNS]


def stratified(df: pd.DataFrame, n: int, rng) -> pd.DataFrame:
    """At most n rows, random (seed) and spread over texts (round robin over instruments)."""
    df = df.iloc[rng.permutation(len(df))]
    df = df.assign(_k=df.groupby("instrument_id").cumcount()).sort_values(["_k", "instrument_id"], kind="stable")
    return df.head(n).drop(columns="_k")


def calibration(cb: dict) -> pd.DataFrame:
    """V3: the codebook calibration examples as provision rows (ids CAL_p0001...)."""
    cal = pd.DataFrame([{"provision_id": f"CAL_p{i + 1:04d}", "instrument_id": "CALIBRATION", "jurisdiction": "none",
                         "dimension": ex["dimension"], "text_en": ex["text"], "language": "en"}
                        for i, ex in enumerate(cb["examples_calibration"])])
    return as_provisions(cal)


def counterfactuals(prov: pd.DataFrame, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    """V7: apply every edit type to the English rows; keep at most MAX_PER_CF edited rows per type.

    Returns (edited provisions, log with the text before and after each edit)."""
    eng = prov[prov.language == "en"]
    cf_rows, log = [], []
    for cf, (edit, axis, _, _) in TRANSFORMS.items():
        edited = [(r, *edit(r.text_en)) for r in eng.itertuples()]
        ok = pd.DataFrame([{**r._asdict(), "text_after": t, "n_replaced": n} for r, t, n in edited
                           if n > 0 and t.strip() and t != r.text_en])
        if ok.empty:
            print(f"  {cf}: no eligible provision")
            continue
        ok = stratified(ok.drop(columns="Index"), MAX_PER_CF, rng)
        # one row per edited provision, with the edit type in the id (<provision_id>__<cf>)
        cf_rows.append(ok[PROVISION_COLUMNS].assign(provision_id=ok.provision_id + f"__{cf}", text_en=ok.text_after))
        log.append(ok.assign(cf_id=cf, axis=axis, text_before=ok.text_en)[
            ["cf_id", "axis", "provision_id", "dimension", "instrument_id", "n_replaced", "text_before", "text_after"]])
        print(f"  {cf}: {len(ok)} edited rows (eligible {sum(1 for _, t, n in edited if n > 0 and t.strip())})")
    return as_provisions(pd.concat(cf_rows, ignore_index=True)), pd.concat(log, ignore_index=True)


def irrelevant_controls(prov: pd.DataFrame, rng) -> pd.DataFrame:
    """V9: per dimension, English provisions retrieved for an unrelated dimension and not for this one."""
    ctrl = []
    for d, others in UNRELATED.items():
        own = set(prov[prov.dimension == d].provision_id)
        pool = prov[prov.dimension.isin(others) & ~prov.provision_id.isin(own) & (prov.language == "en")]
        pool = pool.drop_duplicates("provision_id")
        ctrl.append(stratified(pool, N_IRRELEVANT, rng).assign(dimension=d, rank="", score_bm25="", score_dense="",
                                                               score_hybrid=""))
    return as_provisions(pd.concat(ctrl))


def main() -> None:
    """Write the calibration, counterfactual, irrelevant-control and V5 input files into a new --out folder."""
    args = parse_args()
    args.out.mkdir(parents=True)
    prov = pd.read_csv(args.provisions, keep_default_na=False)
    calibration(load_codebook()).to_csv(args.out / "calibration.csv", index=False)
    # one generator, used first by the counterfactuals and then by the controls (this order fixes the files)
    rng = np.random.default_rng(args.seed)
    cf, log = counterfactuals(prov, rng)
    cf.to_csv(args.out / "counterfactuals.csv", index=False)
    log.to_csv(args.out / "counterfactuals_log.csv", index=False)
    ctrl = irrelevant_controls(prov, rng)
    ctrl.to_csv(args.out / "controls_irrelevant.csv", index=False)
    # V5 stability sample: the same 100 provisions are rescored by every method (rerun, prompt or cue variants)
    prov.sample(V5_N, random_state=args.seed).to_csv(args.out / "v5_sample.csv", index=False)
    print(f"calibration 8, counterfactuals {len(cf)}, irrelevant controls {len(ctrl)}, V5 sample {V5_N}"
          f" -> {args.out}")


if __name__ == "__main__":
    main()

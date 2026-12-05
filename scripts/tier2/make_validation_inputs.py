"""Inputs shared by every method for the validation protocol. Each file has the columns of provisions.csv,
so every method scores it exactly like provisions.csv (same script, same settings):

  calibration.csv         V3  the 8 worked examples of the codebook (provision_id CAL_p0001..)
  counterfactuals.csv     V7  edited provisions, provision_id "<id>__CFn"; plus counterfactuals_log.csv
                              (text before / after, occurrences replaced)
  controls_irrelevant.csv V9  per dimension, 20 provisions retrieved for an unrelated dimension

    .venv/bin/python scripts/tier2/make_validation_inputs.py \
        --provisions data/processed/tier2/provisions_v3/provisions.csv --out data/processed/tier2/validation_inputs/
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tier2.counterfactuals import TRANSFORMS  # noqa: E402
from tier2.format_check import PROVISION_COLUMNS  # noqa: E402
from tier2.instruments import load_codebook  # noqa: E402

MAX_PER_CF = 200
N_IRRELEVANT = 20
# V9: dimensions with no topical overlap (fixed in advance, 2026-12-02; see codebook changelog)
UNRELATED = {"D01": ["D03", "D08"], "D02": ["D03", "D06"], "D03": ["D06", "D08"], "D04": ["D08", "D10"],
             "D05": ["D03", "D08"], "D06": ["D03", "D08"], "D07": ["D05", "D06"], "D08": ["D05", "D06"],
             "D09": ["D05", "D06"], "D10": ["D03", "D08"], "D11": ["D06", "D10"]}

ap = argparse.ArgumentParser()
ap.add_argument("--provisions", type=Path, required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
if args.out.exists():
    sys.exit(f"{args.out} exists: not overwritten (choose a new folder)")
args.out.mkdir(parents=True)

prov = pd.read_csv(args.provisions, keep_default_na=False)
cb = load_codebook()


def as_provisions(df: pd.DataFrame) -> pd.DataFrame:
    for c in PROVISION_COLUMNS:
        if c not in df:
            df[c] = ""
    return df[PROVISION_COLUMNS]


# V3 calibration examples
cal = pd.DataFrame([{"provision_id": f"CAL_p{i + 1:04d}", "instrument_id": "CALIBRATION", "jurisdiction": "none",
                     "dimension": ex["dimension"], "text_en": ex["text"], "language": "en"}
                    for i, ex in enumerate(cb["examples_calibration"])])
as_provisions(cal).to_csv(args.out / "calibration.csv", index=False)


def stratified(df: pd.DataFrame, n: int, rng) -> pd.DataFrame:
    """At most n rows, random (seed) and spread over texts (round robin over instruments)."""
    df = df.iloc[rng.permutation(len(df))]
    df = df.assign(_k=df.groupby("instrument_id").cumcount()).sort_values(["_k", "instrument_id"], kind="stable")
    return df.head(n).drop(columns="_k")


# V7 counterfactuals: on English provision x dimension rows of provisions.csv
rng = np.random.default_rng(args.seed)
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
    for r in ok.itertuples():
        cf_rows.append({**{c: getattr(r, c) for c in PROVISION_COLUMNS}, "provision_id": f"{r.provision_id}__{cf}",
                        "text_en": r.text_after})
        log.append({"cf_id": cf, "axis": axis, "provision_id": r.provision_id, "dimension": r.dimension,
                    "instrument_id": r.instrument_id, "n_replaced": r.n_replaced,
                    "text_before": r.text_en, "text_after": r.text_after})
    print(f"  {cf}: {len(ok)} edited rows (eligible {sum(1 for _, t, n in edited if n > 0 and t.strip())})")
as_provisions(pd.DataFrame(cf_rows)).to_csv(args.out / "counterfactuals.csv", index=False)
pd.DataFrame(log).to_csv(args.out / "counterfactuals_log.csv", index=False)

# V9 irrelevant provisions: retrieved for an unrelated dimension, not retrieved for the dimension itself
ctrl = []
for d, others in UNRELATED.items():
    own = set(prov[prov.dimension == d].provision_id)
    pool = prov[prov.dimension.isin(others) & ~prov.provision_id.isin(own) & (prov.language == "en")]
    pool = pool.drop_duplicates("provision_id")
    pick = stratified(pool, N_IRRELEVANT, rng).assign(dimension=d, rank="", score_bm25="", score_dense="",
                                                      score_hybrid="")
    ctrl.append(pick)
as_provisions(pd.concat(ctrl)).to_csv(args.out / "controls_irrelevant.csv", index=False)
print(f"calibration 8, counterfactuals {len(cf_rows)}, irrelevant controls {sum(map(len, ctrl))} -> {args.out}")

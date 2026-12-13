"""M1 try on one side of the tune / test split: score the provisions and validation inputs, then validate.

Codebook changelog 2026-12-04. The provisions and the validation inputs are scored with the current
src/tier2/m1_rules.py (switches of the chosen scoring version), then src/tier2/validate.py is run on them and
the validation metrics of all tries in <root>/<side>/ are printed side by side. Seconds, no GPU.
Output <root>/<side>/<name>/ with a snapshot of m1_rules.py + codebook.yaml. Never overwrites.

    .venv/bin/python scripts/tier2/m1_try.py --split data/processed/tier2/split_v1 --side tune \
        --name try1 --root data/processed/tier2/scores_rules_v2
Final run (frozen rules): --side test --full-provisions .../provisions_v3/provisions.csv
(also writes all/scores_rules.csv, the deliverable).

Inputs:  <split>/<side>/provisions.csv, <split>/<side>/validation_inputs/{calibration,controls_irrelevant,
         counterfactuals,v5_sample}.csv, optionally --full-provisions; src/tier2/m1_rules.py, docs/tier2/codebook.yaml
Outputs: <root>/<side>/<name>/: scores_rules.csv, validation/scores_<input>.csv, v5/rerun/scores_rules.csv,
         validation_report/, snapshot/ (m1_rules.py, codebook.yaml, switches.json), and with --full-provisions
         all/scores_rules.csv
Seed:    deterministic (rules)
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

import tier2.llm_runs as R
from tier2.format_check import SCORE_COLUMNS, check_scores
from tier2.instruments import CODEBOOK
from tier2.m1_rules import M1
from tier2.scoring_version import VERSIONS, m1_switches, set_version

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    """Score one side of the split with the current M1, validate it and print the comparison of all tries."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--side", choices=["tune", "test"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--full-provisions", type=Path)
    ap.add_argument("--version", choices=VERSIONS, help="M1 rules: v3 (tier2/scoring_version.py M1_V3, final) or v2 (frozen rules v2); default TIER2_VERSION, else v3")
    a = ap.parse_args()
    print('scoring version:', set_version(a.version))
    out, S = a.root / a.side / a.name, a.split / a.side
    if out.exists():
        sys.exit(f"{out} exists: not overwritten (choose a new try name)")
    (out / "snapshot").mkdir(parents=True)
    for p in (ROOT / "src/tier2/m1_rules.py", CODEBOOK):
        shutil.copy(p, out / "snapshot" / p.name)

    m1 = M1(**m1_switches())
    (out / "snapshot" / "switches.json").write_text(__import__("json").dumps(m1_switches(), indent=2) + "\n")

    def score(src: Path, dst: Path) -> pd.DataFrame:
        """Score every row of the provisions file `src` with M1, write the scores to `dst` and return them."""
        prov = pd.read_csv(src, keep_default_na=False)
        df = pd.DataFrame([{"provision_id": r.provision_id, "dimension": r.dimension, "method": "rules",
                            **m1.score(r.text_en, r.dimension, r.instrument_id)} for r in prov.itertuples()])[SCORE_COLUMNS]
        dst.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(dst, index=False)
        return df


    prov = S / "provisions.csv"
    if a.full_provisions:
        full = score(a.full_provisions, out / "all/scores_rules.csv")
        problems = check_scores(full, pd.read_csv(a.full_provisions, keep_default_na=False))
        print("format check (all provisions):", "; ".join(problems) or "OK")
        keys = pd.read_csv(prov, keep_default_na=False)[["provision_id", "dimension"]]
        full.merge(keys).to_csv(out / "scores_rules.csv", index=False)
    else:
        score(prov, out / "scores_rules.csv")
    for f in ("calibration", "controls_irrelevant", "counterfactuals"):
        score(S / f"validation_inputs/{f}.csv", out / f"validation/scores_{f}.csv")
    # V5 for a deterministic method: a second run of the same code (expected alpha = 1)
    score(S / "validation_inputs/v5_sample.csv", out / "v5/rerun/scores_rules.csv")
    r = subprocess.run([sys.executable, str(ROOT / "src/tier2/validate.py"), "--method", "rules", "--provisions", str(prov),
                        "--scores", str(out / "scores_rules.csv"), "--inputs", str(S / "validation_inputs"),
                        "--input-scores", str(out / "validation"), "--rerun-scores", str(out / "v5/rerun/scores_rules.csv"),
                        "--out", str(out / "validation_report")], capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stderr)
    print(r.stdout.split("\n-> ")[0].split("V7 per transformation:")[1])  # per-transformation table
    pd.set_option("display.width", 200)
    print(R.compare(a.root, a.side).to_string())


if __name__ == "__main__":
    main()

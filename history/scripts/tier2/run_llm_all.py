"""All LLM runs of one method, in order (same steps as notebooks/tier2/m4_qwen.ipynb). Resumable, skips done steps.

    caffeinate -dimsu .venv/bin/python scripts/tier2/run_llm_all.py --method qwen \
        --tier2 data/processed/tier2 --out data/processed/tier2/scores_qwen_v1
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

import tier2.llm_scoring as L

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="qwen", choices=L.MODELS)
    ap.add_argument("--tier2", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--host", default="http://localhost:11434")
    args = ap.parse_args()
    T, OUT, M = args.tier2, args.out, args.method
    PROV, DEV, INPUTS = T / "provisions_v3/provisions.csv", T / "dev_sample_v2/dev_sample.csv", T / "validation_inputs"
    run = lambda src, out, **kw: L.score_file(src, out, method=M, host=args.host, **kw)  # noqa: E731

    print("== step 0: test on 20 dev provisions", flush=True)
    run(DEV, OUT / f"dev_test/scores_{M}.csv", limit=20, log_every=5)
    print("== step 1: main run", flush=True)
    run(PROV, OUT / f"scores_{M}.csv")
    print("== step 2: validation inputs", flush=True)
    for name in ("calibration", "controls_irrelevant", "counterfactuals"):
        run(INPUTS / f"{name}.csv", OUT / f"validation/scores_{name}.csv")
    print("== step 3: V5 stability", flush=True)
    v5 = INPUTS / "v5_sample.csv"
    if not v5.exists():
        pd.read_csv(PROV, keep_default_na=False).sample(100, random_state=0).to_csv(v5, index=False)
    for variant in ("base", "reverse_fewshot", "paraphrase"):
        run(v5, OUT / f"v5/{'rerun' if variant == 'base' else variant}/scores_{M}.csv", variant=variant)
    print("== step 4: V10 originals", flush=True)
    run(PROV, OUT / f"scores_{M}_original.csv", text_col="text_original", only_languages=["ko", "zh", "it", "pt"])
    print("== step 5: checks", flush=True)
    py = sys.executable
    subprocess.run([py, str(ROOT / "src/tier2/format_check.py"), "scores", str(OUT / f"scores_{M}.csv"), "--provisions", str(PROV)])
    reruns = [str(p) for p in sorted((OUT / "v5").glob(f"*/scores_{M}.csv"))]
    subprocess.run([py, str(ROOT / "src/tier2/validate.py"), "--method", M, "--provisions", str(PROV),
                    "--scores", str(OUT / f"scores_{M}.csv"), "--inputs", str(INPUTS),
                    "--input-scores", str(OUT / "validation"), "--rerun-scores", *reruns, "--out", str(OUT / "validation")])
    print("== done", flush=True)


if __name__ == "__main__":
    main()

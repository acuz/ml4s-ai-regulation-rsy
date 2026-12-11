"""Rebuild the Tier 1 inputs that need no LLM: corpora (without headings), embeddings and clusters.

It calls the unchanged functions of src/method3.py, but writes into a NEW folder (--out), never into
data/processed/m3/ where the saved runs live. The current code removes headings (strip_heading in src/data.py),
so `laws` here is the final corpus of the report (3,778 units).

    python scripts/tier1/build_runs.py corpus  --out data/processed/tier1/rebuild
    python scripts/tier1/build_runs.py embed   --out data/processed/tier1/rebuild --corpus laws --models mpnet bge e5 --device cuda
    python scripts/tier1/build_runs.py cluster --out data/processed/tier1/rebuild --corpus laws --models mpnet bge e5 \
           --methods kmeans ward_km hdbscan --seeds 0 1 2 3 4

Layout of --out (same as data/processed/m3/<corpus>/): <corpus>/corpus.csv, emb_<model>.npy,
clusters/<model>_<method>_k<k>/seed<s>.npy. Existing files are skipped, never overwritten.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402,F401  (puts src/ on the path)
import method3 as m3  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["corpus", "embed", "cluster"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--corpus", default="laws", choices=m3.CORPORA)
    ap.add_argument("--models", nargs="+", default=["mpnet"])
    ap.add_argument("--methods", nargs="+", default=["kmeans"], choices=m3.METHODS)
    ap.add_argument("--k", type=int, default=m3.K)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--laws-only", action="store_true", help="corpus step: build only the laws corpus")
    a = ap.parse_args()
    if a.out.resolve() == m3.M3.resolve():
        sys.exit("--out must not be data/processed/m3 (saved runs are never overwritten)")
    m3.M3 = a.out                                   # every method3 function now reads and writes under --out
    a.out.mkdir(parents=True, exist_ok=True)
    if a.step == "corpus":
        done = [c for c in m3.CORPORA if (a.out / c / "corpus.csv").exists()]
        if done:
            sys.exit(f"corpora already built in {a.out}: {done} (not overwritten)")
        if a.laws_only:                             # same steps as method3.build_corpora, laws only
            df = m3.law_units().reset_index(drop=True)
            df.insert(0, "unit_id", [f"l{i:05d}" for i in range(len(df))])
            df["normative"] = df.text.str.contains(m3.NORMATIVE)
            (a.out / "laws").mkdir(parents=True, exist_ok=True)
            df.to_csv(a.out / "laws" / "corpus.csv", index=False)
            print(f"laws: {len(df)} units, {df.n_words.sum():,} words")
        else:
            m3.build_corpora()                      # laws, abstracts, all, all_bal (abstracts need data/scholarship)
    elif a.step == "embed":
        for model in a.models:
            print(a.corpus, model, m3.embeddings(a.corpus, model, a.device).shape, flush=True)
    else:
        m3.run_clustering(a.corpus, a.models, a.methods, a.k, a.seeds, a.device)


if __name__ == "__main__":
    main()

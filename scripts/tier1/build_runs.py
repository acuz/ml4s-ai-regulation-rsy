"""Rebuild the Tier 1 inputs that need no LLM: corpora (without headings), embeddings and clusters.


It calls the unchanged functions of src/tier1/crr.py, but writes into a NEW folder (--out), never into
data/processed/m3/ where the saved runs live. The current code removes headings (strip_heading in src/data.py),
so `laws` here is the final corpus of the report (3,778 units).

    python scripts/tier1/build_runs.py corpus  --out data/processed/tier1/rebuild --laws-only
    python scripts/tier1/build_runs.py embed   --out data/processed/tier1/rebuild --corpus laws --models mpnet bge e5 --device cuda
    python scripts/tier1/build_runs.py cluster --out data/processed/tier1/rebuild --corpus laws --models mpnet bge e5 \\
           --methods kmeans ward_km hdbscan --seeds 0 1 2 3 4

Layout of --out (same as data/processed/m3/<corpus>/): <corpus>/corpus.csv, emb_<model>.npy,
clusters/<model>_<method>_k<k>/seed<s>.npy.

Existing files (rule of scripts/tier1/common.py may_rebuild):
  - a file that is NOT in git is rebuilt every time: it is a local copy, the code is the reference;
  - a file that IS in git is kept, and rebuilt only with --force.
data/processed/tier1/rebuild/ is in .gitignore, so by default everything there is rebuilt.

Laws corpus (--corpus-source):
  auto  (default) from the raw law texts (scripts/download_laws.py) if all 24 are there; otherwise a copy of the
        saved final corpus data/processed/m3/laws_nohead/corpus.csv (in git; a full rebuild gives the same texts
        in the same order, checked at the end of scripts/kuma/b_tier1.sbatch)
  raw   from the raw law texts only: stops if one is missing
  saved copy of the saved final corpus (no raw texts needed)
--saved-corpus: the corpus copied by "saved" (default the final corpus). The first iteration, WITH headings, is
  data/processed/m3/laws/corpus.csv (3,996 units, in git); the current code cannot rebuild it from the raw texts
  (it removes headings), so its embeddings and clusters (B4 "laws_headings") are rebuilt from that saved copy:
    python scripts/tier1/build_runs.py corpus --out data/processed/tier1/rebuild_headings --laws-only \\
           --corpus-source saved --saved-corpus data/processed/m3/laws/corpus.csv

Inputs:  the raw law texts read by src/data.py (data/policy/, data/national_laws/, data/processed/translations/)
         or the saved corpus (--saved-corpus); abstracts need data/scholarship/ and data/conferences/;
         embed reads <out>/<corpus>/corpus.csv, cluster reads <out>/<corpus>/emb_<model>.npy
Outputs: <out>/<corpus>/corpus.csv, <out>/<corpus>/emb_<model>.npy,
         <out>/<corpus>/clusters/<model>_<method>_k<k>/seed<s>.npy and keywords_seed0.json
Seed:    corpus shuffle seed 0 (cap per document); clustering --seeds (default 0 1 2), seed s > 0 fits on 80%
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from common import ROOT, may_rebuild, provide_memory_pressure
from tier1 import crr
import pandas as pd


SAVED_LAWS = ROOT / "data/processed/m3/laws_nohead/corpus.csv"


def laws_from_raw() -> pd.DataFrame:
    """Same steps as crr.build_corpora, laws only."""
    df = crr.law_units().reset_index(drop=True)
    df.insert(0, "unit_id", [f"l{i:05d}" for i in range(len(df))])
    df["normative"] = df.text.str.contains(crr.NORMATIVE)
    return df


def write_laws(target: Path, source: str, saved: Path = SAVED_LAWS):
    """Write the laws corpus to `target`, from the raw texts or as a copy of `saved` (see --corpus-source).

    In "auto" mode the raw texts are used only if every source of the saved final corpus is present.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    if source in ("auto", "raw"):
        df = laws_from_raw()
        missing = sorted(set(pd.read_csv(SAVED_LAWS, usecols=["source"]).source) - set(df.source))
        if not missing:
            df.to_csv(target, index=False)
            print(f"laws: {len(df)} units, {df.n_words.sum():,} words (from the raw law texts)")
            return
        if source == "raw":
            sys.exit(f"raw law texts missing for {missing}: run python scripts/download_laws.py --dest data")
        print(f"raw law texts missing for {len(missing)} texts ({', '.join(missing)}): "
              f"using the saved final corpus {SAVED_LAWS.relative_to(ROOT)}")
    shutil.copyfile(saved, target)
    print(f"laws: {len(pd.read_csv(target))} units (copy of {saved.resolve().relative_to(ROOT).as_posix()})")


def main():
    """Run one step (corpus, embed or cluster) of the rebuild into --out."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["corpus", "embed", "cluster"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--corpus", default="laws", choices=crr.CORPORA)
    ap.add_argument("--models", nargs="+", default=["mpnet"])
    ap.add_argument("--methods", nargs="+", default=["kmeans"], choices=crr.METHODS)
    ap.add_argument("--k", type=int, default=crr.K)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--laws-only", action="store_true", help="corpus step: build only the laws corpus")
    ap.add_argument("--corpus-source", default="auto", choices=["auto", "raw", "saved"],
                    help="corpus step, laws: raw texts, the saved corpus in git, or auto (raw if complete)")
    ap.add_argument("--saved-corpus", type=Path, default=SAVED_LAWS,
                    help="corpus copied by --corpus-source saved (default: the final corpus, without headings)")
    ap.add_argument("--force", action="store_true", help="also rebuild files of --out that are in git")
    a = ap.parse_args()
    provide_memory_pressure()
    if a.out.resolve() == crr.M3.resolve():
        sys.exit("--out must not be data/processed/m3 (saved runs are never overwritten)")
    crr.M3 = a.out                                   # every crr function now reads and writes under --out
    a.out.mkdir(parents=True, exist_ok=True)

    if a.step == "corpus":
        names = ["laws"] if a.laws_only else crr.CORPORA
        todo = [c for c in names if may_rebuild(a.out / c / "corpus.csv", a.force)]
        if a.laws_only:
            if todo:
                if a.saved_corpus.resolve() != SAVED_LAWS.resolve() and a.corpus_source != "saved":
                    sys.exit("--saved-corpus needs --corpus-source saved")
                write_laws(a.out / "laws" / "corpus.csv", a.corpus_source, a.saved_corpus)
        elif todo:
            if len(todo) < len(names):
                sys.exit("some corpora are in git: pass --force to rebuild all four, or use --laws-only")
            crr.build_corpora()                      # laws, abstracts, all, all_bal (abstracts need data/scholarship)
    elif a.step == "embed":
        for model in a.models:
            path = a.out / a.corpus / f"emb_{model}.npy"
            if path.exists() and may_rebuild(path, a.force):
                path.unlink()                       # crr.embeddings loads an existing file instead of encoding
            print(a.corpus, model, crr.embeddings(a.corpus, model, a.device).shape, flush=True)
    else:
        for model in a.models:
            for method in a.methods:
                for seed in a.seeds:
                    path = crr.config_dir(a.corpus, model, method, a.k) / f"seed{seed}.npy"
                    if path.exists() and may_rebuild(path, a.force):
                        path.unlink()               # crr.run_clustering skips existing seeds
        crr.run_clustering(a.corpus, a.models, a.methods, a.k, a.seeds, a.device)


if __name__ == "__main__":
    main()

"""Embed every provision (text_en) with one dense model, in chunks so an interrupted run resumes.

The texts are encoded in chunks of --chunk provisions; each chunk is saved in <out>/_parts_<model>/ and skipped
on a rerun, so a run stopped halfway (e.g. on a GPU node) continues where it stopped. When all chunks exist they
are joined into one matrix. Models: bge-m3 (BAAI/bge-m3) or mpnet (sentence-transformers/all-mpnet-base-v2).

    .venv/bin/python scripts/tier2/embed.py --units data/processed/tier2/units/units.csv \
        --model bge-m3 --out data/processed/tier2/emb/
Output: <out>/emb_<model>.npy (rows in units.csv order, L2-normalised) + emb_<model>_ids.txt

Inputs:  --units (units.csv, column text_en)
Outputs: <out>/emb_<model>.npy, <out>/emb_<model>_ids.txt, <out>/_parts_<model>/NNNN.npy (chunk files)
Seed:    deterministic (no sampling; the model is only run forward)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = {"bge-m3": "BAAI/bge-m3", "mpnet": "sentence-transformers/all-mpnet-base-v2"}


def main() -> None:
    """Encode all provision texts with the chosen model, chunk by chunk, and save the joined embeddings."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", type=Path, required=True)
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default=None, help="cuda | mps | cpu (default: best available)")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    final = args.out / f"emb_{args.model}.npy"
    if final.exists():
        sys.exit(f"{final} exists: nothing to do")

    import torch
    from sentence_transformers import SentenceTransformer

    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    units = pd.read_csv(args.units, keep_default_na=False)
    texts = units.text_en.tolist()
    parts = args.out / f"_parts_{args.model}"
    parts.mkdir(parents=True, exist_ok=True)

    model = SentenceTransformer(MODELS[args.model], device=device)
    model.max_seq_length = 512  # provisions are at most 250 words
    n_chunks = (len(texts) + args.chunk - 1) // args.chunk
    for c in range(n_chunks):
        p = parts / f"{c:04d}.npy"
        if p.exists():
            continue
        emb = model.encode(texts[c * args.chunk:(c + 1) * args.chunk], batch_size=args.batch,
                           normalize_embeddings=True, convert_to_numpy=True)
        np.save(p, emb.astype(np.float32))
        print(f"  {args.model} chunk {c + 1}/{n_chunks} ({device})", flush=True)

    emb = np.concatenate([np.load(parts / f"{c:04d}.npy") for c in range(n_chunks)])
    assert len(emb) == len(units)
    np.save(final, emb)
    (args.out / f"emb_{args.model}_ids.txt").write_text("\n".join(units.provision_id))
    print(f"{emb.shape} -> {final}")


if __name__ == "__main__":
    main()

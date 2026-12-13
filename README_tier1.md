# Tier 1 — how to run

The whole Tier 1 is in one notebook: `notebooks/gpu/tier1_pipeline.ipynb`.

## Files it needs

| Path in the repository | What | Where it comes from |
|---|---|---|
| `src/data.py`, `src/tier1/crr.py`, `src/tier1/approaches.py` | Code (headings removed by `strip_heading` in `data.py`) | Drive `ml4s-ai-regulation-rsy/src/` |
| `requirements.txt` | Libraries | Drive |
| `data/reviewed/reviewed_noheadings.json` | Reviewed list, laws (11 dimensions) | Human review of rc |
| `data/reviewed/reviewed_all_notitles.json` | Reviewed list, all (10 dimensions) | Human review of rc |
| `docs/tier1/crr_review_decisions_noheadings.md`, `docs/tier1/crr_review_decisions_all_notitles.md` | Every review decision (Q1–Q6) | Review |
| `data/processed/m3/laws_nohead/` | Saved final run, laws: `corpus.csv`, `emb_mpnet.npy`, `clusters/`, `rounds/mpnet_kmeans_k12/` (`_cache`, `r0`, `rc`, `r1`) | Drive |
| `data/processed/m3/all_notitles/` | Saved final run, all: `corpus.csv`, `clusters/`, `rounds/mpnet+gc_kmeans_k12/` (the large `emb_mpnet.npy` is not needed) | Drive |
| `data/processed/m3/laws/` (optional) | First iteration, with headings, for the comparison | Drive |
| Raw texts and translations (`data/policy/`, `data/national_laws/`, `data/processed/translations/`, abstracts) | Only for `full` mode | Drive / repository |

## Two modes

- `MODE = "reproduce"` (default): recomputes every table and figure from the saved runs. CPU is enough, about 10 minutes.
- `MODE = "full"`: reruns everything from the raw texts in a separate working copy (nothing saved is overwritten). Needs a GPU (Colab T4) and Ollama with `qwen2.5:7b`; about one hour per corpus. The human review is not rerun: the reviewed lists in `data/reviewed/` are used.

## On Colab

Runtime → Change runtime type → T4 GPU (only for `full` mode). In the first code cell, either set `GITHUB_URL` to the repository, or leave it empty and add a shortcut to the shared Drive folder `ml4s-ai-regulation-rsy` in "My Drive". Then Run all. Outputs (tables, figures, CSV) are written to `/content/tier1_outputs/` and downloaded as a zip.

## Locally

Open the repository in VS Code / Jupyter, `pip install -r requirements.txt sentence-transformers`, open `notebooks/gpu/tier1_pipeline.ipynb`, Run all. Outputs go to `outputs/tier1/`.

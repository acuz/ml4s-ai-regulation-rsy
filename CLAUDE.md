# CLAUDE.md: AI regulation stringency index (CS-433 Project 2, EPFL)

Team: Sara El Harti (person A, owner of this checkout), Rania El Kasmi, Yahya Skalli.
Supervisor: Angelo Cuzzola (STIP). Submission: Thu 17 Dec 2026, 16:00.

## What the project does
- **Tier 1 (done):** find the dimensions of AI regulation from the texts
  (Method 3: mpnet embeddings, k-means k=12, seeds 0/1/2, Qwen 2.5 7B reads clusters,
  rounds r0 → rc → r1). Code is in `src/` (`method3.py`, `data.py`, `approaches.py`, …)
  and `notebooks/tier1_final.ipynb`. **Do not modify Tier 1 code or results.**
- **Tier 2 (now):** score each jurisdiction on the 11 dimensions D01–D11,
  0–3 on three axes (strength, breadth, enforcement), with 6 methods
  (rules, nli, ws, qwen, llama, mistral), validated without hand labels.

## Read these first (source of truth)
- `docs/tier2/00_common_base.tex`: shared formats, file names, models, calendar
- `docs/tier2/codebook_short.tex`: how to score a provision (every method follows it)
- `docs/tier2/codebook.yaml`: machine-readable codebook (dimensions + retrieval queries,
  lexicons, LLM prompt, instruments table with binding status and general enforcement)
- `docs/tier2/validation_protocol.tex`: 13 checks V1–V13, thresholds fixed in advance
- `docs/tier2/WP_A.tex`: **my work package**
- `docs/tier2/m1_reference.py`: starting point for M1 (reads `codebook.yaml`)

If code and these documents disagree, the documents win. Changes to the codebook
go in a dated changelog at the top of `codebook.yaml`, never silently.

## My role: person A
1. `dev_sample.csv`: about 100 provisions from the Tier 1 corpus (no headings),
   9–10 per dimension, using the Tier 1 r1 labels (seed 0). Needed first, since B and C wait for it.
2. `provisions.csv` (**due Fri 4 Dec, evening**): split each Tier 2 text into provisions
   (reuse the Tier 1 units: 40–250 words, headings removed with `strip_heading`),
   hybrid retrieval per instrument × dimension: BM25 (`rank_bm25`) + dense
   (`BAAI/bge-m3`, and mpnet for comparison), reciprocal rank fusion
   `RRF(p) = Σ 1/(60 + rank)`, top 5. Keep `text_en`, plus `text_original` and `language`
   for the 5 non-English texts (Korea, China ×2, Italy, Brazil).
3. Check V4: precision@5 and recall@5 of BM25 / dense (bge-m3, mpnet) / hybrid, using the
   Tier 1 paragraph labels as silver labels → `retrieval_check.csv`.
4. M1 rules/lexicons → `scores_rules.csv` (English only). Tune on `dev_sample.csv` only, then freeze.
5. Qwen 2.5 7B (Ollama or HF, temperature 0, seed 0, JSON, ≤3 retries if JSON is invalid or
   the evidence is not a substring) → `scores_qwen.csv`; robustness on originals →
   `scores_qwen_original.csv` (V10); stability runs on 100 provisions (V5).

## Formats (exact column names, from 00_common_base)
- `provisions.csv`: provision_id, instrument_id, jurisdiction, dimension, rank, text_en,
  text_original, language, score_bm25, score_dense, score_hybrid
- `scores_<method>.csv`: provision_id, dimension, method, relevant, strength, breadth,
  enforcement, enforcement_text, enforcement_source, evidence_strength, evidence_breadth,
  evidence_enforcement, confidence, notes
- IDs: dimensions `D01`–`D11`; instruments as in `codebook.yaml` (e.g. `EU_AIACT_2024`);
  provisions `<instrument_id>_p<4 digits>`; methods `rules, nli, ws, qwen, llama, mistral`.
- Random seed 0 everywhere.

## Rules for working in this repo
- **Never overwrite existing results.** Every run writes to a new folder or file
  (e.g. `data/processed/tier2/<step>/`); skip work already done (resumable, Colab can disconnect).
- **No manual annotation.** Validation uses silver labels, counterfactuals, orderings and
  agreement only, as in the validation protocol.
- Scripts take input and output paths as arguments; code goes in `src/tier2/`, runnable
  scripts in `scripts/tier2/`, one notebook per step in `notebooks/tier2/` if needed.
- Before sharing any output, run the format check: one row per provision × dimension,
  integer scores 0–3, evidence is a substring of the provision.
- Laptop: MacBook Air (use `mps` or CPU locally); heavy runs (bge-m3 on all texts, Qwen) on Colab T4.

## Data
- Raw law texts (`data/raw/`, `data/eu_ai_act/`, `data/national_laws/`, SharePoint texts) are in `.gitignore`
  and never pushed: never `git add -f` them, never print whole files in commits.
- `data/processed/` IS pushed (changed 2026-12-10), so that everyone has the same inputs and can reproduce the
  results: Tier 1 runs (`m3/`), final Tier 2 inputs (`tier2/provisions_v3`, `split_v1`, `units`,
  `validation_inputs`, `v10_segments`, ...), translations and titles. What is not needed for reproducibility is
  listed in `.gitignore`: Colab re-runs (`m3_colab*` sub-folders), earlier individual approaches (`t1/`, `r4/`,
  `tier1_*.csv`), superseded Tier 2 versions, logs, LLM caches and `*.npy` embeddings (recomputed).
- Tier 1 saved runs: `data/processed/m3/laws_nohead/` and `data/processed/m3/all_notitles/`
  (`corpus.csv`, `rounds/<cfg>/r1/seed0/labels.npy` and `dimensions.json`, cfg = `mpnet_kmeans_k12` for laws).
- New Tier 2 outputs go to a new folder under `data/processed/tier2/` or `results/tier2/`.

## Git
- Sara commits and pushes herself. Do not commit or push unless asked.
- Do not add `Co-Authored-By` or any AI attribution lines to commit messages.
- Small commits, one per step, message in English.

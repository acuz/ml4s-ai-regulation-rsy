# Rerun of part B on Kuma, 12 Dec 2026: what was rerun and what it shows

Fresh clone of branch `b-cleanup` (commit `adbb933`) in `~/cs433/ml4s-ai-regulation-rsy`, old Kuma folders deleted,
`bash scripts/kuma/run_all_b.sh` (scoring version v2). Environment: torch 2.6.0+cu124, vLLM 0.8.5.post1,
transformers 4.51.3, sentence-transformers 4.1.0 (`pip_freeze_kuma.txt`). L40S GPUs.
Every file of this folder was compared with the committed one (`tier1/compare_with_git.csv`,
`tier2/compare_with_git.csv`); `SUMMARY.txt` has the job states.

| Job | State | Time |
|---|---|---|
| cs433-b-tier1 (B3-B7) | COMPLETED | 10:31 |
| cs433-b-tune-m2 | COMPLETED | 1:26 |
| cs433-b-final (NLI) | COMPLETED | 20:40 |
| cs433-b-llama-final (Llama try5) | COMPLETED | 5:10 |
| cs433-b-v10seg (V10) | COMPLETED | 4:40 |

## Tier 1 (B3-B7): 93 files identical, 3 differ, 2 images
- Identical: corpus counts (B3), choice of k except inertia (B5), all baselines with and without M3 and the A9 grid
  scores (B6), the LLM outputs export (B7), and every k-means row of the stability tables, with and without headings.
- `clustering_summary.csv`: 5 of 19 rows differ, all WITH headings: HDBSCAN (bge, e5, mpnet) and Ward on k-means
  centres (e5, mpnet); largest change 0.094 (stability ARI, purity, largest cluster, NMI).
  `clustering_summary_pairs.csv`: 38 of 183 seed pairs, same configurations, ARI change up to 0.216.
  Why: the with-headings clusters were rebuilt from the saved corpus `data/processed/m3/laws/corpus.csv` (the
  original cluster files of the first iteration were never in git), and UMAP + HDBSCAN and Ward react to tiny
  numerical differences of the embeddings. The conclusion of the report is unchanged: k-means (identical) is far
  more stable than Ward and HDBSCAN.
- `k/elbow_silhouette.csv`: 28 of 42 rows, inertia only, change at most 0.0003 (rounding); silhouette identical.
- `clustering_summary.png`, `k/choose_k.png`: images redrawn from the same or nearly the same numbers.

## Tier 2: NLI identical; Llama 16 of 1,320 rows, same verdict on every check
- NLI (`tier2/nli/`): every file identical to `results/tier2/method_runs/nli/` (scores, originals, V10 segments, validation
  inputs, V5, validation report). The v2 enforcement code reproduces the committed scores.
- Llama try5 (`tier2/llama_try5/`): `scores_llama.csv` 16 of 1,320 rows differ; V5 reverse examples 1 of 68;
  counterfactuals 1 of 554; `v2_evidence.csv` 945 rows instead of 940; V10 segment scores identical. vLLM on a GPU
  is not bit-exact at temperature 0 (batching and floating point), so a few answers change.
  `validation_summary.csv`: 12 of 27 rows pass in git and in the rerun, no check changes verdict. Values that moved:
  V5 alpha vs paraphrase 0.617/0.558/0.666 -> 0.566/0.545/0.621 (strength/breadth/enforcement), vs rerun
  0.889/0.875/0.944 -> 0.922/0.867/0.891, vs reversed examples 0.601/0.519/0.621 -> 0.604/0.454/0.580; V11 shares
  change at the third decimal.
- `raw_answers/scores_llama.cache.jsonl` differs: it holds the new raw answers of this run.
- NLI tuning (`tier2/tuning_m2/`): suggests exactly the frozen settings of 3 Dec (DeBERTa-v3-large, cues, entail3,
  cue threshold 0.9, relevance 0.0; the final runs use the codebook relevance 0.5).

## Log messages
"Token indices sequence length is longer than the specified maximum sequence length (… > 512)" in the NLI and V10
logs is a tokenizer warning: `m2_nli.py` splits long provisions into 512-token windows itself (identical scores).

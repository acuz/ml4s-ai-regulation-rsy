# Measuring AI regulatory stringency from legal texts

ML4Science project, CS-433 Machine Learning, EPFL, autumn 2026. Hosted by the STIP lab.

How strict is AI regulation, and how does it compare across countries? The project builds a multilingual
ML pipeline that retrieves and classifies provisions in AI regulations and turns them into a comparable
cross-country stringency index. It also asks how robust that index is, and how much it depends on modelling
and aggregation choices.

The data sources are described in [data/README.md](data/README.md).

## Reproducibility

- Environment: `pip install -r requirements.txt` (Python 3.13). Every result file, the command that produced it
  and its seed are listed in [docs/RESULTS.md](docs/RESULTS.md).
- Qwen final run (Tier 2, M4): `Qwen/Qwen2.5-7B-Instruct-AWQ` served by vLLM on a Colab T4 GPU
  (`notebooks/tier2/m4_final_colab.ipynb`), `--dtype half --max-model-len 8192 --seed 0
  --gpu-memory-utilization 0.90 --max-num-seqs 16`; requests at temperature 0, seed 0, max 512 tokens, JSON
  output, up to 3 retries (`src/tier2/llm_scoring.py`).
- GPU jobs of part B (NLI, Llama, Tier 1 B3-B6) on a SLURM cluster, from a fresh clone: [scripts/kuma/README.md](scripts/kuma/README.md).
- Known limit: the vLLM version of the Qwen run was not recorded (the notebook installs the latest `vllm` from
  pip at run time), so an exact rerun may differ slightly.

## Team

- Sara El Harti (sara.elharti@epfl.ch)
- Rania El Kasmi (rania.elkasmi@epfl.ch)
- Yahya Skalli (yahya.skalli@epfl.ch)

Supervisor: Angelo Cuzzola (angelo.cuzzola@epfl.ch), STIP lab (Prof. Gaétan de Rassenfosse), EPFL.

# Scoring AI regulation without labels

ML4Science project, CS-433 Machine Learning, EPFL, autumn 2026, hosted by the STIP lab.
Sara El Harti, Rania El Kasmi, Yahya Skalli; supervisor Angelo Cuzzola.

We build a stringency index of AI regulation for 8 jurisdictions from 24 legal texts, without annotated data:

- **Tier 1** finds the dimensions of AI regulation with **CRR (Cluster–Read–Review)**: sentence embeddings,
  k-means, an LLM that reads a sample of each cluster, and a written human review applied by code. Checked against
  a grid built from the headings of the laws. Result: 11 dimensions.
- **Tier 2** scores the 5 most related provisions of each text and dimension on three axes (strength, breadth,
  enforcement, 0–3) with six methods (rules, NLI, three LLMs, weak supervision), validates them with 13 checks fixed
  in advance and an expert sample, and aggregates them into an index per jurisdiction.

**Main result.** The method kept by a rule fixed in advance (best on the counterfactual check V7) is M1 rules. Index
(0–1, 95 % bootstrap CI over the 11 dimensions): EU 0.91 [0.86–0.95], Italy 0.71 [0.52–0.86], China 0.70
[0.55–0.78], Korea 0.54 [0.32–0.75], US-Texas 0.47 [0.22–0.73], Brazil 0.41 [0.38–0.45], US 0.23 [0.17–0.29],
Japan 0.12 [0.00–0.25]. The EU is first in every draw, and the six methods rank the jurisdictions alike
(`results/tier2/final/scores/rules/index/index.csv`, `results/tier2/final/bootstrap/index_ci.csv`).

**Start here:** [`notebooks/tier1.ipynb`](notebooks/tier1.ipynb) and [`notebooks/tier2.ipynb`](notebooks/tier2.ipynb)
(the pipeline of each tier, then every result, saved with outputs). [`results/README.md`](results/README.md) maps
every table and figure of the report to its file.

> **Naming.** CRR was first called *Method 3*, so its folders are `crr` or `m3` (`src/tier1/crr.py`,
> `data/processed/m3/`, `results/tier1/m3/`). In Tier 2, **M1–M4** are the scoring methods (M1 rules, M2 NLI,
> M3 weak supervision, M4 LLMs): Tier 2 "M3" is not CRR. **A, B, C** are the work packages (A: Sara, B: Yahya,
> C: Rania; list of results in `docs/RESULTS.md`); **V1–V13** are the Tier 2 checks
> (`docs/tier2/validation_protocol.tex`).

## Install

```bash
git clone https://github.com/acuz/ml4s-ai-regulation-rsy.git && cd ml4s-ai-regulation-rsy
python -m venv .venv && source .venv/bin/activate      # Python 3.13 (pinned versions)
pip install -r requirements.txt
pip install -e .                                        # makes src/ importable
```

Every command runs from the repository root.

## How to run

| Mode | What it does | Needs | Time |
|---|---|---|---|
| 1. Read | open the two notebooks (outputs saved); *Run all* re-reads `results/` | CPU | 1 min |
| 2. Recompute | `python scripts/recompute_all.py --work <new folder>` reruns every deterministic step in a clean copy and compares each output with git. Expected: `0 unexpected problem(s), 0 step(s) with a known difference` | CPU | ~10 min |
| 3. Full rerun | the model steps (embeddings, clustering, LLM rounds, retrieval, NLI, LLM scoring): notebooks in [`notebooks/gpu/`](notebooks/gpu/) on Colab (zip: `python scripts/make_zip.py`) or the jobs in `scripts/kuma/` | GPU | hours |

**Mode 3 on Colab.** Run `python scripts/make_zip.py` and upload the zip to `MyDrive/`. Open a notebook of
`notebooks/gpu/` in Colab, choose a T4 GPU and click *Run all*. The first cell unzips the repository, installs
`requirements-gpu.txt` and checks the GPU. The last cell compares the new scores with the scores in git. Outputs go to
`outputs/`, so nothing in git is overwritten.

Details of modes 2 and 3, the cluster jobs, LLM settings and the role of every file:
[`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Data

Everything downstream of the law texts is in git (translations, units, provisions, scores, results), so modes 1
and 2 run without them. The 24 texts are listed with source URL and SHA-256 in
[`data/raw/SOURCES.csv`](data/raw/SOURCES.csv); 14 are in git (`data/policy/`), the 10 whose licence does not allow
it (the national laws, the G7 texts and the UN resolution) are downloaded for mode 3:

```bash
python scripts/download_laws.py --dest data     # downloads the texts and checks their SHA-256
```

Licences and folders: [`data/README.md`](data/README.md).

## Repository map

| Folder | Contents |
|---|---|
| `notebooks/` | `tier1.ipynb`, `tier2.ipynb` (start here); `gpu/`: GPU steps for Colab |
| `src/` | the code: `data.py` (texts and units), `tier1/`, `tier2/` |
| `scripts/` | one command per result (`tier1/`, `tier2/`), cluster jobs (`kuma/`), `recompute_all.py`, `download_laws.py`, `make_zip.py` |
| `data/` | sources and licences, reviewed dimension lists (`reviewed/`), processed inputs and runs (`processed/`) |
| `results/` | every result: `tier1/`; `tier2/final/` (used by the report), `tier2/method_runs/`, `tier2/supplementary/`; `supplementary/` (not adopted, reruns) |
| `docs/` | `RESULTS.md` (command and seed of every result), `REPRODUCE.md`, review decisions, codebook, validation protocol, `slides/` (decks and flowcharts) |
| `history/` | earlier files kept for the record, not used by the results |

The final scores use the scoring version v3 (`TIER2_VERSION`, default `v3`); v2 reproduces the scores of 7–8 Dec.
Seed 0 everywhere, and no script overwrites an existing result.

## Slides and flowcharts

Decks presented to the supervisor, in `docs/slides/`. They are snapshots of their date: some numbers predate the
final results, which are in `results/` and `docs/RESULTS.md`.

| File | Contents |
|---|---|
| [`tier1_flowchart.png`](docs/slides/tier1_flowchart.png) | Tier 1 pipeline (CRR): clustering, LLM rounds r0 / rc / r1, human review. The first box should read 3,778 units (3,996 is the count with headings) |
| [`tier2_flowchart.png`](docs/slides/tier2_flowchart.png) | Tier 2 pipeline: retrieval, six scoring methods, checks V1–V13, selection rule, index (slide 24 of the Tier 2 deck) |
| [`tier1_dimensions_2026-12-01.pptx`](docs/slides/tier1_dimensions_2026-12-01.pptx) | Tier 1 deck, 1 Dec: data, clustering and choice of k, LLM rounds, dimensions, validation, run time |
| [`tier2_status_2026-12-09.pptx`](docs/slides/tier2_status_2026-12-09.pptx) | Tier 2 deck, 9 Dec: inputs, checks, six methods, method kept, index (before the v3 enforcement change) |

## Models and libraries

Every model, library, dataset and published method, with its version, role and reference:
[`REFERENCES.md`](REFERENCES.md) (BibTeX: [`docs/references.bib`](docs/references.bib)).

## Team

Sara El Harti (sara.elharti@epfl.ch), Rania El Kasmi (rania.elkasmi@epfl.ch), Yahya Skalli
(yahya.skalli@epfl.ch). Supervisor: Angelo Cuzzola (angelo.cuzzola@epfl.ch), STIP lab, EPFL.

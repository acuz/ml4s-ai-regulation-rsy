# References: libraries, models and data

Every external library, model, dataset and published method used in this repository, with the reference to
cite. Back to the [README](README.md).

BibTeX for all of them: [`docs/references.bib`](docs/references.bib) (the key is in the last column). Exact versions: `requirements.txt`
(CPU), `requirements-gpu.txt` (GPU) and `results/supplementary/reruns/rerun_20261212_2027_all_v3/pip_freeze_kuma.txt`
(GPU environment of the final rerun). Full Hugging Face ids and LLM settings: [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

**Python libraries**

| Library | Version (CPU / GPU) | Used for | Reference |
|---|---|---|---|
| NumPy | 2.5.5 / 2.2.6 | arrays, embeddings | Harris et al. 2020 (`harris2020numpy`) |
| pandas | 3.1.2 | every table and CSV | McKinney 2010 (`mckinney2010pandas`) |
| SciPy | 1.18.1 / 1.17.1 | Spearman ρ, statistics | Virtanen et al. 2020 (`virtanen2020scipy`) |
| scikit-learn | 1.9.1 | k-means, Ward, HDBSCAN, ARI, silhouette, word counts for c-TF-IDF, logistic regression (M3) | Pedregosa et al. 2011 (`pedregosa2011sklearn`) |
| umap-learn | 0.6.0 | UMAP before HDBSCAN (Tier 1 baseline) | McInnes et al. 2018 (`mcinnes2018umapjoss`, `mcinnes2018umap`) |
| Matplotlib | 3.11.2 | figures | Hunter 2007 (`hunter2007matplotlib`) |
| PyTorch | 2.15.0 / 2.6.0 | backend of the embedding and NLI models | Paszke et al. 2019 (`paszke2019pytorch`) |
| Transformers | 5.25.0 / 4.51.3 | NLI models (M2) | Wolf et al. 2020 (`wolf2020transformers`) |
| sentence-transformers | 6.3.0 / 4.1.0 | mpnet, BGE, E5, bge-m3 embeddings; reranker | Reimers and Gurevych 2019 (`reimers2019sbert`) |
| vLLM | GPU only: 0.8.5.post1 | serving Qwen, Llama and Mistral (Tier 2) | Kwon et al. 2023 (`kwon2023vllm`) |
| Ollama | not a pip package | Qwen in Tier 1 and the translations | [ollama.com](https://ollama.com) (`ollama`) |
| Snorkel | 0.10.0 | label model of M3 (weak supervision) | Ratner et al. 2017, 2019 (`ratner2017snorkel`, `ratner2019metal`) |
| rank-bm25 | 0.2.2 | BM25 retrieval | Brown 2020 (`brown2020rankbm25`) |
| krippendorff | 0.9.0 | Krippendorff α (V5, V6, V10) | Castro 2017 (`castro2017krippendorff`) |
| PyMuPDF | 2.2 | reading the PDF texts | Artifex (`pymupdf`) |
| Beautiful Soup | 4.15.0 | reading the HTML texts | Richardson (`beautifulsoup`) |
| Jupyter | any | the notebooks | Kluyver et al. 2016 (`kluyver2016jupyter`) |
| PyYAML, openpyxl, tabulate | 6.0.4, 3.1.5, 0.10.0 | codebook, expert sheet, Markdown tables | project pages on PyPI |

**Models** (Hugging Face ids, Ollama tag)

| Model | Used for | Reference |
|---|---|---|
| `sentence-transformers/all-mpnet-base-v2` | Tier 1 embeddings (main), dense retrieval, grid match | Song et al. 2020 (`song2020mpnet`), Reimers and Gurevych 2019 |
| `BAAI/bge-base-en-v1.5` | Tier 1 comparison | Xiao et al. 2024 (`xiao2024cpack`) |
| `intfloat/e5-base-v2` | Tier 1 comparison | Wang et al. 2022 (`wang2022e5`) |
| `BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3` | M3 classifier embeddings; retrieval variants (V4) | Chen et al. 2024 (`chen2024bgem3`) |
| Ollama `qwen2.5:7b`; `Qwen/Qwen2.5-7B-Instruct-AWQ` | Tier 1 rounds and translations; Tier 2 scoring | Qwen Team 2024 (`qwen2024qwen25`) |
| `meta-llama/Llama-3.1-8B-Instruct` (bf16; `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` in tries) | Tier 2 scoring | Grattafiori et al. 2024 (`grattafiori2024llama3`) |
| `mistralai/Mistral-7B-Instruct-v0.3` (AWQ weights `solidrust/Mistral-7B-Instruct-v0.3-AWQ`) | Tier 2 scoring | Jiang et al. 2023 (`jiang2023mistral`) |
| AWQ 4-bit weights (Qwen, Mistral) | running 7B models on a T4 / L40S | Lin et al. 2024 (`lin2024awq`) |
| `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | NLI in English (M2) | He et al. 2023 (`he2023debertav3`), Laurer et al. 2024 (`laurer2024nli`) |
| `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` | NLI in the original languages (V10) | He et al. 2023, Laurer et al. 2024 |

**Methods from the literature, implemented here:** BM25 (`robertson2009bm25`), reciprocal rank fusion
(`cormack2009rrf`), class-based TF-IDF keywords (`grootendorst2022bertopic`), HDBSCAN (`campello2013hdbscan`), adjusted
Rand index (`hubert1985ari`), Krippendorff's α and its thresholds (`krippendorff2018content`), percentile bootstrap
(`efron1993bootstrap`), NLI as zero-shot classification (`yin2019zeroshot`), weak supervision (`ratner2017snorkel`).

**Data:** the 24 legal texts come from their official sources ([`data/README.md`](data/README.md),
`data/raw/SOURCES.csv`). The research abstracts come from OpenAlex (`priem2022openalex`, metadata CC0) and PMLR
(FAT* 2018, ICML position papers); they are not redistributed. The OECD Digital STRI (`ferencz2019stri`) is used
for the external comparison; the top-down baseline uses the principles of Jobin et al. 2019 (`jobin2019landscape`)
and the HLEG requirements (one of the 24 texts).

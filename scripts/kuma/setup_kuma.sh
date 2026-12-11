#!/bin/bash
# ONE-TIME setup, on the Kuma login node (it has internet), from the repository root:
#     bash scripts/kuma/setup_kuma.sh
# Creates the virtual environment $VENV (default .venv in the repository) and installs the packages of the GPU
# jobs. Touches nothing outside the repository except /scratch/$USER/ml4s-ai-regulation-rsy (model caches).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/kuma/env.sh
python --version
[ -d "$VENV" ] || python -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip
# Kuma GPU driver = CUDA 12.6 (3 Dec 2026). The latest vllm/torch wheels need a newer driver -> PyTorch does not
# see the GPU ("driver too old"). vllm 0.8.5.post1 pins torch 2.6.0 built for CUDA 12.4, which runs on a 12.6 driver.
# transformers has no upper pin in vllm 0.8.5 -> pip would take transformers 5.x, which vllm 0.8.5 cannot load.
pip install "vllm==0.8.5.post1" "transformers==4.51.3"
# NLI (M2), validation, Tier 1 part B (corpus, embeddings, clustering, baselines)
pip install pandas pyyaml scipy scikit-learn krippendorff sentencepiece protobuf huggingface_hub \
    sentence-transformers umap-learn matplotlib pymupdf beautifulsoup4 rank-bm25
python -c "import torch, transformers, vllm; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| transformers', transformers.__version__, '| vllm', vllm.__version__)"
pip freeze > logs/pip_freeze_kuma.txt      # exact versions of this environment: commit it with the results
echo "setup done; versions in logs/pip_freeze_kuma.txt. Next (models, once, still on the login node):"
echo "  source scripts/kuma/env.sh"
echo "  hf auth login        # or: huggingface-cli login   (READ token, after accepting the Llama licence)"
echo "  python scripts/kuma/download_models.py --tier1 --provisions"

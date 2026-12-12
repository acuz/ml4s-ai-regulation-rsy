#!/bin/bash
# ONE-TIME setup, on the Kuma login node (it has internet):
#     bash ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/setup_kuma.sh
# Creates the virtual environment $VENV (default ~/venvs/cs433-ml4s) and installs the packages of the GPU jobs.
# Touches nothing else: not ~/.bashrc, not other courses' folders (model caches go to /scratch/$USER/cs433).
set -euo pipefail
source "${PROJ:-$HOME/cs433/ml4s-ai-regulation-rsy}/scripts/kuma/env.sh"   # cd to the repository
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
pip freeze > "$LOGS/pip_freeze_kuma.txt"   # exact versions of this environment: keep it with the results
echo "setup done; versions in $LOGS/pip_freeze_kuma.txt. Next (models, once, still on the login node):"
echo "  source ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/env.sh"
echo "  hf auth login        # or: huggingface-cli login   (READ token, after accepting the Llama licence)"
echo "  python scripts/kuma/download_models.py --tier1 --provisions"

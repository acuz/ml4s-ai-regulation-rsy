#!/bin/bash
# ONE-TIME setup, on the Kuma login node (it has internet):  bash ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/setup_kuma.sh
# Creates ~/venvs/cs433-ml4s and installs the packages. Touches nothing else (not ~/.bashrc, not CS-471).
set -euo pipefail
source "$HOME/cs433/ml4s-ai-regulation-rsy/scripts/kuma/env.sh"
python --version
if [ ! -d "$VENV" ]; then
  python -m venv "$VENV"
fi
source "$VENV/bin/activate"
pip install --upgrade pip
# Kuma GPU driver = CUDA 12.6 (3 Dec 2026). The latest vllm/torch wheels need a newer driver -> PyTorch does not
# see the GPU ("driver too old"). vllm 0.8.5.post1 pins torch 2.6.0 built for CUDA 12.4, which runs on a 12.6 driver.
# transformers has no upper pin in vllm 0.8.5 -> pip would take transformers 5.x, which vllm 0.8.5 cannot load.
pip install "vllm==0.8.5.post1" "transformers==4.51.3"
pip install pandas pyyaml krippendorff sentencepiece protobuf huggingface_hub
python -c "import torch, transformers, vllm; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| transformers', transformers.__version__, '| vllm', vllm.__version__)"
echo "setup done. Next (models, once):"
echo "  source ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/env.sh"
echo "  hf auth login        # or: huggingface-cli login   (READ token, after accepting the Llama licence)"
echo "  python \$PROJ/scripts/kuma/download_models.py"

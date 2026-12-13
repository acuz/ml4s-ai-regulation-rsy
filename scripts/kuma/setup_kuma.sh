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
# One pip call with every pin, so that pip cannot upgrade transformers afterwards: sentence-transformers >= 5
# needs transformers 5 (12 Dec: an unpinned install pulled transformers 5.27.1, which vLLM 0.8.5 cannot load).
# sentence-transformers 4.x and huggingface_hub < 1.0 work with transformers 4.51.3.
# sentencepiece 0.2.0: newer releases need protobuf >= 5 (runtime_version), but vLLM 0.8.5 keeps protobuf < 5;
# the Mistral tokenizer reads that file (12 Dec: Mistral failed with sentencepiece 0.2.3).
pip install "vllm==0.8.5.post1" "transformers==4.51.3" "huggingface_hub>=0.30,<1.0" "sentence-transformers>=4,<5" \
    pandas pyyaml scipy scikit-learn krippendorff "sentencepiece==0.2.0" protobuf umap-learn matplotlib pymupdf \
    beautifulsoup4 rank-bm25
python -c "import torch, transformers, vllm, sentence_transformers as st; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| transformers', transformers.__version__, '| vllm', vllm.__version__, '| sentence-transformers', st.__version__)"
python -c "import transformers, sys; v = transformers.__version__; sys.exit(0 if v == '4.51.3' else f'transformers {v} instead of 4.51.3: vLLM 0.8.5 cannot load the models; stop')"
pip install --no-deps -e "$PROJ"   # src/ importable as tier1, tier2, data, method3 (pyproject.toml)
# M3 label model (src/tier2/m3_ws.py). Its dependency tensorboard >= 2.20 needs protobuf >= 6, which breaks
# opentelemetry-proto of vLLM (12 Dec: protobuf 4.25.9 -> 7.37.0): tensorboard 2.19.0 is the last release that accepts
# the protobuf version chosen by the pinned call above, which is kept.
pip install snorkel "tensorboard==2.19.0" "transformers==4.51.3" \
    "protobuf==$(python -c 'import google.protobuf as p; print(p.__version__)')"
pip check || echo "pip check reported a conflict: read it before running the jobs"
python scripts/kuma/check_env.py --skip hf_token || { echo "setup_kuma: the environment check failed (lines above): fix it before any run"; exit 1; }
pip freeze > "$LOGS/pip_freeze_kuma.txt"   # exact versions of this environment: keep it with the results
echo "setup done; versions in $LOGS/pip_freeze_kuma.txt. Next, on the login node:"
echo "  source ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/env.sh"
echo "  hf auth whoami || hf auth login    # READ token, after accepting the Llama licence (once)"
echo "  nohup bash scripts/kuma/run_all.sh all > ~/cs433/logs/run_all.out 2>&1 &   # downloads the models, runs, checks"

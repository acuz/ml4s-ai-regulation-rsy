"""Download the models once, on the login node, into $HF_HOME (/scratch/$USER/cs433/hf_cache).
Jobs then run with HF_HUB_OFFLINE=1, so they never depend on internet access from the compute nodes.
  python download_models.py            # NLI models + Llama 3.1 8B (bf16)
  python download_models.py --all-llm  # + Qwen 2.5 7B and Mistral 7B (if B runs the 3 LLMs)
"""
import argparse
from huggingface_hub import snapshot_download

NLI = ["MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
       "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"]
LLAMA = ["meta-llama/Llama-3.1-8B-Instruct"]   # gated: access granted on huggingface.co (3 Dec 2026)
OTHERS = ["Qwen/Qwen2.5-7B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3"]

ap = argparse.ArgumentParser()
ap.add_argument("--all-llm", action="store_true")
args = ap.parse_args()
for repo in NLI + LLAMA + (OTHERS if args.all_llm else []):
    print("downloading", repo)
    # skip the duplicate original/*.pth checkpoints (16 GB for Llama) - vLLM reads the safetensors
    snapshot_download(repo, ignore_patterns=["original/*", "*.pth", "*.gguf", "*.onnx", "*.msgpack", "*.h5"])
print("ok")

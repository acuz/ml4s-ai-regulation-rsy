"""Download the Hugging Face models used by the Kuma jobs into the local model cache.

Run it once, on the login node: the models go into $HF_HOME (set by scripts/kuma/env.sh:
/scratch/$USER/cs433/hf_cache). Jobs then run with HF_HUB_OFFLINE=1, so they never depend on
internet access from the compute nodes. Models already in the cache are not downloaded again.

  python scripts/kuma/download_models.py               # NLI models + Llama 3.1 8B (bf16)
  python scripts/kuma/download_models.py --tier1       # + the 3 Tier 1 embedding models (b_tier1.sbatch)
  python scripts/kuma/download_models.py --provisions  # + mpnet and bge-m3 for the Tier 2 retrieval (a_provisions.sbatch)
  python scripts/kuma/download_models.py --all-llm     # + Qwen 2.5 7B and Mistral 7B (bf16, llm_vllm_a.py --method)
  python scripts/kuma/download_models.py --awq         # + the AWQ weights of the final Qwen and Mistral runs (llm_server.sbatch)

Inputs:  the model repositories on the Hugging Face Hub (internet; a token for the gated Llama)
Outputs: the model files in $HF_HOME
Seed:    not random
"""
import argparse

from huggingface_hub import snapshot_download

NLI = ["MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
       "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"]
LLAMA = ["meta-llama/Llama-3.1-8B-Instruct"]   # gated: accept the licence on huggingface.co first
OTHERS = ["Qwen/Qwen2.5-7B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3"]
TIER1 = ["sentence-transformers/all-mpnet-base-v2", "BAAI/bge-base-en-v1.5", "intfloat/e5-base-v2"]
PROVISIONS = ["sentence-transformers/all-mpnet-base-v2", "BAAI/bge-m3"]
# the weights of the final Qwen and Mistral runs on Colab (src/tier2/llm_scoring.py VLLM_MODELS)
AWQ = ["Qwen/Qwen2.5-7B-Instruct-AWQ", "solidrust/Mistral-7B-Instruct-v0.3-AWQ"]


def main() -> None:
    """Download the NLI and Llama models, plus the groups chosen by the flags (each repository once)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all-llm", action="store_true")
    ap.add_argument("--tier1", action="store_true")
    ap.add_argument("--provisions", action="store_true")
    ap.add_argument("--awq", action="store_true")
    args = ap.parse_args()
    repos = NLI + LLAMA + (OTHERS if args.all_llm else []) + (TIER1 if args.tier1 else []) \
        + (PROVISIONS if args.provisions else []) + (AWQ if args.awq else [])
    for repo in dict.fromkeys(repos):
        print("downloading", repo)
        # skip the duplicate original/*.pth checkpoints (16 GB for Llama) - vLLM reads the safetensors
        snapshot_download(repo, ignore_patterns=["original/*", "*.pth", "*.gguf", "*.onnx", "*.msgpack", "*.h5"])
    print("ok")


if __name__ == "__main__":
    main()

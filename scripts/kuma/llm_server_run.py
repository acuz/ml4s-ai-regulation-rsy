"""Run the final Qwen or Mistral scoring on Kuma against a running vLLM server, the same way as on Colab.

The Colab notebooks (notebooks/gpu/tier2_qwen_final.ipynb for Qwen, notebooks/gpu/tier2_mistral_final.ipynb for Mistral) start
`vllm serve <AWQ weights> --dtype half --max-model-len 8192 --seed 0 ...` and call src/tier2/llm_runs.run_try with
the vLLM backend. This script does the same calls; scripts/kuma/llm_server.sbatch starts the server first.
Same prompt (codebook try5), same weights (src/tier2/llm_scoring.py VLLM_MODELS), temperature 0, seed 0; only the
GPU (L40S instead of T4) and the vLLM version differ, so a few rows can differ.

Mistral: its chat template may refuse a "system" message. As in notebooks/gpu/tier2_mistral_final.ipynb (cell 2b), the system text
is then put at the top of the user message (same words, nothing else changes).

    python scripts/kuma/llm_server_run.py --method qwen --host http://localhost:8000 \
        --split data/processed/tier2/split_v1 --root data/processed/tier2/llm_server/qwen --try qwen_awq_try5_final \
        --full-provisions data/processed/tier2/provisions_v3/provisions.csv

Inputs:  --split (split_v1: test provisions and validation inputs), --full-provisions, docs/tier2/codebook.yaml
Outputs: <root>/test/<try>/ (scores_<method>.csv, all/, validation/, v5/, validation_report/, cache .jsonl files,
         prompt_snapshot/), as written by src/tier2/llm_runs.run_try
Seed:    0 (temperature 0, seed 0 in every vLLM request; the server is started with --seed 0)
"""
from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path

import tier2.llm_runs as R
import tier2.llm_scoring as L
from tier2.scoring_version import VERSIONS, set_version


def merged(host: str, model: str, system: str, prompt: str) -> tuple[str, dict]:
    """The vLLM call with the system text at the top of the user message (notebooks/gpu/tier2_mistral_final.ipynb, cell 2b)."""
    body = {"model": model, "messages": [{"role": "user", "content": system + "\n\n" + prompt}],
            "temperature": 0, "seed": 0, "max_tokens": L.OPTIONS["num_predict"],
            "response_format": {"type": "json_object"}}
    req = urllib.request.Request(f"{host}/v1/chat/completions", json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=600).read())
    u = r.get("usage") or {}
    return r["choices"][0]["message"]["content"] or "", {"prompt_tokens": u.get("prompt_tokens", 0),
                                                         "output_tokens": u.get("completion_tokens", 0)}


def use_merged_prompt_if_needed(host: str, model: str) -> bool:
    """Try a system message once; if the template refuses it, switch the vLLM backend to `merged`."""
    try:
        print(L.vllm(host, model, "Answer in JSON.", 'Reply with {"ok": 1}')[0])
        print("system message accepted: prompt sent exactly as for Qwen and Llama")
        return False
    except urllib.error.HTTPError as e:
        print("system message refused:", e.read()[:300])
        L.BACKENDS["vllm"] = merged
        print(merged(host, model, "Answer in JSON.", 'Reply with {"ok": 1}')[0], "<- works with the merged prompt")
        return True


def main() -> None:
    """Parse the arguments, set the scoring version and run every step of the try on the test side."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=["qwen", "mistral"])
    ap.add_argument("--host", default="http://localhost:8000")
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True, help="tries folder: <root>/test/<try>/")
    ap.add_argument("--try", dest="name", required=True)
    ap.add_argument("--full-provisions", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16, help="parallel requests (the notebooks: 16)")
    ap.add_argument("--version", choices=VERSIONS, help="scoring rules (tier2/scoring_version.py); default "
                    "TIER2_VERSION, else v3. Only the assembly of the answers differs, not the prompt")
    a = ap.parse_args()
    print("scoring version:", set_version(a.version))
    model = L.model_name(a.method, "vllm")
    print("model:", model)
    if a.method == "mistral":
        use_merged_prompt_if_needed(a.host, model)
    out = R.run_try(a.split, "test", a.name, a.root, method=a.method, host=a.host, backend="vllm",
                    workers=a.workers, steps=R.STEPS, full_provisions=a.full_provisions)
    print("results in", out)


if __name__ == "__main__":
    main()

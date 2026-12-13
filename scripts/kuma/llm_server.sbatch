#!/bin/bash
# Final run of Qwen or Mistral (Tier 2, M4) on Kuma, the same way as on Colab: a vLLM server with the AWQ weights of
# the final runs (--dtype half, context 8192, seed 0, 16 parallel requests), then scripts/kuma/llm_server_run.py
# (src/tier2/llm_runs.run_try: all provisions, validation inputs, V5, V10, validate.py on the TEST side).
# From anywhere on Kuma (models: python scripts/kuma/download_models.py --awq, once, on the login node):
#     sbatch --export=ALL,METHOD=qwen    ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/llm_server.sbatch
#     sbatch --export=ALL,METHOD=mistral ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/llm_server.sbatch
# Output: data/processed/tier2/llm_server${OUTTAG}/<method>/test/<method>_awq_try5_final${VSUF}/ (all/, validation/,
# v5/, validation_report/). Committed final scores: results/tier2/provision_enforcement/<method>/.
# Differs from the Colab runs only by the GPU (L40S, not T4) and the vLLM version: a few rows can differ.
#SBATCH --job-name=cs433-llm-server
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G                  # l40s: at most 5.9 GB per CPU (8 CPUs)
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/cs433/logs/%x-%j.out
#SBATCH --account=cs-433
set -euo pipefail
PROJ="${PROJ:-$HOME/cs433/ml4s-ai-regulation-rsy}"   # the repository on Kuma
source "$PROJ/scripts/kuma/env.sh"      # venv, model caches, logs, cd to the repository
export HF_HUB_OFFLINE=1
: "${METHOD:?set METHOD=qwen or METHOD=mistral}"
P="$T2/provisions_v3/provisions.csv"
ROOT="$T2/llm_server${OUTTAG:-}/$METHOD"
TRY="${TRY:-${METHOD}_awq_try5_final$VSUF}"
MODEL=$(python -c "import tier2.llm_scoring as L; print(L.model_name('$METHOD', 'vllm'))")
PORT=$((8000 + ${SLURM_JOB_ID:-0} % 1000))   # one port per job: two servers on one node do not collide
HOST="http://localhost:$PORT"
echo "commit: $(git rev-parse HEAD) | scoring version: $TIER2_VERSION | $METHOD: $MODEL | port $PORT"
echo "provisions md5: $(md5sum "$P" | cut -c1-32)   (final file: cd890295f86e406894516eee6b259b58)"

SERVER_LOG="$LOGS/vllm-server-$METHOD-${SLURM_JOB_ID:-local}.log"
vllm serve "$MODEL" --dtype half --max-model-len 8192 --seed 0 --gpu-memory-utilization 0.90 \
    --max-num-seqs 16 --port "$PORT" > "$SERVER_LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for i in $(seq 180); do                  # up to 15 minutes to load
  curl -s "$HOST/v1/models" >/dev/null 2>&1 && break
  kill -0 $SERVER 2>/dev/null || { echo "vLLM server stopped:"; tail -40 "$SERVER_LOG"; exit 1; }
  sleep 5
done
curl -s "$HOST/v1/models" >/dev/null || { echo "vLLM server not ready after 15 min:"; tail -40 "$SERVER_LOG"; exit 1; }
echo "server ready ($SERVER_LOG)"

python scripts/kuma/llm_server_run.py --method "$METHOD" --host "$HOST" --split "$T2/split_v1" \
    --root "$ROOT" --try "$TRY" --full-provisions "$P"
echo "done -> $ROOT/test/$TRY"

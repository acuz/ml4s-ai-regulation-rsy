# Environment of this project on a SLURM cluster (written for EPFL Kuma). From the repository root:
#     source scripts/kuma/env.sh
# The .sbatch jobs source it themselves; submit them from the repository root (see scripts/kuma/README.md).
# Never put this in ~/.bashrc: it runs `module purge`.
#   code, data, results : this clone of the repository ($PROJ)
#   python env          : $VENV  (default: .venv in the repository, gitignored)
#   model caches        : $SCR   (default on a cluster: /scratch/$USER/ml4s-ai-regulation-rsy; big, NOT backed up)
#   job logs            : $PROJ/logs (gitignored)
# Set VENV or SCR before sourcing to put them elsewhere.
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PROJ
export VENV="${VENV:-$PROJ/.venv}"
export T2="$PROJ/data/processed/tier2"
if [ -n "${SCR:-}" ] || [ -d /scratch ]; then   # cluster: model caches on /scratch; laptop: your usual caches
  export SCR="${SCR:-/scratch/$USER/ml4s-ai-regulation-rsy}"
  export HF_HOME="$SCR/hf_cache"
  export XDG_CACHE_HOME="$SCR/cache"
  export VLLM_CACHE_ROOT="$SCR/vllm_cache"
  mkdir -p "$SCR"
fi
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1                 # logs appear live in logs/
export VLLM_ENABLE_V1_MULTIPROCESSING=0   # vLLM engine in the same process: frees the GPU at exit
mkdir -p "$PROJ/logs"
if command -v module >/dev/null 2>&1; then   # cluster: environment modules; elsewhere (laptop) skipped
  module purge
  module load gcc python                  # if this fails: `module avail python` and adapt
fi
[ -d "$VENV" ] && source "$VENV/bin/activate"
cd "$PROJ"

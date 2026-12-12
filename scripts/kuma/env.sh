# Environment of the CS-433 project on Kuma (EPFL SLURM cluster). Source it explicitly:
#     source ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/env.sh
# The .sbatch jobs source it themselves (see scripts/kuma/README.md).
# Never put this in ~/.bashrc: it runs `module purge`, and other courses' sessions and jobs must not see it.
# Everything of CS-433 lives in its own folders (paths of the report and of the runs of 4-11 Dec):
#   code, data, results : $PROJ  (default ~/cs433/ml4s-ai-regulation-rsy)
#   python env          : $VENV  (default ~/venvs/cs433-ml4s)
#   model caches        : $SCR   (default on a cluster: /scratch/$USER/cs433; big, NOT backed up)
#   job logs            : $LOGS  (default ~/cs433/logs; the .sbatch files write to /home/<user>/cs433/logs)
# Set VENV, SCR or LOGS before sourcing to put them elsewhere.
export PROJ="${PROJ:-$HOME/cs433/ml4s-ai-regulation-rsy}"   # the repository (another clone: set PROJ first)
[ -d "$PROJ/scripts/kuma" ] || { echo "env.sh: no repository in $PROJ (clone it there, or set PROJ)"; return 1 2>/dev/null || exit 1; }
export VENV="${VENV:-$HOME/venvs/cs433-ml4s}"
export LOGS="${LOGS:-$HOME/cs433/logs}"
export T2="$PROJ/data/processed/tier2"
export PYTHONPATH="$PROJ/src${PYTHONPATH:+:$PYTHONPATH}"   # the code in src/ (same as `pip install -e .`, pyproject.toml)
export TIER2_VERSION="${TIER2_VERSION:-v3}"   # scoring rules, src/tier2/scoring_version.py: v3 (final) or v2
case "$TIER2_VERSION" in v2) VSUF="" ;; v3) VSUF="_v3" ;; *) echo "env.sh: TIER2_VERSION must be v2 or v3"; return 1 2>/dev/null || exit 1 ;; esac
export VSUF                                   # suffix of the output folders of a v3 run (v2: none, as in git)
if [ -n "${SCR:-}" ] || [ -d /scratch ]; then   # cluster: model caches on /scratch; laptop: your usual caches
  export SCR="${SCR:-/scratch/$USER/cs433}"
  export HF_HOME="$SCR/hf_cache"
  export XDG_CACHE_HOME="$SCR/cache"
  export VLLM_CACHE_ROOT="$SCR/vllm_cache"
  mkdir -p "$SCR"
fi
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1                 # logs appear live in $LOGS
export VLLM_ENABLE_V1_MULTIPROCESSING=0   # vLLM engine in the same process: frees the GPU at exit
mkdir -p "$LOGS"
if command -v module >/dev/null 2>&1; then   # cluster: environment modules; elsewhere (laptop) skipped
  module purge
  module load gcc python                  # if this fails: `module avail python` and adapt
fi
[ -d "$VENV" ] && source "$VENV/bin/activate"
cd "$PROJ"

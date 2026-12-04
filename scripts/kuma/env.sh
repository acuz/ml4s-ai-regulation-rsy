# Environment of the CS-433 project ONLY. Source it explicitly:  source ~/cs433/ml4s-ai-regulation-rsy/scripts/kuma/env.sh
# Never put this in ~/.bashrc: your CS-471 sessions and jobs must not see it.
# Everything lives under its own folders, separate from CS-471:
#   code + results : ~/cs433/ml4s-ai-regulation-rsy   (/home: backed up by SCITAS)
#   python env     : ~/venvs/cs433-ml4s
#   model caches   : /scratch/$USER/cs433            (/scratch: big, fast, NOT backed up)
export PROJ="$HOME/cs433/ml4s-ai-regulation-rsy"
export VENV="$HOME/venvs/cs433-ml4s"
export SCR="/scratch/$USER/cs433"
export T2="$PROJ/data/processed/tier2"
export HF_HOME="$SCR/hf_cache"
export XDG_CACHE_HOME="$SCR/cache"
export VLLM_CACHE_ROOT="$SCR/vllm_cache"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1          # logs appear live in ~/cs433/logs
export VLLM_ENABLE_V1_MULTIPROCESSING=0   # vLLM engine in the same process: frees the GPU at exit
mkdir -p "$SCR" "$T2/scores" "$HOME/cs433/logs"
module purge
module load gcc python            # if this fails: `module avail python` and adapt
[ -d "$VENV" ] && source "$VENV/bin/activate"
cd "$PROJ/src/tier2"

set -eu
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
for arm in "$@"; do
 timeout 10800 python3 experiments/10_llama_scores/run.py "q$arm" 0 >review/q"$arm".log 2>&1
done

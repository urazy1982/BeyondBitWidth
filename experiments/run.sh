set -eu
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
for arm in "$@"; do
 timeout 2400 python3 experiments/10_llama_scores/run.py "$arm" 0 >review/"$arm".log 2>&1
done

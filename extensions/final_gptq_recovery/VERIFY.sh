#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
sha256sum --strict --quiet -c SHA256SUMS
python3 experiments/final_gptq_recovery/recompute.py
sha256sum --strict --quiet -c SHA256SUMS
echo "FINAL GPTQ RECOVERY VERIFICATION PASS"

#!/usr/bin/env bash
set -euo pipefail
if (( $# ));then archive="$(realpath "$1")";set -- "$archive";fi
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
sha256sum --strict --quiet -c SHA256SUMS
python3 experiments/16_a1/historical.py "$@"
for name in verify regression check_bounded layer_errors cohorts tables final_checks;do python3 "experiments/15_rc2/$name.py";done
bash VERIFY.sh
python3 experiments/16_a1/analysis_a1.py
python3 experiments/16_a1/report_a1.py
bash extensions/final_gptq_recovery/VERIFY.sh
bash extensions/fp4_engine/VERIFY.sh
sha256sum --strict --quiet -c SHA256SUMS
echo 'CONSOLIDATED CPU VERIFICATION PASS'

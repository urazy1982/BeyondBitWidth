#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
sha256sum --strict --quiet -c TWO_CONCERNS_SHA256SUMS.txt
python3 experiments/two_concerns_2026_12_29/tests.py
echo 'TWO CONCERNS VALIDATION PASS'

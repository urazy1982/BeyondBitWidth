#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1
sha256sum --quiet --strict -c SHA256SUMS
python3 verify.py
python3 report.py
sha256sum --quiet --strict -c SHA256SUMS
echo 'FP4 ENGINE CPU VERIFICATION PASS'

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum --quiet -c SHA256_v131.txt
cd delta
python3 -B verify.py
echo 'ALL CHECKS PASSED'

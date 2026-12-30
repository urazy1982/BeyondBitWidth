set -eu
(cd source && sha256sum -c SHA256SUMS.txt)
python -B test_stats.py
for mode in reference pilot full; do python -B verify.py "$mode"; done

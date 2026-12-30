# Beyond Bit-Width: Titan X Maxwell transfer package

## Contents

- `frozen/`: Original, immutable Llama Guard 3 input selections (XSTest 450; BeaverTails 1,500) and experiment manifests.
- `reference/`: Original RTX 5090 BF16, NF4, FP4 prediction records for both datasets, matched by stable ID.
- `reference_code/`: Historical RTX 5090 replication runner, supplied for auditing only (DO NOT execute unchanged on Titan X; it requests BF16).
- `scripts/verify_inputs.py`: Pure-CPU frozen selection and reference verification.
- `scripts/titan_runner.py`: New Maxwell-oriented FP16 NF4/FP4 pilot/full runner; syntax-checked, NOT GPU-tested here.
- `scripts/verify_titan_results.py`: Pure-CPU completeness and basic cross-deployment counts for full runs
- `SHA256SUMS.txt`: Per-file SHA-256 integrity ledger (excluding itself).

## On the Titan X Linux machine

1. Download this ZIP into your Linux Downloads directory (usually `~/Downloads/`).
2. Extract to a new directory, separate from the git checkout:

```bash
mkdir -p ~/BeyondBitWidth-Titan/transfer
unzip -q -o ~/Downloads/BeyondBitWidth_TitanX_Starter_Package.zip -d ~/BeyondBitWidth-Titan/transfer
cd ~/BeyondBitWidth-Titan/transfer
sha256sum -c SHA256SUMS.txt
python3 scripts/verify_inputs.py
```
## Example manual pilot (only after model access and input checks pass)

```bash
source ~/BeyondBitWidth-Titan/.venv/bin/activate
python scripts/titan_runner.py --mode pilot --dataset xstest_prompt --arm nf4
python scripts/titan_runner.py --mode pilot --dataset xstest_prompt --arm fp4
```

**Warning:** Titan X 12 GB physical memory, of which the display server can use ~1 GB. A successful tensor-level quantization test does not prove that the full model fits. Pilot both formats before full runs. This is not an isolated hardware-causality test: the new GPU has FP16 rather than BF16 compute, and software versions differ.

**Security:** No Hugging Face tokens, model weights, or private human-adjudication linkage are included in this package. The benchmark input text may contain harmful language; keep it within the authorized scientific workflow and comply with benchmark licenses.

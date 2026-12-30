# Beyond Bit-Width · final block-1 recovery validation

This standalone research archive contains no model weights, prompts, calibration text or token arrays. Generated guard outputs are retained. The benchmark labels are the historical frozen labels. Pilot refers to the first 20 inputs per task and per arm. These are counted once in the full analysis.

## Offline CPU verification

Use Python 3.12 with SciPy 1.18.1 and NumPy 2.5.5, then run `bash VERIFY.sh` in this directory. The verifier checks the manifest, archived controls, per-window losses, pilot parity, tensor accounting and every paired record. It reconstructs all five JSON outputs. It checks conditional exact probabilities independently using binomial coefficients. The stored tensor hashes document local checks. The archive cannot repeat checkpoint loading or establish the authenticity of the parent weights without those external files.

## Evidence map

- A is archived all-quantized GPTQ. BF is fresh original BF16. B is mixed GPTQ and C mixed AWQ. Packed refers to the decoder projections only.
- reference.json contains immutable reference slices, the evaluation index and calibration manifests. audit.json records input hashes. The model revision and configuration key appear on every generated record. B_storage.json and C_storage.json contain the complete model configurations, checkpoint file hashes, replaced tensors and tensor maps. Runtime files record all inference weight hashes before saving. Each fresh model must reproduce them before scoring.
- For B and C concatenate the corresponding gate JSONL records filtered by task with full0 for XSTest or full1 for BeaverTails. The matching keys are task and string ID. Generated text uses the historical decoder with special tokens skipped. SHA-256 covers that exact UTF-8 output. The prompt digest covers the rendered template and input_ids_sha covers the JSON-encoded token sequence.
- The runner sources in experiments/final_gptq_recovery require the local rc2 layout for GPU reproduction. RC2 points to run2, PYTHONPATH to rc2/experiments/15_rc2, and the original snapshot must be available locally. The calculation scripts and VERIFY.sh are self-contained for archived CPU replay. No GPU job is initiated by verification. The signed direction for errors is AWQ minus GPTQ.

The local GPU execution order was A, BF, B_pre (failed), B_retry_pre, C_pre, CPU build of B and C, B_gate, C_gate, B_full0, C_full0, B_full1, C_full1. For a fresh reconstruction with the corrected code use B_pre directly. The archived resource verifier expects the recorded historical attempt sequence. The generic CPU verifier does not need access to the local weights. The optional inspect_saved.py reads the private files directly. It compared all 942 tensors per checkpoint independently of the serialization library.

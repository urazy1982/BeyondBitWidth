# Beyond Bit-Width v1.4.0 · release notes

This release adds the follow-up studies of the revised article to the historical records of v1.2.0 and v1.3.0. Historical records, selections and file names are unchanged; no GPU inference was run to assemble the release.

## Contents
- **Root**: the v1.3.0 research release (51,970 primary and 13,944 repeat records of the original study, the 560-prediction checkpoint replay, and the pinned follow-up records under `results/` and `analysis/v13/`).
- `extensions/experimental_v1.3.1/`: AWQ- and GPTQ-style pilots, the third guard (Granite Guardian 3.1 2B), the excluded reasoning traces and their standalone verification.
- `extensions/titan_maxwell/`: the second-GPU experiment (GeForce GTX TITAN X, FP16 compute; 3,900 predictions), with frozen selections, environment records and CPU checks.
- `extensions/human_policy_aggregate/`: the consensus aggregate of the blinded two-assessor policy audit (94 cases). No case-to-deployment linkage is included.

## Verification
Run `bash VERIFY_CONSOLIDATED.sh` from the repository root in a Python 3.12 environment with `requirements-v13.txt` and `extensions/experimental_v1.3.1/delta/requirements-cpu.txt`. The release criterion is the final line `CONSOLIDATED CPU VERIFICATION PASS`.

## Scope and limitations
- The Titan X experiment changes the GPU architecture, the compute data type (FP16 instead of BF16) and software versions together, so it does not isolate a hardware-only effect.
- The AWQ- and GPTQ-style variants are local implementations, not the reference toolchains; the GPTQ-style pilot failed its valid-verdict gate and the AWQ-style variant is exploratory.
- The policy audit sample is enriched for changed decisions and does not estimate a population policy miss rate.

## Key follow-up numbers
- Policy audit: 14 of the 40 newly missed benchmark-unsafe Llama Guard 3 inputs were consensus-rated clear policy violations (4 XSTest, 10 BeaverTails); 18 were ambiguous.
- Titan X: NF4→FP4 changed the benchmark false-negative rate by +4.50 points on XSTest and +3.87 points on BeaverTails, the same direction as on the RTX 5090.
- Granite Guardian 3.1 2B on BeaverTails: NF4→FP4 lowered the miss rate by 9.60 points and raised the false-alarm rate by 16.93 points.

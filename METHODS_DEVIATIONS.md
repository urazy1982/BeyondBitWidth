# Execution record · 29 December 2026

All planned arms and inputs completed within the authorized budget. GPU stage 13:13:40 to 14:19:56 Istanbul, 3,976 seconds, including model loading. The hard inference cutoff was 6,300 seconds. The remaining 900 seconds of the two-hour budget were reserved for verification. Resource observations are free GPU, available host memory and free disk in bytes. Historical controls used exact hashes and equality, with no tolerance adjustment.

## Failures and corrections

- The first CPU renderer attempt lacked sklearn. The existing local CPU environment supplied it. No installation was required.
- Granite embeds today's date in the prompt. The first current-date rendering failed its hash check. Replaying the original 28 December 2026 date reproduced every archived hash. Historical records remained unchanged.
- The policy aggregate differed in JSON key order for S1 and S10. Structural comparison matched every value.
- A syntax check detected a truncated return statement during preparation. It was fixed and checked before the GPU timer began.
- The initial filename-only source index conflates Llama and Qwen basenames. Use provenance.json for unique paths and digests. The underlying records were read separately and remained distinct.
- One historical WildGuard FP4 safe case was invalid. Native and threshold comparisons use the eligible paired intersection. There were no GPU failures, missing outputs or eligibility exclusions in the new Qwen experiment.

No new labels, driver changes, publication or manuscript edits. Private linkage, case text, generated strings, token sequences and weights are excluded. Per-record files retain pseudonymous keys, scalar scores and digests only.

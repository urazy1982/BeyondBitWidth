# Changelog

## v1.4.0 — follow-up studies for the revised article
- **New title** of the accompanying article: "Beyond Bit-Width: Equal-Bit Quantization Formats Change the Moderation Decisions of Deployed LLM Guards".
- **Follow-up studies added** (planned after the original results were known; plans in `ANALYSIS_PLAN_v1.3.md` and `extensions/experimental_v1.3.1/ANALYSIS_PLAN_v1.3.1.md`): saved Llama Guard 3 decision scores, pinned full reruns of Qwen3Guard and Llama Guard 3, quantization error on the guards' own weights, Llama Guard 3 under FP8, INT8, bitsandbytes 0.49.2 and llama.cpp GGUF Q4_0/IQ4_NL, a local AWQ-style variant (exploratory) and a GPTQ-style pilot (failed its valid-verdict gate), Granite Guardian 3.1 2B as a third guard, and the reasoning traces excluded by the original length limit.
- **Second GPU**: `extensions/titan_maxwell/` repeats the Llama Guard 3 NF4/FP4 contrast on a GeForce GTX TITAN X with FP16 compute (3,900 predictions).
- **Policy audit**: `extensions/human_policy_aggregate/` holds the consensus aggregate of the blinded two-assessor audit (94 cases). Individual judgments and the case linkage are not released.
- **One verification entry point**: `VERIFY_CONSOLIDATED.sh` runs every component's verifier; `CONSOLIDATED_SHA256SUMS.txt` covers the whole release.
- The historical v1.3.0 manifest (`SHA256_v13.txt`) is unchanged; `verification/v14/check_v13_manifest.py` checks it against archived copies of the rewritten root documents and against `verification/v14/WITHHELD_SHA256.txt` for pre-release notes that are not published.
- Historical prediction records, selections and runners are unchanged.

## v1.3.0 (local research revision)

Adds separate pinned follow-up records, model-weight diagnostics, paired score intervals, revised acceptance gate, corrected length covariates, tests and numerical traceability. Historical results preserved. See ANALYSIS_PLAN_v1.3.md for post hoc choices.

## v1.2.0 (2026-11-15) — release cited by the manuscript
- **Qwen3Guard checkpoint provenance.** Added `reproducibility/qwen_cache_pinned_replay/`: the single cached
  snapshot `6ec42827da0c1ff11e7a49dc269d2e810d27e108` was reloaded under NF4 and FP4, and all 152 historical
  NF4–FP4 disagreements plus 128 fixed-seed controls were re-run (560 predictions). All 560 verdicts and generated
  texts match the archived records. This corroborates, but cannot prove, the historical revision, which the original
  manifests did not record. Includes the pinned runner, frozen subset, outputs and a standard-library CPU verifier.
- **Analyses used in the paper are complete in one place.** `extra_stats.py` (RQ5–RQ6), `supp_stats.py`
  (supplementary material, including `nf4_fp4_flips.csv`, the released list of flipped inputs) and
  `make_figures_ext.py` (Figs. 2, 5, 8) are included with their reference outputs.
- `verify_all.sh` now has six steps (checksums, primary records, repeatability, paper tables, RQ5–RQ6, supplement);
  `verify_all_cpu_and_replay.sh` additionally verifies the replay.
- `CITATION.cff` points to this repository; `SHA256SUMS.txt` rebuilt.
- Historical records and original experiment runners are unchanged.

## v1.1.0 (2026-11-09)
- Added the extended analyses (RQ5–RQ6), supplementary tables and the codebook, pairwise and power figures.

## v1.0.0 (2026-11-09)
- First public release: raw prediction records (51,970 primary, 13,944 repeat), GPU runners, raw-record
  verifiers and paper statistics.

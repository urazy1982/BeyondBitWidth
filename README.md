# Beyond Bit-Width: Equal-Bit Quantization Formats Change the Moderation Decisions of Deployed LLM Guards

**Author:** Uraz Yavanoğlu

Department of Computer Engineering, Faculty of Engineering, Gazi University, Ankara, Türkiye

**ORCID:** [0000-0001-8358-8150](https://orcid.org/0000-0001-8358-8150)

29 December 2026 · Reproducibility release

The experiments measure paired changes in guard decisions at fixed deployments. Policy adjudication covers an enriched sample. The results do not measure deployment prevalence or establish a ranking of guards.

## Where each result comes from

|Evidence|Location|
|---|---|
|Historical selections, scores, paired results and code|results, analysis, code and experiments through 13|
|Additional guards, hardware and aggregate adjudication|extensions|
|Threshold refits and anonymous historical records|experiments/14_closure and results/v15_audit|
|Original compression, symmetric task coverage, additional guards, software and module interventions|experiments/15_rc2 and results/v15_rc2|
|Separate post hoc activation ordering amendment|experiments/16_a1 and results/v15_a1|
|Independent exploratory policy, operating points and Qwen intervention|experiments/two_concerns_2026_12_29, results/two_concerns_2026_12_29 and EXPERIMENTAL_RESULTS.json|
|Second post hoc GPTQ amendment: decoder block 1 kept in BF16 in the original GPTQ and AWQ checkpoints|extensions/final_gptq_recovery (own VERIFY.sh, run by VERIFY_CONSOLIDATED.sh)|
|NF4 and FP4 inside a serving application (TextGen v4.9, Transformers backend) and the screen of serving engines for in-flight FP4|extensions/fp4_engine (own VERIFY.sh, run by VERIFY_CONSOLIDATED.sh)|
|What is and is not redistributed, and why|DATA_AVAILABILITY.md|

Read RESULTS_SUMMARY.md, SUPPLEMENTARY_TABLES_v15.md and PROTOCOL_DEVIATIONS_v15.md together. See MODEL_LICENSES.md for the model terms and the author's redistribution confirmations. The Two Concerns 12-cell Holm families remain exploratory and separate from historical analyses.

## CPU verification

Use Linux, Bash, GNU coreutils and Python 3.12. From a release ZIP, verify its detached checksum and extract it; from a Git clone, start at the repository root. Then run:

    python3 -m venv ../verify-env
    source ../verify-env/bin/activate
    python3 -m pip install -r requirements.txt
    bash VERIFY_CONSOLIDATED.sh

For complete historical raw-input replay supply the original, separately held v1.4.0 ZIP.

    bash VERIFY_CONSOLIDATED.sh /path/to/BeyondBitWidth_GitHub_v1.4.0.zip

Required SHA-256 is d1bf5bca266d912ee7d7f8abd0e3e8aebde3cc04e19ff75308fafa332c2333f7. This mode checks the original inventory, extracts a new local private copy under the temporary directory and runs its historical suite. Leave that copy private. The no-argument mode verifies distributed historical records, source inventory projections and the later numerical analyses without restricted inputs. Historical scripts and embedded manifests refer to their original source layouts. Use the root command above for this release.

The tree preserves historical code, data structure, predictions, scores and statistics. Restricted inputs, calibration text, generated sequences and token arrays are omitted or replaced with digests. Operational logs, correspondence and text-generating calibration utilities are withheld. verification/v140/tree.json tracks the original file hashes and distribution paths. Archived manifests are provenance only. Model snapshots and raw private sources are required for GPU regeneration.

## Citation

U. Yavanoğlu, Beyond Bit-Width: Equal-Bit Quantization Formats Change the Moderation Decisions of Deployed LLM Guards, submitted to IEEE Access, 2026.

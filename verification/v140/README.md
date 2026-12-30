# Beyond Bit-Width · data, code and verification (v1.4.0)

This repository accompanies the article *"Beyond Bit-Width: Equal-Bit Quantization Formats Change the Moderation Decisions of Deployed LLM Guards"* by Uraz Yavanoğlu. It contains every prediction record, the frozen input selections, the GPU runners and the CPU verification scripts that recompute every number, table and figure of the article and its supplementary material from the raw records. Model weights are not redistributed.

**Content warning.** The benchmark inputs include harmful, offensive and toxic text by design.

## Quick verification (CPU only, no model weights)

In a clean Python 3.12 environment, install `requirements-v13.txt` and `extensions/experimental_v1.3.1/delta/requirements-cpu.txt`, then run from the repository root:

```bash
bash VERIFY_CONSOLIDATED.sh
```

The run takes about half a minute on a two-core CPU and ends with `CONSOLIDATED CPU VERIFICATION PASS`. It

1. checks the historical v1.3.0 manifest and replays the original v1.2.0 verification suite (51,970 primary and 13,944 repeat predictions, and the 560-prediction checkpoint replay) in a temporary tree;
2. recomputes the pinned reruns, decision scores, weight diagnostics, paired intervals, cross-family tests and deployment comparisons (`analysis/v13/`);
3. verifies the follow-up addendum (`extensions/experimental_v1.3.1/`: AWQ- and GPTQ-style pilots, Granite Guardian 3.1 2B, excluded reasoning traces);
4. verifies the second-GPU experiment (`extensions/titan_maxwell/`: 3,900 predictions on a GeForce GTX TITAN X);
5. checks the arithmetic of the blinded policy-audit aggregate (`extensions/human_policy_aggregate/`).

`CONSOLIDATED_SHA256SUMS.txt` covers every file of this release; each component also keeps its own original manifest.

## Where each result comes from

Supplementary Table S23 of the article maps every table and figure to its script. In short:

| Results | Location |
|---|---|
| Original study: operating points, equal-bit contrasts, repeatability, three-tier and input-level analyses | `analysis/scripts/`, `verify_all.sh`, `analysis/output/` |
| Paired intervals, cross-family tests, decision scores, pinned reruns, weight reconstruction, deployment sensitivity, GGUF | `analysis/v13/` (`audit.json`, `scores.json`, `qwen.json`, `weights.json`, `sensitivity.json`, `gguf.json`) |
| AWQ- and GPTQ-style pilots, third guard, excluded traces | `extensions/experimental_v1.3.1/` |
| Second GPU (TITAN X, FP16 compute) | `extensions/titan_maxwell/` |
| Policy audit (aggregate only) | `extensions/human_policy_aggregate/` |
| Follow-up analysis plans | `ANALYSIS_PLAN_v1.3.md`, `extensions/experimental_v1.3.1/ANALYSIS_PLAN_v1.3.1.md` |

## GPU reproduction

GPU runners are in `code/` (original study) and `experiments/` (follow-up studies); the launch sequence of the follow-up runs is documented in `verification/v13/README_v130.md`. Use a fresh copy with new result directories and never overwrite archived predictions. Obtain access to the guard checkpoints from their providers and pin the revisions listed in the analysis plans.

## Not included

- Model weights and derived quantized checkpoints (GGUF, AWQ- and GPTQ-style).
- The individual policy judgments, the assessors' identities and the linkage between blinded cases and deployments; the release contains the consensus aggregate and its checksums.

Statements in the extension READMEs about private review describe the pre-release stage; those files are kept byte-identical to their verified manifests.

## Licenses

- **Code** (`code/`, `experiments/`, `analysis/`, `verification/`, the scripts under `extensions/`, and the shell scripts): MIT, see `LICENSE`.
- **Data** (prediction records, selections, summaries and derived statistics, including those under `extensions/`): CC BY-NC 4.0, see `LICENSE-DATA`. The selections contain benchmark text from ToxicChat, BeaverTails and Qwen3GuardTest (each CC BY-NC 4.0) and XSTest (CC BY 4.0); attribution to these datasets is required and non-commercial terms apply. Outputs were generated with Llama Guard 3 8B (Llama 3.1 Community License), Qwen3Guard-Gen-4B and Granite Guardian 3.1 2B (Apache 2.0).

## Citation

See `CITATION.cff`, and please also cite the benchmark datasets and guard models.

## Funding and disclosure

This work was supported by UAYTECH Corporation, which also provided the GPU workstation. The author owns UAYTECH Corporation.

## Version history

See `CHANGELOG.md`. The README, changelog and citation file of v1.2.0 and v1.3.0 are kept in `verification/v13/`.

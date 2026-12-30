# Beyond Bit-Width · v1.3.0 research revision

This local research package extends the historical v1.2.0 release. No submission or publication authorization is implied. The original README is retained in verification/v13. The historical checkpoint revision for Qwen was inferred retrospectively. New runs cannot change that provenance.

## CPU verification
In a clean Python 3.12 environment install the versions in requirements-v13.txt, activate the environment and run `bash verify_v13.sh` here. Do not enable Python optimization. The verifier restores historical text serialization only in a temporary tree, runs the original suite and replay, tests pairing and inference statistics, recomputes follow-up results and checks the registry. New analyses use analysis/v13. Figures can be regenerated with `python analysis/v13/figures.py figures`. Do not run standalone legacy checks on the Git-normalized checkout and interpret a text checksum failure as changed model behavior.

## GPU reproduction
Use a separate fresh copy with new result directories for independent experiments. Retain historical results and frozen selections. Never overwrite or merge archived predictions. Inspect the plan and amendments. Obtain checkpoint access independently. Cache each pinned model and tokenizer from ANALYSIS_PLAN_v1.3.md. See review/gpu.freeze for the primary environment, review/shards.log for shard identities and experiments for launch scripts. Use Python bytecode suppression and offline mode. Run the following from repository root in the recorded GPU environment.

1. Verify plan selection hashes and run python experiments/12_qwen_full_pinned/preflight.py. Run python experiments/length.py and python experiments/think.py with the original thinking.jsonl snapshot identified by results/v13_thinking/lengths.json. Reconstruct only in the independent run tree.
2. Pilot python experiments/10_llama_scores/run.py bf16 4, then bash experiments/run.sh bf16 nf4 fp4. Each arm generates greedily and scores sequences under the model's own full-vocabulary logits. An integer zero selects the complete inputs. Atomic checkpoints resume by ID prefix.
3. Run python experiments/11_actual_weights/run.py and python experiments/11_actual_weights/codes.py. These use local BF16 safetensors, not distributed weights. No tokenizer or generation is involved.
4. Pilot qbf16 as above. Run bash experiments/12_qwen_full_pinned/run.sh nf4 fp4 bf16. Use the offline finegrained-fp8 snapshot pinned inside the inference runner. Install bitsandbytes==0.49.2 with --no-deps --target into a separate empty directory. Set ALT_DIR to that absolute directory and run bash experiments/followup.sh. Check each exit code in review/queue.log. Never infer success from the last shell exit alone.
5. See experiments/13_gguf/README.md for the independent serving comparison. Exclude all checkpoint and derived GGUF assets from redistribution.

## Licenses
- **Code** (`code/`, `verification/`, `analysis/scripts/`, `verify_all.sh`): MIT, see `LICENSE`.
- **Data** (`results/`, `analysis/output/`, `verification/reference_outputs/`): CC BY-NC 4.0, see `LICENSE-DATA`. The selection files contain benchmark text from ToxicChat, BeaverTails and Qwen3GuardTest (each CC BY-NC 4.0) and XSTest (CC BY 4.0); attribution to those datasets is required, and non-commercial terms apply. Model outputs were produced with Llama Guard 3 (Llama 3.1 Community License) and Qwen3Guard.

**Content warning.** The benchmark inputs include harmful, offensive and toxic text by design.

## Citation
See `CITATION.cff`. Please also cite the benchmark datasets and guard models listed there.

## Funding and disclosure
This work was financially supported by UAYTECH Corporation, which also provided the GPU workstation. The author is the owner of UAYTECH Corporation.


## Analysis index

In case of an INT8 timeout, copy the last unmodified ToxicChat JSON to review/INT8_checkpoint.json and resume with the original runner, qint8 0. The verification requires that saved prefix to match the completed data exactly. The historical pilot failures and the offline cache recovery are in the run logs. The pre-existing unresolved SHA checks refer only to the original Git text normalization and README update. verify_v13.sh checks original release bytes separately.

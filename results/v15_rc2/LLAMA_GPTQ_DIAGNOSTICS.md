# Llama GPTQ diagnostics

The Llama Guard 3 checkpoint produced with llmcompressor 0.15.0 GPTQ and UltraChat failed the prespecified quality check. WikiText-2 perplexity rose from 8.867903 for the independently loaded original BF16 model to 133.510834 (15.06×, limit 1.15×). The failure applies to this checkpoint implementation and calibration. It does not establish that GPTQ is inherently unsuitable for guard models. The cause remains unresolved. No full benchmark evaluation or GPTQ versus AWQ effect is reported for this Llama checkpoint.

## Evaluation path

The four original BF16 shard digests matched pinned Hub metadata. Model and tokenizer revision 7327bd9f6efbbe6101dc6cc4736302b3cbb6e425 was common to both runs. Removing quantization metadata left the same base configuration. Re-encoding the pinned raw test split with double newlines, no chat formatting and no added special tokens reproduced all 128 nonoverlapping 512-token windows. The separate guard prompt check matched 1,950 archived render hashes.

The original mean FP32 cross-entropy used positions 0–510 to predict positions 1–511 within each window. All 65,408 targets had equal weight. Perplexity exponentiates the pooled mean loss. Explicit all-one attention masks under causal attention, model-internal shifted labels and independent FP64 log-sum-exp subtraction reproduced 8.867906 and 133.510871. Maximum absolute window differences were below 0.00000132 nats per target. Independent unpacking matched all 224 projections exactly. Plain BF16 linear modules reproduced all original GPTQ window losses exactly.

Loss increased in all 128 windows. The median increase was 0.1652 nats per target and the largest was 15.3055. Ranked retrospectively, 13 windows accounted for 48.22% and 32 for 87.48% of total excess loss. No window was excluded. The synthetic sensitivity checkpoint also failed (21.3346, higher loss in all 128 windows).

## Checkpoint inspection

Both recipes used asymmetric W4A16, groups and blocks of 128, 1% damping, disabled activation ordering and batch size one. The 32 layers each contributed four attention and three MLP projections. The output head was excluded. All 67 exempt tensors matched BF16. The packed weights, packed zero points, BF16 scales and original shapes had the expected keys, types and dimensions. Payload offsets covered the file exactly. All 54,525,952 scales were finite and positive per checkpoint (median 0.004395, range 0.000435–0.083984). UltraChat median projection relative L2 error was 0.1247, largest at layer 0 key projection (0.2515). These checks do not isolate a causal layer or rule out quantization-time errors.

The 256 pinned first-shard UltraChat conversations re-rendered exactly (291,916 tokens, 321–1,843 per example, median 1,144, 17,605 distinct tokens). The common 146-token prefix accounted for 12.8% of tokens. The synthetic set had 32 conversations (7,701 tokens, 224–260 per example, median 241, 186 distinct tokens). The ten most frequent tokens accounted for 22.0% and 28.3% respectively. The compressor used its length-aware sampler with shuffling disabled. The difference in perplexity between these checkpoints cannot isolate the effect of any single calibration property.

## Verdict pilot

The original UltraChat GPTQ checkpoint produced 20/20 parseable scored XSTest outputs (19 safe, 1 unsafe) and 20/20 parseable scored BeaverTails outputs (17 safe, 3 unsafe). Malformed counts were zero in both. Parsing establishes format validity only. The quality gate remains failed. No corrective recipe has been substituted.

Run experiments/15_rc2/regression.py --primary from the candidate root for CPU replay. The complete paired loss records are in window_original.csv and align-L-*.jsonl. The recipe and serialization checks use recipe_audit.py with private source artifacts and export only aggregate diagnostics.

## Bounded exploratory follow-up · 29 December 2026

The original pre-save object was unavailable. A separate replay of the pinned calibration and compressor generated an identical file SHA-256, 963/963 identical tensor digests, identical layouts, configuration and recipe. All 224 projections agreed on group reconstruction, scale hashes, zero-point hashes and layout. Groups were contiguous with no activation ordering or index permutation. Raw pre-save BF16 parameter hashes matched 0/224 expanded weights. Those raw tensors are distinct from the weights applied by the active frozen quantization forward pass. The native pre-save pass, reload and historical run had exactly equal NLL on every window (133.510834 perplexity). The loss elevation was already present before saving.

Post hoc layer selection used the equal-weight mean of seven projection-relative Frobenius errors defined in BOUNDED_PLAN.md. The largest were blocks 0 (17.95%) and 1 (14.73%). Blocks 2, 30 and 31 also exceeded the exploratory robust cutoff. Among projection types the largest mean was key projection (13.63%). Eight rank-stratified windows gave median residual relative L2 distances of 0.0926, 0.0883 and 0.9624 after blocks 0, 1 and 31. The first crossing of 0.25 was block 4 (zero-based). This selected sample cannot locate a causal onset.

|BF16 blocks restored|Perplexity|Mean NLL change vs GPTQ|Windows improved / 128|
|---|---:|---:|---:|
|0|638.9508|+1.5656|36|
|1|9.4792|−2.6451|126|
|0 and 1|9.4618|−2.6469|125|

The layer 1 arm resumed from a fresh load after an assertion prevented measurement of an unintended layer. No layer 2 loss was taken. These interventions suggest sensitivity to the combination of early blocks. The specific quantization failure remains unresolved. Diagnostics stop here. The original checkpoint failed and neither mixed model was tested as a deployable recipe.

Both synthetic pilots also parsed 20/20 outputs per task, without malformed outputs. Parseability concerns output structure. Perplexity measures language-model degradation. Benchmark-relative detection requires paired verdicts on the planned benchmark, which are unavailable for this failed Llama GPTQ recipe.

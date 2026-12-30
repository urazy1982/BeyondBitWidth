# Follow-up analysis index

Use the archived raw JSON and CSV files under results/v13_* as immutable evidence. The CPU command is bash verify_v13.sh from repository root. The formal plan and dated amendments are in ANALYSIS_PLAN_v1.3.md. The original analysis/output directory is unchanged.

|Code|Scope|
|---|---|
|audit.py|Historical discordances and acceptance function, profile-score inversion, paired contrasts, common-detection sensitivities, thinking-trace census|
|length.py|Two-sided rank tests on corrected model-specific input lengths|
|tiers.py|Exploratory four-task and all-pair directional tests with explicit Holm families|
|scores.py|Mean shifts, paired score inference and held-out rules. With no argument emits scores.json data, raw uses initial unrounded margins, extended covers FP8 and INT8|
|details.py|Conditional error rates relative to greedy FP4, threshold spread, reliability bins, bootstrap differences in medians|
|weights.py|Matrix, layer, depth and model-level census with both occupancy definitions|
|qwen.py|Pinned replication and completed-label probabilities. Discrepancy IDs correspond to restricted scores versus fresh greedy verdicts|
|sensitivity.py|Alternate bitsandbytes and longer-context analyses|
|gguf.py|Deployment contrast using actual payload size|
|summary.py|Duration, coverage and interrupted run prefix audit|
|figures.py|Vector and raster exports for probability and weight analyses|
|check_raw.py, tests.py, verify.py|Parsing, invariant checks, independent tests and regenerated numerical outputs|
|claims.py|Registry, numerical table generation and exact output comparison|
|prose.py, insertions.py| When run with the corresponding handoff directory. Only code is included here|
|policy.py|Post-freeze tool for two independent human rating files, not a source of labels|
|release.py|Local packaging from a curated Git index, without uploading|

For each analytical module, redirect standard output to a new file to reproduce its JSON, e.g. python analysis/v13/scores.py extended > /tmp/extended.json. Retain full precision for comparisons. The archived scripts use assertions. Run with optimization disabled. Report the two-sided exact test on discordances, each named Holm family, and marginal intervals separately. In a contrast positive and negative entries refer to the named endpoint. In particular, increases in accuracy have the opposite interpretation to increases in false-negative rate. A gross confidence bound is not an interval for net change.

Label-score records store raw generated token IDs, generated string, verdict, full-vocabulary conditional sequence log likelihoods (ll), restricted probabilities (p) and unsafe-minus-safe log margin. See meta.seq for exact complete label token IDs, including the common prefix of length meta.k. The sequence sum starts after this prefix. The normalization for all entries is softmax(ll). Llama inputs and outputs use the official template. Qwen Controversial requires a separate continuation score. A greedy first token can win a tie even if its continuation makes the completed sequence less probable. No historical verdict was replaced by a score-derived decision.

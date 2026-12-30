# Titan X validation • local research archive

Keep the supplied benchmark text within the authorized workflow. The source directory is a private working copy of the transfer, including its historical scripts. Do not redistribute without checking permissions. No model weights are bundled.

## CPU audit

From the extracted root with Python 3.12 and SciPy as in freeze.txt run

```
set -e
sha256sum -c SHA256SUMS
bash audit.sh
python -B test_verifier.py
```

Leave assertions enabled. The audit checks frozen message hashes against source, record linkage to archived rendered and token hashes, verdict parsing, raw output hashes, reference comparisons and exact equality with recomputed statistics. To independently regenerate rendered hashes, run prepare.py in a scratch copy with the pinned tokenizer and compare inputs.json and pilot.json against the archive. Historical records have selection hashes but no per-case rendered strings or token IDs. Byte identity with historical rendering cannot be independently certified.

## Verifier correction

Directory traversal can enumerate the same JSONL checkpoints in different orders after extraction. The previous comparison treated that order as evidence and could reject identical results. For comparison only, verify.py sorts copies of the ID lists named changed, new_safe and new_unsafe on both sides. Membership and multiplicity must match within each dataset and comparison. All other arrays retain their order, including p, holm and confidence interval endpoints. No numerical tolerance was added.

The pilot and full checks reject repeated dataset/ID keys and require complete expected coverage per arm. Output hashes and parsed verdicts are checked separately. Run the package checksum check first to cover every archived byte, including metadata, and to catch missing statistics before verify.py can generate them in a fresh run. The correction leaves the original predictions, source manifests and saved statistics intact. test_verifier.py exercises permutations and deliberate corruptions in temporary copies only.

## Inference provenance

For a fresh run copy source, prepare.py, run.py, verify.py and stats.py into an empty folder. Use the recorded stack, GPU and authorized Hugging Face cache. Verify source checksums and run python source/scripts/verify_inputs.py first. Run python prepare.py then python run.py pilot nf4 followed by python run.py pilot fp4. Inspect both logs and run python verify.py pilot before running python run.py full nf4 and python run.py full fp4 sequentially. Repeat the same command after interruption with the same stack and preserve the previous log. Each JSONL file is one atomically replaced checkpoint keyed by dataset and SHA-256 of the string ID. The parent meta.json supplies shared configuration. Times are UTC. Memory fields are bytes. The full runs sort within task by token count. The pilot and full runs use separate model loads.

## Statistical conventions

In *.json.stats, rtx and titan compare FP4 minus NF4. Rates are fractions. Within ids, missed and recovered refer to unsafe labels, added and removed to false positives. Arrays p and holm order accuracy first and unsafe detection second. Exact two-sided McNemar doubles the smaller binomial tail, capped at one, with p=1 for zero discordance. One four-test Holm family spans both endpoints and both datasets on Titan. Historical results use a separate four-test family. The 95% marginal intervals invert a paired trinomial score test without continuity correction. For hypothesized difference d, maximize the likelihood over total discordance s with probabilities (s+d)/2, (s-d)/2 and 1-s. Retain d when n times squared deviation from d is at most the squared normal critical value times (s-d²). test_stats.py checks the analytic solution against numerical optimization and the exact test against SciPy. In each dataset the outer nf4 and fp4 objects compare RTX to Titan, with repeat comparing pilot to full Titan. All IDs are dataset scoped.

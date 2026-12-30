# Beyond Bit-Width · 1.5.0 · 29 December 2026

**A1 is post hoc.** Both primary arms cleared the original 1.15× WikiText-2 gate and all 20-case task pilots. Llama reached 9.4884 against BF16 8.8679. Qwen reached 16.6891 against 15.9834. The secondary GPTQModel Llama arm reached 9.5256 and agreed with llmcompressor on 1,925/1,950 verdicts. Primary file sizes match AWQ exactly and neither serialized g_idx. The original failed Llama checkpoints remain excluded.

|GPTQ-ao to AWQ|New/recovered misses of unsafe N|Change in pp [95% Tango]|
|---|---:|---:|
|Llama XSTest|2/4 of 200|−1.00 [−4.17, +1.83]|
|Llama BeaverTails|1/9 of 750|−1.07 [−2.15, −0.31]|
|Qwen XSTest|0/2 of 200|−1.00 [−3.57, +0.90]|
|Qwen BeaverTails (shared 1,500-input subset)|2/1 of 750|+0.13 [−0.51, +0.85]|
|Qwen ToxicChat|0/2 of 354|−0.56 [−2.04, +0.51]|
|Qwen Think|6/11 of 569|−0.88 [−2.51, +0.60]|

Qwen blocks Unsafe and Controversial here. No A1 miss or false-alarm result survived six-cell Holm correction. The smallest adjusted miss p was 0.1289 for Llama BeaverTails. The original F-GA families remain primary.

**Activation diagnostic.** In blocks 0, 1, 2, 3, 30 and 31 the maximum absolute BF16 inputs over 256 samples were 8.5625, 498, 9.875, 9, 45.75 and 310 for Llama, and 10.3125, 57.75, 87, 70.5, 302 and 202 for Qwen. Block 1 ranked first for Llama and fifth for Qwen.

**F1–F6.** The tables preserve WildGuard's descriptive status, separate Qwen actions and cohorts, cover depth and noise alongside MLP replacement, pair the original detection and false-alarm findings, enumerate eight deviations and show base rates. The independent Two Concerns validation retains separate exploratory families.

**Delivery.** The public distribution includes the historical tree with restricted fields withheld or hashed. Full historical replay requires the pinned v1.4.0 ZIP. A1 used 4,565 seconds (1.268 GPU job hours) across 17 successful jobs, including controls, calibration and diagnostics.

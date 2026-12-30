# Perplexity investigation · L-syn-gptq
The original 128-window PPL was 21.334606069023145 (2.4058 times the baseline). This exceeds the prespecified 1.15 investigation threshold. The median window NLL was 2.46927. An exploratory count found 3/128 windows with mean NLL above six. The complete frozen window record is retained.

A direct CPU unpack of 224 projection matrices against the source had median relative L2 error 0.123707, maximum 0.200329. Of 67 other tensors, 67 matched source values exactly. AWQ may rescale coupled tensors. Independent unpacking reproduced the stored BF16 expansion for every projection. Replacing the library modules with plain BF16 linear layers gave PPL 21.334606069023145, maximum absolute per-window NLL difference 0.0. No packing mismatch was observed. The precise reason for elevated language-modeling loss remains unresolved.

Keep this checkpoint flagged for sensitivity to calibration. The benchmark pilot gate remains mandatory. No retuning, inference of guard validity from PPL or substitution of a better-performing checkpoint.

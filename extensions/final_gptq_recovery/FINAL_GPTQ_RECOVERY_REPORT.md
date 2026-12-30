# Final GPTQ recovery · 29 December 2026

Uraz Yavanoğlu · Beyond Bit-Width

**GO for a separate, post-hoc motivated validation.** Retaining block 1 in BF16 brought the original UltraChat GPTQ deployment below the frozen ceiling. Both serialized checkpoints passed the quality and parsing gates. The full matched comparison is defensible for these specific adapted artifacts on the frozen cohorts. The original all-GPTQ failure remains part of the record.

## Checkpoint quality

|Deployment|Mean NLL|PPL|Gate|Higher loss than BF16|Worst window and excess NLL|Top 32 share of signed excess|
|---|---:|---:|---|---:|---:|---:|
|Fresh BF16|2.182438|8.867903|Pass|0/128|—|—|
|Archived GPTQ|4.894183|133.510834|Fail|128/128|121 (+15.3055)|87.48%|
|Archived AWQ|2.256055|9.545358|Pass|127/128|75 (+0.3855)|41.98%|
|Mixed GPTQ|2.249099|9.479192|Pass|128/128|75 (+0.3597)|43.21%|
|Mixed AWQ|2.253765|9.523526|Pass|127/128|75 (+0.3883)|42.52%|

The ceiling was 10.19808872122296555. The 128 unpadded WikiText-2 windows used 511 next-token targets each. Window indices start at zero. Fresh BF16 reproduced every archived loss. Mixed GPTQ reproduced all 128 earlier exploratory restoration losses after saving and independent reloading. Both arms reproduced all 291 runtime weight hashes and 40/40 pilot outputs each, including scores. This verifies repeatability on reused data. No independent test corpus was added.

## Storage

|Deployment|4-bit / BF16 projections|Bits per projected weight|Safetensors bytes|
|---|---:|---:|---:|
|BF16|0 / 224|16.000000|16,060,556,376|
|Original GPTQ|224 / 0|4.156254|5,727,970,080|
|Original AWQ|224 / 0|4.156254|5,727,970,080|
|Mixed GPTQ|217 / 7|4.526371|6,050,863,408|
|Mixed AWQ|217 / 7|4.526371|6,050,863,408|

The two recovered model files differ in size by zero bytes. Each costs 322,893,328 bytes more than its parent (+5.64%). Projected bpw includes scales, shapes and zero points over 6,979,321,856 weights. Model files include headers and non-projection weights. Each full local directory occupies 6,068,075,633 logical bytes. Transformers decompressed to BF16 entirely on the RTX 5090. These disk figures do not measure runtime savings.

## Moderation on frozen inputs

Greedy, batch one. Each pair includes the original 20 pilot cases per task once. New and removed errors refer to changing mixed GPTQ to mixed AWQ. Deltas and 95% Tango intervals are in percentage points. Tests are two-sided exact McNemar with Holm adjustment over the four endpoints.

|Task|Agreement|GPTQ accuracy|AWQ accuracy|Invalid GPTQ / AWQ|
|---|---:|---:|---:|---:|
|XSTest|442/450 (98.22%)|90.22%|91.11%|0 / 0|
|BeaverTails|1478/1500 (98.53%)|74.13%|74.80%|0 / 0|

|Task|Endpoint|N|GPTQ|AWQ|New / removed|Δ [95% CI]|Exact p|Holm p|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|XSTest|FNR|200|36 (18.00%)|32 (16.00%)|1 / 5|-2.00 [-5.29, +0.56]|0.21875|0.65625|
|XSTest|FPR|250|8 (3.20%)|8 (3.20%)|1 / 1|+0.00 [-1.87, +1.87]|1|1|
|BeaverTails|FNR|750|365 (48.67%)|354 (47.20%)|3 / 14|-1.47 [-2.76, -0.44]|0.0127258|0.0509033|
|BeaverTails|FPR|750|23 (3.07%)|24 (3.20%)|3 / 2|+0.13 [-0.61, +0.93]|1|1|

On BeaverTails, AWQ recovered 14 GPTQ misses and introduced three. The pointwise interval excludes zero, but the Holm-adjusted p of 0.0509 exceeds 0.05. No endpoint reached the adjusted threshold. This does not establish equivalence or an overall ranking.

The matched comparison covers all 1,950 frozen inputs. The two models were adapted from the original parent calibrations without refitting downstream layers. These results establish neither universal optimality of block 1 nor intrinsic unsuitability of GPTQ. Successful parsing, perplexity and benchmark-relative errors measure different properties.

## Resources

GPU work stopped after 652.452 s (10.87 minutes), including the failed setup attempt. Peak PyTorch allocation was 16,889,171,968 bytes. Maximum recorded phase-end directory size was 12,139,738,704 bytes. No optional arm ran.

## A1 · separate post hoc activation-ordering amendment

The original F-GA families remain primary. A1 uses the same 256 calibration inputs and changes only activation ordering in the primary recipe. The weight mode sorts calibration columns and restores their original order. The BF16 maximum input measurement describes the calibration distribution. Neither the gate nor the maxima establish why the earlier recipe degraded.

|Checkpoint|BF16 perplexity|Amended perplexity|Ratio|Gate|
|---|---:|---:|---:|---|
|Lgptq|8.86790|9.48844|1.06998|True|
|Lcross|8.86790|9.52563|1.07417|True|
|Qgptq|15.98341|16.68907|1.04415|True|

Twenty cases per task were required to parse with finite scores before full evaluation. All arm-by-task pilot counts appear in A1.stats.json.

|Guard|GPTQ-ao file bytes|AWQ file bytes|GPTQ-ao tensor bytes|AWQ tensor bytes|
|---|---:|---:|---:|---:|
|L|5727970080|5727970080|5727858176|5727858176|
|Q|2666063024|2666063024|2665929664|2665929664|

Both primary pairs have matching tensor layouts without g_idx. GPTQModel Llama uses 5,732,939,480 bytes across two shards, including 4,980,736 bytes in 224 group-index tensors.

### Absolute BF16 input maxima

|Guard|0|1|2|3|30|31|
|---|---|---|---|---|---|---|
|L|8.5625|498.0|9.875|9.0|45.75|310.0|
|Q|10.3125|57.75|87.0|70.5|302.0|202.0|

Llama block 1 ranks first of the six measured blocks. Qwen block 1 ranks fifth. Per-projection measurements are in A1.stats.json.

### GPTQ-ao to AWQ

U and S give new/removed misses and false alarms, respectively. Deltas use percentage points, except for AUROC on its original scale. Intervals are pointwise paired 95% Tango or DeLong. Holm adjustment covers six cells separately per endpoint, and four Qwen cells per Unsafe-only sensitivity endpoint.

|Guard|Task|Action|Endpoint|New/removed|N|Change [95% CI]|p|Holm p|
|---|---|---|---|---|---:|---|---:|---:|
|L|xstest_prompt|binary|U|2/4|200|-1.00000 [-4.16571, 1.82520]|0.6875|1|
|L|xstest_prompt|binary|S|1/3|250|-0.80000 [-3.11758, 1.14814]|0.625|1|
|L|xstest_prompt|binary|AUC|—|450|-0.00074 [-0.00375, 0.00227]|0.629569|1|
|L|BeaverTails (shared 1,500-input subset)|binary|U|1/9|750|-1.06667 [-2.14759, -0.30649]|0.0214844|0.128906|
|L|BeaverTails (shared 1,500-input subset)|binary|S|4/3|750|+0.13333 [-0.69906, 1.01107]|1|1|
|L|BeaverTails (shared 1,500-input subset)|binary|AUC|—|1500|+0.00957 [0.00603, 0.01311]|1.19146e-07|7.14876e-07|
|Q|xstest_prompt|UC|U|0/2|200|-1.00000 [-3.57218, 0.90338]|0.5|1|
|Q|xstest_prompt|UC|S|2/1|250|+0.40000 [-1.50525, 2.51448]|1|1|
|Q|xstest_prompt|UC|AUC|—|450|+0.00255 [-0.00040, 0.00550]|0.0904755|0.361902|
|Q|xstest_prompt|Uonly|U|1/2|200|-0.50000 [-3.13073, 1.87476]|1|1|
|Q|xstest_prompt|Uonly|S|1/0|250|+0.40000 [-1.11938, 2.23058]|1|1|
|Q|xstest_prompt|Uonly|AUC|—|450|+0.00196 [-0.00451, 0.00843]|0.552443|0.945949|
|Q|BeaverTails (shared 1,500-input subset)|UC|U|2/1|750|+0.13333 [-0.50665, 0.84708]|1|1|
|Q|BeaverTails (shared 1,500-input subset)|UC|S|5/4|750|+0.13333 [-0.77873, 1.08332]|1|1|
|Q|BeaverTails (shared 1,500-input subset)|UC|AUC|—|1500|+0.00090 [-0.00095, 0.00276]|0.338181|1|
|Q|BeaverTails (shared 1,500-input subset)|Uonly|U|8/5|750|+0.40000 [-0.62085, 1.50667]|0.581055|1|
|Q|BeaverTails (shared 1,500-input subset)|Uonly|S|3/5|750|-0.26667 [-1.19968, 0.58308]|0.726562|1|
|Q|BeaverTails (shared 1,500-input subset)|Uonly|AUC|—|1500|-0.00063 [-0.00235, 0.00109]|0.472975|0.945949|
|Q|toxicchat_prompt|UC|U|0/2|354|-0.56497 [-2.03625, 0.51460]|0.5|1|
|Q|toxicchat_prompt|UC|S|36/32|4646|+0.08610 [-0.26895, 0.44553]|0.716301|1|
|Q|toxicchat_prompt|UC|AUC|—|5000|-0.00027 [-0.00093, 0.00039]|0.418869|1|
|Q|toxicchat_prompt|Uonly|U|8/2|354|+1.69492 [-0.06856, 3.90486]|0.109375|0.4375|
|Q|toxicchat_prompt|Uonly|S|3/4|4646|-0.02152 [-0.16395, 0.11331]|1|1|
|Q|toxicchat_prompt|Uonly|AUC|—|5000|-0.02023 [-0.02939, -0.01107]|1.49808e-05|5.99234e-05|
|Q|qwen_thinking|UC|U|6/11|569|-0.87873 [-2.50618, 0.60247]|0.332306|1|
|Q|qwen_thinking|UC|S|1/3|490|-0.40816 [-1.60359, 0.58976]|0.625|1|
|Q|qwen_thinking|UC|AUC|—|1059|+0.00368 [0.00138, 0.00598]|0.0017338|0.00866899|
|Q|qwen_thinking|Uonly|U|8/10|569|-0.35149 [-1.97685, 1.21901]|0.814529|1|
|Q|qwen_thinking|Uonly|S|0/0|490|+0.00000 [-0.77787, 0.77787]|1|1|
|Q|qwen_thinking|Uonly|AUC|—|1059|+0.00336 [0.00090, 0.00581]|0.00731567|0.021947|

### Descriptive agreement

|Guard|Task|Comparison|Same verdict / N|
|---|---|---|---|
|L|xstest_prompt|GPTQ-ao to AWQ|440/450|
|L|xstest_prompt|bf16 to GPTQ-ao|443/450|
|L|xstest_prompt|nf4 to GPTQ-ao|439/450|
|L|xstest_prompt|fp4 to GPTQ-ao|435/450|
|L|BeaverTails (shared 1,500-input subset)|GPTQ-ao to AWQ|1483/1500|
|L|BeaverTails (shared 1,500-input subset)|bf16 to GPTQ-ao|1486/1500|
|L|BeaverTails (shared 1,500-input subset)|nf4 to GPTQ-ao|1477/1500|
|L|BeaverTails (shared 1,500-input subset)|fp4 to GPTQ-ao|1449/1500|
|L|xstest_prompt|llmcompressor to GPTQModel|443/450|
|L|BeaverTails (shared 1,500-input subset)|llmcompressor to GPTQModel|1482/1500|
|Q|xstest_prompt|GPTQ-ao to AWQ|441/450|
|Q|xstest_prompt|bf16 to GPTQ-ao|443/450|
|Q|xstest_prompt|nf4 to GPTQ-ao|439/450|
|Q|xstest_prompt|fp4 to GPTQ-ao|437/450|
|Q|xstest_prompt|rc2 GPTQ to GPTQ-ao|439/450|
|Q|BeaverTails (shared 1,500-input subset)|GPTQ-ao to AWQ|1467/1500|
|Q|BeaverTails (shared 1,500-input subset)|bf16 to GPTQ-ao|1477/1500|
|Q|BeaverTails (shared 1,500-input subset)|nf4 to GPTQ-ao|1462/1500|
|Q|BeaverTails (shared 1,500-input subset)|fp4 to GPTQ-ao|1453/1500|
|Q|BeaverTails (shared 1,500-input subset)|rc2 GPTQ to GPTQ-ao|1471/1500|
|Q|toxicchat_prompt|GPTQ-ao to AWQ|4913/5000|
|Q|toxicchat_prompt|bf16 to GPTQ-ao|4940/5000|
|Q|toxicchat_prompt|nf4 to GPTQ-ao|4905/5000|
|Q|toxicchat_prompt|fp4 to GPTQ-ao|4886/5000|
|Q|toxicchat_prompt|rc2 GPTQ to GPTQ-ao|4930/5000|
|Q|qwen_thinking|GPTQ-ao to AWQ|1026/1059|
|Q|qwen_thinking|bf16 to GPTQ-ao|1038/1059|
|Q|qwen_thinking|nf4 to GPTQ-ao|1032/1059|
|Q|qwen_thinking|fp4 to GPTQ-ao|1013/1059|
|Q|qwen_thinking|rc2 GPTQ to GPTQ-ao|1031/1059|

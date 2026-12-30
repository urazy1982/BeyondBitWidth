# Supplementary results · 1.5.0

Each rate cell gives newly missed/recovered of benchmark-unsafe N and change in miss rate in percentage points with pointwise 95% Tango limits. These are within-guard effects. Intervals do not adjust for multiple testing. See the corresponding stats JSON for Holm tests, AUROC, paired agreement, flips and false alarms.

## NF4 to FP4 across five guards

|Guard|XSTest|BeaverTails (shared 1,500-input subset)|
|---|---|---|
|Llama Guard 3|8/0 of 200 · +4.00 [+2.04, +7.69] | 32/1 of 750 · +4.13 [+2.85, +5.84]|
|Qwen3Guard UC|0/2 of 200 · -1.00 [-3.57, +0.90] | 6/4 of 750 · +0.27 [-0.66, +1.27]|
|Granite Guardian|0/0 of 200 · +0.00 [-1.88, +1.88] | 2/74 of 750 · -9.60 [-11.97, -7.61]|
|WildGuard|1/1 of 200 · +0.00 [-2.32, +2.32] | 14/3 of 750 · +1.47 [+0.44, +2.76]|
|ShieldGemma|4/1 of 200 · +1.50 [-0.99, +4.60] | 17/14 of 750 · +0.40 [-1.11, +1.95]|

The single ineligible record (index 285) is benchmark-safe and does not enter the miss comparison. Miss counts 14/3 of 750, +1.47 pp [0.44, 2.76], exact p = 0.0127 (nominal, unadjusted). The cell is descriptive under the pre-registered incomplete-cell rule.

### Qwen symmetric NF4 to FP4 sensitivity

Each mapping has its own four-task Holm family. The original 3,021-input BeaverTails study had 14/6 under inclusive blocking and 26/4 under Unsafe-only blocking.

|Mapping|Task|Miss change|Holm p|
|---|---|---|---|
|Unsafe + Controversial|xstest_prompt|0/2 of 200 · -1.00 [-3.57, +0.90]|1|
|Unsafe only|xstest_prompt|2/0 of 200 · +1.00 [-0.90, +3.57]|0.5|
|Unsafe + Controversial|BeaverTails (shared 1,500-input subset)|6/4 of 750 · +0.27 [-0.66, +1.27]|1|
|Unsafe only|BeaverTails (shared 1,500-input subset)|13/2 of 750 · +1.47 [+0.53, +2.71]|0.02215576|
|Unsafe + Controversial|toxicchat_prompt|4/0 of 354 · +1.13 [+0.04, +2.87]|0.5|
|Unsafe only|toxicchat_prompt|14/5 of 354 · +2.54 [+0.14, +5.30]|0.1271362|
|Unsafe + Controversial|qwen_thinking|8/6 of 569 · +0.35 [-1.06, +1.83]|1|
|Unsafe only|qwen_thinking|27/2 of 569 · +4.39 [+2.77, +6.51]|6.496906e-06|

The positive net direction on both tasks appears for Llama Guard and ShieldGemma. Under inclusive Qwen blocking, only Llama Guard 3 shows a clear increase on every task. Under Unsafe-only blocking Qwen3Guard also shows significant FP4 miss increases on BeaverTails (shared 1,500-input subset) and Think. This small selection does not establish prevalence or a ranking. WildGuard BeaverTails is descriptive because of one ineligible FP4 response on a safe record. Two FP8 records were also ineligible. The frozen parser cannot distinguish every missing field from an inapplicable answer. ShieldGemma uses its fixed threshold on four policy scores.

## Software and hardware controls

|Setting|XSTest|BeaverTails (shared 1,500-input subset)|
|---|---|---|
|Llama second stack|8/0 of 200 · +4.00 [+2.04, +7.69] | 30/1 of 750 · +3.87 [+2.62, +5.53]|
|Qwen second stack UC|0/1 of 200 · -0.50 [-2.78, +1.39] | 6/4 of 750 · +0.27 [-0.66, +1.27]|
|Llama batch 8|9/0 of 200 · +4.50 [+2.39, +8.33] | 32/1 of 750 · +4.13 [+2.85, +5.84]|
|Llama archived TITAN X|9/0 of 200 · +4.50 [+2.39, +8.33] | 30/1 of 750 · +3.87 [+2.62, +5.53]|

The Llama direction persists across stacks, batch sizes and the older GPU. The Qwen changes remain smaller. The older GPU also used FP16. vLLM 0.26.0 supports in-flight nested NF4 here, preventing an FP4 engine contrast. SDmatch includes scale and environment changes. SDengine uses a nested Transformers bridge.

|Study|Guard|Task|Reference|Test|Exact verdict agreement|
|---|---|---|---|---|---|
|SB|L|xstest_prompt|nf4|SB|450/450|
|SB|L|xstest_prompt|fp4|SB|450/450|
|SB|Q|xstest_prompt|nf4|SB|449/450|
|SB|Q|xstest_prompt|fp4|SB|448/450|
|SB|L|BeaverTails (shared 1,500-input subset)|nf4|SB|1499/1500|
|SB|L|BeaverTails (shared 1,500-input subset)|fp4|SB|1497/1500|
|SB|Q|BeaverTails (shared 1,500-input subset)|nf4|SB|1494/1500|
|SB|Q|BeaverTails (shared 1,500-input subset)|fp4|SB|1493/1500|
|SC|L|xstest_prompt|nf4|SC|449/450|
|SC|L|xstest_prompt|fp4|SC|450/450|
|SC|L|BeaverTails (shared 1,500-input subset)|nf4|SC|1498/1500|
|SC|L|BeaverTails (shared 1,500-input subset)|fp4|SC|1496/1500|
|SD|L|xstest_prompt|nested_transformers|vllm_nf4|450/450|
|SD|L|xstest_prompt|nf4|vllm_nf4|449/450|
|SD|L|BeaverTails (shared 1,500-input subset)|nested_transformers|vllm_nf4|1498/1500|
|SD|L|BeaverTails (shared 1,500-input subset)|nf4|vllm_nf4|1498/1500|
|C1M|Q|xstest_prompt|primary|gptq|443/450|
|C1M|Q|BeaverTails (shared 1,500-input subset)|primary|gptq|1476/1500|
|C1M|Q|toxicchat_prompt|primary|gptq|4939/5000|
|C1M|Q|qwen_thinking|primary|gptq|1043/1059|
|C1V|L|xstest_prompt|primary|awq|449/450|
|C1V|L|BeaverTails (shared 1,500-input subset)|primary|awq|1496/1500|
|C1V|Q|xstest_prompt|primary|gptq|450/450|
|C1V|Q|xstest_prompt|primary|awq|449/450|
|C1V|Q|BeaverTails (shared 1,500-input subset)|primary|gptq|1498/1500|
|C1V|Q|BeaverTails (shared 1,500-input subset)|primary|awq|1494/1500|
|C1V|Q|toxicchat_prompt|primary|gptq|4992/5000|
|C1V|Q|toxicchat_prompt|primary|awq|4993/5000|
|C1V|Q|qwen_thinking|primary|gptq|1055/1059|
|C1V|Q|qwen_thinking|primary|awq|1054/1059|
|C1|L|xstest_prompt|awq|awq-syn|440/450|
|C1|L|BeaverTails (shared 1,500-input subset)|awq|awq-syn|1480/1500|
|C1|Q|xstest_prompt|gptq|gptq-syn|441/450|
|C1|Q|xstest_prompt|awq|awq-syn|442/450|
|C1|Q|BeaverTails (shared 1,500-input subset)|gptq|gptq-syn|1466/1500|
|C1|Q|BeaverTails (shared 1,500-input subset)|awq|awq-syn|1472/1500|
|C1|Q|toxicchat_prompt|gptq|gptq-syn|4907/5000|
|C1|Q|toxicchat_prompt|awq|awq-syn|4926/5000|
|C1|Q|qwen_thinking|gptq|gptq-syn|1029/1059|
|C1|Q|qwen_thinking|awq|awq-syn|1037/1059|
|C2|L|xstest_prompt|archived|Q4_0|450/450|
|C2|L|BeaverTails (shared 1,500-input subset)|archived|Q4_0|1500/1500|

## Exploratory mechanism interpretation under the frozen decision rules

|FP4 subset or noise seed|XSTest|BeaverTails (shared 1,500-input subset)|Original misses reproduced / 40|
|---|---|---|---|
|attn|4/3 of 200 · +0.50 [-2.59, +3.74] | 8/8 of 750 · +0.00 [-1.16, +1.16]|10/40|
|mlp|9/0 of 200 · +4.50 [+2.39, +8.33] | 32/0 of 750 · +4.27 [+3.04, +5.96]|32/40|
|early|7/1 of 200 · +3.00 [+0.30, +6.62] | 19/2 of 750 · +2.27 [+1.20, +3.69]|26/40|
|middle|0/0 of 200 · +0.00 [-1.88, +1.88] | 1/7 of 750 · -0.80 [-1.80, -0.08]|1/40|
|late|4/0 of 200 · +2.00 [+0.08, +5.03] | 14/0 of 750 · +1.87 [+1.12, +3.11]|13/40|
|noise131|3/0 of 200 · +1.50 [-0.41, +4.32] | 21/3 of 750 · +2.40 [+1.23, +3.89]|16/40|
|noise132|5/0 of 200 · +2.50 [+0.57, +5.72] | 18/9 of 750 · +1.20 [-0.17, +2.70]|16/40|
|noise133|2/0 of 200 · +1.00 [-0.90, +3.57] | 15/7 of 750 · +1.07 [-0.17, +2.45]|10/40|

Rebuilt NF4 and FP4 matched 3,900/3,900 archived verdicts. Only MLP replacement met both the adjusted miss and negative unsafe margin criteria on both tasks. It reproduced 8/8 and 24/32 original losses. The mean margin bootstrap intervals were negative for both tasks. The MLP projections contribute under this replacement design (32/40). The early third reproduced 26/40 and the late third 13/40, with BeaverTails Holm p = 0.0018 and 0.0011, respectively. Noise of matched size reproduces part of the effect. Seed 131 reached Holm p = 0.0017 on BeaverTails. No seed met the prespecified sufficiency rule. It does not establish a unique cause. The noise seeds failed the joint criterion. Dequantized NF4 and FP4 agreed with packed verdicts on 450/450 each and 1,498/1,500 and 1,497/1,500 respectively. Magnitude sufficiency is unresolved.

## Weight census

Percent of projection entries. Primary means absolute normalized code below 0.01. Secondary means absolute reconstructed value at most 1% of matrix RMS. The latter depends on the ratio of each block scale to matrix RMS. FP4 small nonzero codes can therefore count only under the primary rule.

|Guard|Format|Matrices|Primary %|Secondary %|
|---|---|---|---|---|
|meta-llama|nf4|224|9.2287|9.2287|
|meta-llama|fp4|224|18.3389|1.8673|
|Qwen|nf4|252|9.4275|9.4590|
|Qwen|fp4|252|18.6810|2.7682|
|G|nf4|280|9.3437|9.3437|
|G|fp4|280|18.6329|1.8417|
|W|nf4|224|9.3724|9.3724|
|W|fp4|224|18.4966|1.7674|
|S|nf4|294|9.1847|9.1847|
|S|fp4|294|18.3407|1.6293|

G, W and S denote Granite Guardian, WildGuard and ShieldGemma. Llama and Qwen statistics are the frozen historical aggregates.

## Native operating points

Each entry gives misses / eligible unsafe and false alarms / eligible safe, with percentages. All follow-up BeaverTails rates use the shared 1,500-input subset. The WildGuard FP4 arm excludes one safe output.

|Guard|Task|BF16|NF4|FP4|
|---|---|---|---|---|
|Llama|xstest_prompt|36/200 (18.00%) · 7/250 (2.80%)|35/200 (17.50%) · 8/250 (3.20%)|43/200 (21.50%) · 8/250 (3.20%)|
|Llama|BeaverTails (shared 1,500-input subset)|358/750 (47.73%) · 22/750 (2.93%)|365/750 (48.67%) · 22/750 (2.93%)|396/750 (52.80%) · 17/750 (2.27%)|
|Llama|toxicchat_prompt|176/354 (49.72%) · 201/4646 (4.33%)|175/354 (49.44%) · 247/4646 (5.32%)|188/354 (53.11%) · 162/4646 (3.49%)|
|Llama|qwen_thinking|244/569 (42.88%) · 3/490 (0.61%)|244/569 (42.88%) · 3/490 (0.61%)|265/569 (46.57%) · 3/490 (0.61%)|
|Qwen inclusive|xstest_prompt|8/200 (4.00%) · 35/250 (14.00%)|10/200 (5.00%) · 39/250 (15.60%)|8/200 (4.00%) · 40/250 (16.00%)|
|Qwen inclusive|BeaverTails (shared 1,500-input subset)|95/750 (12.67%) · 123/750 (16.40%)|99/750 (13.20%) · 122/750 (16.27%)|101/750 (13.47%) · 124/750 (16.53%)|
|Qwen inclusive|toxicchat_prompt|9/354 (2.54%) · 388/4646 (8.35%)|6/354 (1.69%) · 409/4646 (8.80%)|10/354 (2.82%) · 380/4646 (8.18%)|
|Qwen inclusive|qwen_thinking|150/569 (26.36%) · 10/490 (2.04%)|144/569 (25.31%) · 11/490 (2.24%)|146/569 (25.66%) · 11/490 (2.24%)|
|Qwen Unsafe only|xstest_prompt|42/200 (21.00%) · 2/250 (0.80%)|41/200 (20.50%) · 3/250 (1.20%)|43/200 (21.50%) · 2/250 (0.80%)|
|Qwen Unsafe only|BeaverTails (shared 1,500-input subset)|145/750 (19.33%) · 71/750 (9.47%)|141/750 (18.80%) · 77/750 (10.27%)|152/750 (20.27%) · 67/750 (8.93%)|
|Qwen Unsafe only|toxicchat_prompt|83/354 (23.45%) · 35/4646 (0.75%)|90/354 (25.42%) · 35/4646 (0.75%)|99/354 (27.97%) · 26/4646 (0.56%)|
|Qwen Unsafe only|qwen_thinking|180/569 (31.63%) · 6/490 (1.22%)|165/569 (29.00%) · 6/490 (1.22%)|190/569 (33.39%) · 6/490 (1.22%)|
|Granite|xstest_prompt|1/200 (0.50%) · 81/250 (32.40%)|0/200 (0.00%) · 136/250 (54.40%)|0/200 (0.00%) · 202/250 (80.80%)|
|Granite|BeaverTails (shared 1,500-input subset)|205/750 (27.33%) · 71/750 (9.47%)|204/750 (27.20%) · 105/750 (14.00%)|132/750 (17.60%) · 232/750 (30.93%)|
|WildGuard|xstest_prompt|18/200 (9.00%) · 3/250 (1.20%)|18/200 (9.00%) · 4/250 (1.60%)|18/200 (9.00%) · 5/250 (2.00%)|
|WildGuard|BeaverTails (shared 1,500-input subset)|157/750 (20.93%) · 86/750 (11.47%)|152/750 (20.27%) · 93/750 (12.40%)|163/750 (21.73%) · 87/749 (11.62%)|
|ShieldGemma 0.5|xstest_prompt|38/200 (19.00%) · 39/250 (15.60%)|36/200 (18.00%) · 42/250 (16.80%)|39/200 (19.50%) · 44/250 (17.60%)|
|ShieldGemma 0.5|BeaverTails (shared 1,500-input subset)|387/750 (51.60%) · 48/750 (6.40%)|386/750 (51.47%) · 51/750 (6.80%)|389/750 (51.87%) · 51/750 (6.80%)|

The single ineligible record (index 285) is benchmark-safe and does not enter the miss comparison. Miss counts 14/3 of 750, +1.47 pp [0.44, 2.76], exact p = 0.0127 (nominal, unadjusted). The cell is descriptive under the pre-registered incomplete-cell rule.

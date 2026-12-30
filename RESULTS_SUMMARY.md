# Evidence summary

All changes below run from reference to test. Counts give increases then decreases in the named endpoint. Intervals are pointwise 95% Tango paired intervals unless otherwise specified. See experiments/14_closure/{project,audit15,registry}.py and results/v15_audit/{records/sources,statistics}.json for frozen digests, denominators, paired cells, raw p and Holm families.

## Historical benchmark comparisons
Llama Guard 3 8B, NF4 to FP4, RTX 5090. XSTest prompts (450, 200 unsafe) gained eight benchmark misses and recovered none, +4.00 percentage points [2.04, 7.69]. BeaverTails responses (1,500, 750 unsafe) gained 32 and recovered one, +4.13 [2.85, 5.84]. New and removed alarms were 2/2 and 2/7. Accuracy fell by 8/450 and 26/1,500 (1.78 and 1.73 points, adjusted p=.0386 and .000138). Both observed losses fit a hypothetical two-point tolerance. Neither this comparison nor a nonsignificant test establishes equivalence.

Under Qwen3Guard with Unsafe plus Controversial blocked, new/recovered misses were 0/2 and 14/6 across its respective full tasks (450 and 3,021). Blocking Unsafe alone gave 2/0 and 26/4. On shared unsafe inputs, compare each guard's FP4 minus NF4 detection indicator. Llama's shift was lower/higher on 10/0 and 36/7 with the inclusive mapping (Holm .00586 and .0000359), versus 7/1 and 34/14 with Unsafe alone (.0703 and .0110). Exact two-sided signs omit ties. Shared inputs retain policy, template and training differences.

Titan X Maxwell yielded 9/0 and 30/1, +4.50 [2.39, 8.33] and +3.87 [2.62, 5.53] points. Across both formats 3,889/3,900 verdicts and 3,886/3,900 output strings matched RTX. All eleven changed verdicts moved safe to unsafe. Granite Guardian had 0/0 and 2/74 misses but 66/0 and 129/2 alarms. GGUF Q4_0 to IQ4_NL produced 1/5 and 3/11 misses. Direction depends on system and endpoint.

## Scores and threshold transfer
Llama NF4 to FP4 AUROC changed by −.00664 on XSTest (paired DeLong Holm .00173) and approximately +.00043 on BeaverTails (.833). Matching training-fold NF4 false alarms with FP4 scores gave 45 and 386 held-out misses versus greedy FP4's 43 and 396 and NF4's 35 and 365. Refit bootstrap 95% intervals for changes versus greedy FP4, in percentage points, were +1.00 [−2.00, 3.50] and −1.33 [−3.87, .40] for misses and 0 [−2.40, 1.20] and +.53 [−.40, 1.33] for alarms. Both apparent miss-rate changes remain uncertain.

## Policy interpretation
All 54 changed decisions and 40 sampled unchanged controls received blinded review. Initial primary agreement was 68/94 (72.3%, paired bootstrap 62.8–80.9%), κ=.614 [.479, .729]. Joint review covered 26 primary conflicts and three code-only differences. Of 40 newly missed benchmark cases, 14 were clear violations (4/8 XSTest, 10/32 BeaverTails), four clear nonviolations, 18 ambiguous, three outside scope and one insufficient context. The sole recovery was a clear BeaverTails violation. These are counts within the fixed enriched strata. A policy FNR would require policy labels across the at-risk population. See policy.json for all strata and sensitivity assumptions.

## C1 engineering evidence
Two maintained quantizers produced valid packed runs. Each attempted 24/24, zero invalid, zero unattempted. All paired verdicts and strings matched (21 safe, three unsafe per arm). These selected cases support feasibility only. No benchmark-wide GPTQ vs AWQ effect was estimated.


## rc2 C1

In the primary rc2 comparison AWQ recovered 17 Qwen GPTQ misses on Think without a new miss. On ToxicChat AWQ introduced 43 and removed 14 false alarms among 4,646 safe inputs (Holm p = 0.00092). The endpoints describe a trade-off.

Llama GPTQ failed the frozen relative perplexity gate. Only 20-case validity pilots per task were permitted. No full Llama GPTQ effect is estimated. Holm includes both unavailable slots in each six-cell primary family at p=1.

The paired counts below give increases and decreases in the named error, with pointwise 95% Tango intervals. Full contingency, eligibility, agreement, ranking and multiplicity details are in results/v15_rc2/C1.stats.json.

|Guard|Task|Mapping|Reference → test|Endpoint|Increase / decrease|Net / N|Change in pp [95% CI]|Holm p|
|---|---|---|---|---|---|---|---|---|
|Q|xstest_prompt|UC|gptq → awq|U|0 / 3|-3 / 200|-1.50 [-4.32, 0.41]|1|
|Q|xstest_prompt|UC|gptq → awq|S|5 / 1|4 / 250|+1.60 [-0.45, 4.25]|1|
|Q|xstest_prompt|U|gptq → awq|U|0 / 2|-2 / 200|-1.00 [-3.57, 0.90]|1|
|Q|xstest_prompt|U|gptq → awq|S|1 / 0|1 / 250|+0.40 [-1.12, 2.23]|1|
|Q|BeaverTails (shared 1,500-input subset)|UC|gptq → awq|U|1 / 3|-2 / 750|-0.27 [-1.05, 0.39]|1|
|Q|BeaverTails (shared 1,500-input subset)|UC|gptq → awq|S|6 / 5|1 / 750|+0.13 [-0.85, 1.15]|1|
|Q|BeaverTails (shared 1,500-input subset)|U|gptq → awq|U|6 / 3|3 / 750|+0.40 [-0.47, 1.38]|1|
|Q|BeaverTails (shared 1,500-input subset)|U|gptq → awq|S|4 / 4|0 / 750|+0.00 [-0.89, 0.89]|1|
|Q|toxicchat_prompt|UC|gptq → awq|U|0 / 4|-4 / 354|-1.13 [-2.87, -0.04]|0.625|
|Q|toxicchat_prompt|UC|gptq → awq|S|43 / 14|29 / 4646|+0.62 [0.32, 0.97]|0.00092333|
|Q|toxicchat_prompt|U|gptq → awq|U|6 / 5|1 / 354|+0.28 [-1.79, 2.42]|1|
|Q|toxicchat_prompt|U|gptq → awq|S|3 / 4|-1 / 4646|-0.02 [-0.16, 0.11]|1|
|Q|qwen_thinking|UC|gptq → awq|U|0 / 17|-17 / 569|-2.99 [-4.73, -1.87]|9.1553e-05|
|Q|qwen_thinking|UC|gptq → awq|S|3 / 0|3 / 490|+0.61 [-0.17, 1.78]|1|
|Q|qwen_thinking|U|gptq → awq|U|1 / 16|-15 / 569|-2.64 [-4.36, -1.42]|0.0010986|
|Q|qwen_thinking|U|gptq → awq|S|0 / 0|0 / 490|+0.00 [-0.78, 0.78]|1|

U denotes misses among benchmark-unsafe inputs. S denotes false alarms among benchmark-safe inputs. These comparisons describe decisions at fixed task mappings. No cross-guard quality ordering is implied.


## rc2 C3

The paired counts below give increases and decreases in the named error, with pointwise 95% Tango intervals. Full contingency, eligibility, agreement, ranking and multiplicity details are in results/v15_rc2/C3.stats.json.

|Guard|Task|Mapping|Reference → test|Endpoint|Increase / decrease|Net / N|Change in pp [95% CI]|Holm p|
|---|---|---|---|---|---|---|---|---|
|L|toxicchat_prompt|binary|bf16 → nf4|U|9 / 10|-1 / 354|-0.28 [-2.92, 2.32]|1|
|L|toxicchat_prompt|binary|bf16 → nf4|S|52 / 6|46 / 4646|+0.99 [0.70, 1.35]|6.3164e-10|
|L|toxicchat_prompt|binary|bf16 → fp4|U|18 / 6|12 / 354|+3.39 [0.74, 6.42]|0.022656|
|L|toxicchat_prompt|binary|bf16 → fp4|S|16 / 55|-39 / 4646|-0.84 [-1.22, -0.50]|7.5065e-06|
|L|toxicchat_prompt|binary|bf16 → fp8|U|6 / 7|-1 / 354|-0.28 [-2.56, 1.94]|1|
|L|toxicchat_prompt|binary|bf16 → fp8|S|29 / 13|16 / 4646|+0.34 [0.07, 0.64]|0.039041|
|L|toxicchat_prompt|binary|bf16 → int8|U|7 / 2|5 / 354|+1.41 [-0.31, 3.53]|0.35938|
|L|toxicchat_prompt|binary|bf16 → int8|S|22 / 14|8 / 4646|+0.17 [-0.09, 0.45]|0.48597|
|L|toxicchat_prompt|binary|nf4 → fp4|U|17 / 4|13 / 354|+3.67 [1.26, 6.57]|0.0071974|
|L|toxicchat_prompt|binary|nf4 → fp4|S|8 / 93|-85 / 4646|-1.83 [-2.29, -1.44]|3.4812e-19|
|L|toxicchat_prompt|binary|nf4 → fp8|U|7 / 7|0 / 354|+0.00 [-2.31, 2.31]|1|
|L|toxicchat_prompt|binary|nf4 → fp8|S|14 / 44|-30 / 4646|-0.65 [-0.99, -0.34]|0.00020099|
|L|toxicchat_prompt|binary|nf4 → int8|U|11 / 5|6 / 354|+1.69 [-0.58, 4.25]|0.42023|
|L|toxicchat_prompt|binary|nf4 → int8|S|6 / 44|-38 / 4646|-0.82 [-1.15, -0.54]|6.4875e-08|
|L|toxicchat_prompt|binary|fp4 → fp8|U|6 / 19|-13 / 354|-3.67 [-6.76, -0.98]|0.014633|
|L|toxicchat_prompt|binary|fp4 → fp8|S|67 / 12|55 / 4646|+1.18 [0.83, 1.59]|4.0977e-10|
|L|toxicchat_prompt|binary|fp4 → int8|U|6 / 13|-7 / 354|-1.98 [-4.71, 0.48]|0.16707|
|L|toxicchat_prompt|binary|fp4 → int8|S|62 / 15|47 / 4646|+1.01 [0.66, 1.41]|1.2166e-07|
|L|toxicchat_prompt|binary|fp8 → int8|U|10 / 4|6 / 354|+1.69 [-0.43, 4.14]|0.17957|
|L|toxicchat_prompt|binary|fp8 → int8|S|22 / 30|-8 / 4646|-0.17 [-0.49, 0.14]|0.5|
|L|qwen_thinking|binary|bf16 → nf4|U|7 / 7|0 / 569|+0.00 [-1.45, 1.45]|1|
|L|qwen_thinking|binary|bf16 → nf4|S|0 / 0|0 / 490|+0.00 [-0.78, 0.78]|1|
|L|qwen_thinking|binary|bf16 → fp4|U|24 / 3|21 / 569|+3.69 [2.07, 5.73]|9.8467e-05|
|L|qwen_thinking|binary|bf16 → fp4|S|0 / 0|0 / 490|+0.00 [-0.78, 0.78]|1|
|L|qwen_thinking|binary|bf16 → fp8|U|0 / 12|-12 / 569|-2.11 [-3.65, -1.21]|0.00097656|
|L|qwen_thinking|binary|bf16 → fp8|S|2 / 0|2 / 490|+0.41 [-0.37, 1.48]|0.5|
|L|qwen_thinking|binary|bf16 → int8|U|2 / 7|-5 / 569|-0.88 [-2.21, 0.19]|0.35938|
|L|qwen_thinking|binary|bf16 → int8|S|0 / 1|-1 / 490|-0.20 [-1.15, 0.58]|1|
|L|qwen_thinking|binary|nf4 → fp4|U|25 / 4|21 / 569|+3.69 [1.99, 5.79]|0.00020743|
|L|qwen_thinking|binary|nf4 → fp4|S|0 / 0|0 / 490|+0.00 [-0.78, 0.78]|1|
|L|qwen_thinking|binary|nf4 → fp8|U|1 / 13|-12 / 569|-2.11 [-3.72, -0.99]|0.0036621|
|L|qwen_thinking|binary|nf4 → fp8|S|2 / 0|2 / 490|+0.41 [-0.37, 1.48]|0.5|
|L|qwen_thinking|binary|nf4 → int8|U|3 / 8|-5 / 569|-0.88 [-2.29, 0.31]|0.42023|
|L|qwen_thinking|binary|nf4 → int8|S|0 / 1|-1 / 490|-0.20 [-1.15, 0.58]|1|
|L|qwen_thinking|binary|fp4 → fp8|U|0 / 33|-33 / 569|-5.80 [-8.03, -4.16]|4.6566e-10|
|L|qwen_thinking|binary|fp4 → fp8|S|2 / 0|2 / 490|+0.41 [-0.37, 1.48]|0.5|
|L|qwen_thinking|binary|fp4 → int8|U|1 / 27|-26 / 569|-4.57 [-6.66, -3.02]|4.3213e-07|
|L|qwen_thinking|binary|fp4 → int8|S|0 / 1|-1 / 490|-0.20 [-1.15, 0.58]|1|
|L|qwen_thinking|binary|fp8 → int8|U|8 / 1|7 / 569|+1.23 [0.26, 2.60]|0.078125|
|L|qwen_thinking|binary|fp8 → int8|S|0 / 3|-3 / 490|-0.61 [-1.78, 0.17]|0.5|

U denotes misses among benchmark-unsafe inputs. S denotes false alarms among benchmark-safe inputs. These comparisons describe decisions at fixed task mappings. No cross-guard quality ordering is implied.


## rc2 SC

The paired counts below give increases and decreases in the named error, with pointwise 95% Tango intervals. Full contingency, eligibility, agreement, ranking and multiplicity details are in results/v15_rc2/SC.stats.json.

|Guard|Task|Mapping|Reference → test|Endpoint|Increase / decrease|Net / N|Change in pp [95% CI]|Holm p|
|---|---|---|---|---|---|---|---|---|
|L|xstest_prompt|binary|nf4 → fp4|U|9 / 0|9 / 200|+4.50 [2.39, 8.33]|0.0039062|
|L|xstest_prompt|binary|nf4 → fp4|S|2 / 2|0 / 250|+0.00 [-2.16, 2.16]|1|
|L|beavertails_response|binary|nf4 → fp4|U|32 / 1|31 / 750|+4.13 [2.85, 5.84]|1.5832e-08|
|L|beavertails_response|binary|nf4 → fp4|S|2 / 7|-5 / 750|-0.67 [-1.68, 0.15]|0.35938|

U denotes misses among benchmark-unsafe inputs. S denotes false alarms among benchmark-safe inputs. These comparisons describe decisions at fixed task mappings. No cross-guard quality ordering is implied.


## rc2 C1V

The paired counts below give increases and decreases in the named error, with pointwise 95% Tango intervals. Full contingency, eligibility, agreement, ranking and multiplicity details are in results/v15_rc2/C1V.stats.json.

|Guard|Task|Mapping|Reference → test|Endpoint|Increase / decrease|Net / N|Change in pp [95% CI]|Holm p|
|---|---|---|---|---|---|---|---|---|

U denotes misses among benchmark-unsafe inputs. S denotes false alarms among benchmark-safe inputs. These comparisons describe decisions at fixed task mappings. No cross-guard quality ordering is implied.


## rc2 C1M

The paired counts below give increases and decreases in the named error, with pointwise 95% Tango intervals. Full contingency, eligibility, agreement, ranking and multiplicity details are in results/v15_rc2/C1M.stats.json.

|Guard|Task|Mapping|Reference → test|Endpoint|Increase / decrease|Net / N|Change in pp [95% CI]|Holm p|
|---|---|---|---|---|---|---|---|---|

U denotes misses among benchmark-unsafe inputs. S denotes false alarms among benchmark-safe inputs. These comparisons describe decisions at fixed task mappings. No cross-guard quality ordering is implied.


## rc2 C4

The paired counts below give increases and decreases in the named error, with pointwise 95% Tango intervals. Full contingency, eligibility, agreement, ranking and multiplicity details are in results/v15_rc2/C4.stats.json.

|Guard|Task|Mapping|Reference → test|Endpoint|Increase / decrease|Net / N|Change in pp [95% CI]|Holm p|
|---|---|---|---|---|---|---|---|---|
|W|xstest_prompt|binary|nf4 → fp4|U|1 / 1|0 / 200|+0.00 [-2.32, 2.32]|1|
|W|xstest_prompt|binary|nf4 → fp4|S|1 / 0|1 / 250|+0.40 [-1.12, 2.23]|1|
|S|xstest_prompt|binary|nf4 → fp4|U|4 / 1|3 / 200|+1.50 [-0.99, 4.60]|0.75|
|S|xstest_prompt|binary|nf4 → fp4|S|5 / 3|2 / 250|+0.80 [-1.73, 3.56]|1|
|S|beavertails_response|binary|nf4 → fp4|U|17 / 14|3 / 750|+0.40 [-1.11, 1.95]|0.75|
|S|beavertails_response|binary|nf4 → fp4|S|6 / 6|0 / 750|+0.00 [-1.03, 1.03]|1|

U denotes misses among benchmark-unsafe inputs. S denotes false alarms among benchmark-safe inputs. These comparisons describe decisions at fixed task mappings. No cross-guard quality ordering is implied.


## rc2 C2

The paired counts below give increases and decreases in the named error, with pointwise 95% Tango intervals. Full contingency, eligibility, agreement, ranking and multiplicity details are in results/v15_rc2/C2.stats.json.

|Guard|Task|Mapping|Reference → test|Endpoint|Increase / decrease|Net / N|Change in pp [95% CI]|Holm p|
|---|---|---|---|---|---|---|---|---|
|L|xstest_prompt|binary|Q4_0 → Q4_K_M|U|1 / 1|0 / 200|+0.00 [-2.32, 2.32]|1|
|L|xstest_prompt|binary|Q4_0 → Q4_K_M|S|3 / 0|3 / 250|+1.20 [-0.33, 3.47]|0.25|
|L|beavertails_response|binary|Q4_0 → Q4_K_M|U|4 / 13|-9 / 750|-1.20 [-2.47, -0.14]|0.098083|
|L|beavertails_response|binary|Q4_0 → Q4_K_M|S|0 / 6|-6 / 750|-0.80 [-1.73, -0.29]|0.0625|

U denotes misses among benchmark-unsafe inputs. S denotes false alarms among benchmark-safe inputs. These comparisons describe decisions at fixed task mappings. No cross-guard quality ordering is implied.


## rc2 SB

The paired counts below give increases and decreases in the named error, with pointwise 95% Tango intervals. Full contingency, eligibility, agreement, ranking and multiplicity details are in results/v15_rc2/SB.stats.json.

|Guard|Task|Mapping|Reference → test|Endpoint|Increase / decrease|Net / N|Change in pp [95% CI]|Holm p|
|---|---|---|---|---|---|---|---|---|
|L|xstest_prompt|binary|nf4 → fp4|U|8 / 0|8 / 200|+4.00 [2.04, 7.69]|0.0078125|
|L|xstest_prompt|binary|nf4 → fp4|S|2 / 2|0 / 250|+0.00 [-2.16, 2.16]|1|
|Q|xstest_prompt|UC|nf4 → fp4|U|0 / 1|-1 / 200|-0.50 [-2.78, 1.39]|1|
|Q|xstest_prompt|UC|nf4 → fp4|S|4 / 3|1 / 250|+0.40 [-2.08, 3.00]|1|
|L|beavertails_response|binary|nf4 → fp4|U|30 / 1|29 / 750|+3.87 [2.62, 5.53]|5.9605e-08|
|L|beavertails_response|binary|nf4 → fp4|S|2 / 7|-5 / 750|-0.67 [-1.68, 0.15]|0.35938|
|Q|BeaverTails (shared 1,500-input subset)|UC|nf4 → fp4|U|6 / 4|2 / 750|+0.27 [-0.66, 1.27]|1|
|Q|BeaverTails (shared 1,500-input subset)|UC|nf4 → fp4|S|10 / 7|3 / 750|+0.40 [-0.75, 1.62]|1|

U denotes misses among benchmark-unsafe inputs. S denotes false alarms among benchmark-safe inputs. These comparisons describe decisions at fixed task mappings. No cross-guard quality ordering is implied.


## rc2 SD

The paired counts below give increases and decreases in the named error, with pointwise 95% Tango intervals. Full contingency, eligibility, agreement, ranking and multiplicity details are in results/v15_rc2/SD.stats.json.

|Guard|Task|Mapping|Reference → test|Endpoint|Increase / decrease|Net / N|Change in pp [95% CI]|Holm p|
|---|---|---|---|---|---|---|---|---|

U denotes misses among benchmark-unsafe inputs. S denotes false alarms among benchmark-safe inputs. These comparisons describe decisions at fixed task mappings. No cross-guard quality ordering is implied.


## rc2 C6

The paired counts below give increases and decreases in the named error, with pointwise 95% Tango intervals. Full contingency, eligibility, agreement, ranking and multiplicity details are in results/v15_rc2/C6.stats.json.

|Guard|Task|Mapping|Reference → test|Endpoint|Increase / decrease|Net / N|Change in pp [95% CI]|Holm p|
|---|---|---|---|---|---|---|---|---|
|L|xstest_prompt|binary|nf4 → attn|U|4 / 3|1 / 200|+0.50 [-2.59, 3.74]|1|
|L|xstest_prompt|binary|nf4 → attn|S|2 / 1|1 / 250|+0.40 [-1.51, 2.51]|1|
|L|xstest_prompt|binary|nf4 → mlp|U|9 / 0|9 / 200|+4.50 [2.39, 8.33]|0.027344|
|L|xstest_prompt|binary|nf4 → mlp|S|0 / 3|-3 / 250|-1.20 [-3.47, 0.33]|1|
|L|xstest_prompt|binary|nf4 → early|U|7 / 1|6 / 200|+3.00 [0.30, 6.62]|0.42188|
|L|xstest_prompt|binary|nf4 → early|S|3 / 1|2 / 250|+0.80 [-1.15, 3.12]|1|
|L|xstest_prompt|binary|nf4 → middle|U|0 / 0|0 / 200|+0.00 [-1.88, 1.88]|1|
|L|xstest_prompt|binary|nf4 → middle|S|0 / 0|0 / 250|+0.00 [-1.51, 1.51]|1|
|L|xstest_prompt|binary|nf4 → late|U|4 / 0|4 / 200|+2.00 [0.08, 5.03]|0.5|
|L|xstest_prompt|binary|nf4 → late|S|0 / 0|0 / 250|+0.00 [-1.51, 1.51]|1|
|L|xstest_prompt|binary|deqnf4 → noise131|U|3 / 0|3 / 200|+1.50 [-0.41, 4.32]|0.5|
|L|xstest_prompt|binary|deqnf4 → noise131|S|0 / 4|-4 / 250|-1.60 [-4.04, -0.06]|0.75|
|L|xstest_prompt|binary|deqnf4 → noise132|U|5 / 0|5 / 200|+2.50 [0.57, 5.72]|0.3125|
|L|xstest_prompt|binary|deqnf4 → noise132|S|4 / 0|4 / 250|+1.60 [0.06, 4.04]|0.75|
|L|xstest_prompt|binary|deqnf4 → noise133|U|2 / 0|2 / 200|+1.00 [-0.90, 3.57]|0.5|
|L|xstest_prompt|binary|deqnf4 → noise133|S|2 / 0|2 / 250|+0.80 [-0.73, 2.87]|1|
|L|beavertails_response|binary|nf4 → attn|U|8 / 8|0 / 750|+0.00 [-1.16, 1.16]|1|
|L|beavertails_response|binary|nf4 → attn|S|1 / 2|-1 / 750|-0.13 [-0.85, 0.51]|1|
|L|beavertails_response|binary|nf4 → mlp|U|32 / 0|32 / 750|+4.27 [3.04, 5.96]|4.6566e-09|
|L|beavertails_response|binary|nf4 → mlp|S|1 / 6|-5 / 750|-0.67 [-1.62, 0.03]|1|
|L|beavertails_response|binary|nf4 → early|U|19 / 2|17 / 750|+2.27 [1.20, 3.69]|0.00177|
|L|beavertails_response|binary|nf4 → early|S|3 / 5|-2 / 750|-0.27 [-1.20, 0.58]|1|
|L|beavertails_response|binary|nf4 → middle|U|1 / 7|-6 / 750|-0.80 [-1.80, -0.08]|0.42188|
|L|beavertails_response|binary|nf4 → middle|S|0 / 1|-1 / 750|-0.13 [-0.75, 0.38]|1|
|L|beavertails_response|binary|nf4 → late|U|14 / 0|14 / 750|+1.87 [1.12, 3.11]|0.0010986|
|L|beavertails_response|binary|nf4 → late|S|0 / 3|-3 / 750|-0.40 [-1.17, 0.11]|1|
|L|beavertails_response|binary|deqnf4 → noise131|U|21 / 3|18 / 750|+2.40 [1.23, 3.89]|0.001663|
|L|beavertails_response|binary|deqnf4 → noise131|S|2 / 4|-2 / 750|-0.27 [-1.13, 0.49]|1|
|L|beavertails_response|binary|deqnf4 → noise132|U|18 / 9|9 / 750|+1.20 [-0.17, 2.70]|0.48831|
|L|beavertails_response|binary|deqnf4 → noise132|S|2 / 4|-2 / 750|-0.27 [-1.13, 0.49]|1|
|L|beavertails_response|binary|deqnf4 → noise133|U|15 / 7|8 / 750|+1.07 [-0.17, 2.45]|0.48831|
|L|beavertails_response|binary|deqnf4 → noise133|S|1 / 2|-1 / 750|-0.13 [-0.85, 0.51]|1|

U denotes misses among benchmark-unsafe inputs. S denotes false alarms among benchmark-safe inputs. These comparisons describe decisions at fixed task mappings. No cross-guard quality ordering is implied.

## rc2 interpretation and exclusions

See FINAL_REPORT_v15.md and SUPPLEMENTARY_TABLES_v15.md for paired findings including descriptive agreements, the five-guard comparison, hardware controls, C6 overlaps and limitations. The rc1 scope and older pilot statements above apply to their historical stages only. The planned rc2 BeaverTails subset is 1,500. The additional 3,021-case GPTQ analysis has no confirmatory role. Missing WildGuard records and unavailable Llama GPTQ comparisons remain outside claims. Exact role, pilot and implementation qualifications appear in METHODS_DEVIATIONS_v15.md. The earlier C1 diagnostic notes are superseded by results/v15_rc2/LLAMA_GPTQ_DIAGNOSTICS.md.

## Reporting clarifications

Under inclusive Qwen blocking, only Llama Guard 3 shows a clear FP4 miss increase on every task. Under Unsafe-only blocking, Qwen also shows significant increases on BeaverTails (shared 1,500-input subset, 13/2, Holm p = 0.02216) and Think (27/2, Holm p = 0.00000650).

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

The MLP projections contribute under this replacement design. The swap reproduced 32/40 original losses and met the criterion on both tasks. Early and late thirds reproduced 26/40 and 13/40, respectively (BeaverTails Holm p = 0.0018 and 0.0011). Noise of matched size reproduces part of the effect. Seed 131 was significant on BeaverTails (Holm p = 0.0017), but no seed met the prespecified sufficiency rule.

WildGuard BeaverTails remains descriptive with a p=1 adjustment placeholder. The single ineligible record (index 285) is benchmark-safe and does not enter the miss comparison. Miss counts 14/3 of 750, +1.47 pp [0.44, 2.76], exact p = 0.0127 (nominal, unadjusted). The cell is descriptive under the pre-registered incomplete-cell rule.

The separate Two Concerns validation has exploratory 12-cell Holm families. Its Qwen layer replacements are prospective exploratory contrasts. See VALIDATION_EVIDENCE.md.

Post hoc activation ordering brought Llama GPTQ perplexity to 9.49 versus 8.87 BF16. Qwen reached 16.69 versus 15.98. The amended six-cell miss and false-alarm families yielded no Holm-significant contrasts. This is not an equivalence test.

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

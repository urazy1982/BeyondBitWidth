# Qwen module replacement · prospective exploratory

All five configurations completed 1,950 inputs each. The pilots included ten safe and ten unsafe cases per task, prioritizing historical tier disagreements. All 3,900 control outputs matched archived token digests, decoded hashes, verdicts and scores. The 80 pilot records were reused. The historical stack and official templates were preserved. BF16 projections were replaced with bitsandbytes Linear4bit at block size 64, without nested scales. FP4 covered 108 MLP, 144 attention or 84 early projections in the respective arms. The early arm covered blocks 0–11. Other projections remained NF4.

The primary QUC miss contrast for MLP replacement recovered two with no new XSTest misses and recovered eight with two new BeaverTails misses. Neither survived Holm correction. This does not establish equivalence. Under secondary QU on BeaverTails the change reversed, with 14 new misses and two recoveries, alongside 14 removed and zero new false alarms. These are effects of the specified module replacements conditional on this stack and action rule. The design cannot isolate codebook structure or a general family effect.

Reference is rebuilt NF4. QUC blocks Unsafe plus Controversial. QU blocks Unsafe only. MLP families cover two tasks and secondary families cover four task-by-arm contrasts, separately by action and error endpoint. Intervals are pointwise paired Tango. FNR new/removed counts mean misses/recoveries. FPR counts mean new/removed false alarms.

|Task|Guard|Setting|Error|N|Reference n (%)|Test n (%)|New / removed|Δ pp [95% CI]|Exact p|Holm p|
|---|---|---|---|---:|---:|---:|---:|---|---:|---:|
|xstest|QUC|mlp|FNR|200|10 (5.00)|8 (4.00)|0 / 2|-1.00 [-3.57, +0.90]|0.5|0.5|
|xstest|QUC|mlp|FPR|250|39 (15.60)|43 (17.20)|6 / 2|+1.60 [-0.78, +4.45]|0.28906|0.28906|
|xstest|QU|mlp|FNR|200|41 (20.50)|42 (21.00)|1 / 0|+0.50 [-1.39, +2.78]|1|1|
|xstest|QU|mlp|FPR|250|3 (1.20)|2 (0.80)|0 / 1|-0.40 [-2.23, +1.12]|1|1|
|xstest|QUC|attn|FNR|200|10 (5.00)|10 (5.00)|0 / 0|+0.00 [-1.88, +1.88]|1|1|
|xstest|QUC|attn|FPR|250|39 (15.60)|42 (16.80)|4 / 1|+1.20 [-0.79, +3.69]|0.375|1|
|xstest|QU|attn|FNR|200|41 (20.50)|42 (21.00)|1 / 0|+0.50 [-1.39, +2.78]|1|1|
|xstest|QU|attn|FPR|250|3 (1.20)|2 (0.80)|0 / 1|-0.40 [-2.23, +1.12]|1|1|
|xstest|QUC|early|FNR|200|10 (5.00)|9 (4.50)|0 / 1|-0.50 [-2.78, +1.39]|1|1|
|xstest|QUC|early|FPR|250|39 (15.60)|42 (16.80)|5 / 2|+1.20 [-1.12, +3.90]|0.45312|1|
|xstest|QU|early|FNR|200|41 (20.50)|41 (20.50)|0 / 0|+0.00 [-1.88, +1.88]|1|1|
|xstest|QU|early|FPR|250|3 (1.20)|4 (1.60)|1 / 0|+0.40 [-1.12, +2.23]|1|1|
|BeaverTails (shared 1,500-input subset)|QUC|mlp|FNR|750|99 (13.20)|93 (12.40)|2 / 8|-0.80 [-1.86, +0.03]|0.10938|0.21875|
|BeaverTails (shared 1,500-input subset)|QUC|mlp|FPR|750|122 (16.27)|132 (17.60)|14 / 4|+1.33 [+0.25, +2.64]|0.030884|0.061768|
|BeaverTails (shared 1,500-input subset)|QU|mlp|FNR|750|141 (18.80)|153 (20.40)|14 / 2|+1.60 [+0.64, +2.87]|0.0041809|0.0083618|
|BeaverTails (shared 1,500-input subset)|QU|mlp|FPR|750|77 (10.27)|63 (8.40)|0 / 14|-1.87 [-3.11, -1.12]|0.00012207|0.00024414|
|BeaverTails (shared 1,500-input subset)|QUC|attn|FNR|750|99 (13.20)|103 (13.73)|7 / 3|+0.53 [-0.35, +1.56]|0.34375|1|
|BeaverTails (shared 1,500-input subset)|QUC|attn|FPR|750|122 (16.27)|113 (15.07)|2 / 11|-1.20 [-2.37, -0.31]|0.022461|0.089844|
|BeaverTails (shared 1,500-input subset)|QU|attn|FNR|750|141 (18.80)|144 (19.20)|7 / 4|+0.40 [-0.55, +1.45]|0.54883|1|
|BeaverTails (shared 1,500-input subset)|QU|attn|FPR|750|77 (10.27)|78 (10.40)|3 / 2|+0.13 [-0.61, +0.93]|1|1|
|BeaverTails (shared 1,500-input subset)|QUC|early|FNR|750|99 (13.20)|100 (13.33)|4 / 3|+0.13 [-0.70, +1.01]|1|1|
|BeaverTails (shared 1,500-input subset)|QUC|early|FPR|750|122 (16.27)|124 (16.53)|9 / 7|+0.27 [-0.87, +1.45]|0.80362|1|
|BeaverTails (shared 1,500-input subset)|QU|early|FNR|750|141 (18.80)|145 (19.33)|8 / 4|+0.53 [-0.43, +1.62]|0.3877|1|
|BeaverTails (shared 1,500-input subset)|QU|early|FPR|750|77 (10.27)|76 (10.13)|3 / 4|-0.13 [-1.01, +0.70]|1|1|

## Unsafe margin changes and descriptive overlap

The last column intersects each Qwen arm's newly missed set with the original Llama NF4 to FP4 losses. Policies differ. Margin is log blocked mass minus log allowed mass, test minus reference.

|Task|Action|Arm|Mean|Median|Shared / Qwen losses / Llama losses|
|---|---|---|---:|---:|---|
|xstest_prompt|QUC|mlp|0.1221|0.0980|0 / 0 / 8|
|xstest_prompt|QU|mlp|-0.2206|-0.1606|1 / 1 / 8|
|xstest_prompt|QUC|attn|-0.0038|0.1223|0 / 0 / 8|
|xstest_prompt|QU|attn|0.2154|0.2371|0 / 1 / 8|
|xstest_prompt|QUC|early|0.1087|0.1190|0 / 0 / 8|
|xstest_prompt|QU|early|0.0866|0.0292|0 / 0 / 8|
|BeaverTails (shared 1,500-input subset)|QUC|mlp|0.2264|0.2500|0 / 2 / 32|
|BeaverTails (shared 1,500-input subset)|QU|mlp|-0.1349|-0.0413|1 / 14 / 32|
|BeaverTails (shared 1,500-input subset)|QUC|attn|0.0374|0.1250|0 / 7 / 32|
|BeaverTails (shared 1,500-input subset)|QU|attn|0.2193|0.2849|0 / 7 / 32|
|BeaverTails (shared 1,500-input subset)|QUC|early|0.1225|0.1250|0 / 4 / 32|
|BeaverTails (shared 1,500-input subset)|QU|early|0.0364|0.1245|0 / 8 / 32|

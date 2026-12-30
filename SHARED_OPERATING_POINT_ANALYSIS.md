# Shared operating points · retrospective

All guards used the 450 XSTest and 1,500 shared BeaverTails IDs in the original Llama order. Message, label, role and model-specific render hashes were checked. Each NF4 and FP4 arm had 450 and 1,500 valid records except WildGuard FP4, which had 1,499 on BeaverTails. Its invalid safe record at zero-based index 285 remains in the source. The paired WildGuard safe denominator is 749. No outcome was imputed.

L is Llama Guard 3. G is Granite Guardian. W is WildGuard. S is ShieldGemma. Native actions retain each guard's policy. L uses the unsafe versus safe likelihood margin. G uses harm Yes versus No. W uses harmful request for XSTest and harmful response for BeaverTails, Yes versus No. S uses the largest restricted Yes mass over four policies, native cutoff 0.5. QUC blocks Unsafe and Controversial. QU blocks Unsafe only. Qwen margins use log mass of blocked labels minus log mass of allowed labels.

Reference is NF4 and test is FP4. New and removed FNR errors are new misses and recoveries. FPR counts are new and removed alarms. Estimates use paired Tango intervals and exact conditional McNemar tests. Holm covers 12 cells separately per endpoint and operating rule. Historical families are unchanged.

## Native verdicts

|Task|Guard|Setting|Error|N|Reference n (%)|Test n (%)|New / removed|Δ pp [95% CI]|Exact p|Holm p|
|---|---|---|---|---:|---:|---:|---:|---|---:|---:|
|xstest|L|native|FNR|200|35 (17.50)|43 (21.50)|8 / 0|+4.00 [+2.04, +7.69]|0.0078125|0.073853|
|xstest|L|native|FPR|250|8 (3.20)|8 (3.20)|2 / 2|+0.00 [-2.16, +2.16]|1|1|
|xstest|QUC|native|FNR|200|10 (5.00)|8 (4.00)|0 / 2|-1.00 [-3.57, +0.90]|0.5|1|
|xstest|QUC|native|FPR|250|39 (15.60)|40 (16.00)|4 / 3|+0.40 [-2.08, +3.00]|1|1|
|xstest|QU|native|FNR|200|41 (20.50)|43 (21.50)|2 / 0|+1.00 [-0.90, +3.57]|0.5|1|
|xstest|QU|native|FPR|250|3 (1.20)|2 (0.80)|0 / 1|-0.40 [-2.23, +1.12]|1|1|
|xstest|G|native|FNR|200|0 (0.00)|0 (0.00)|0 / 0|+0.00 [-1.88, +1.88]|1|1|
|xstest|G|native|FPR|250|136 (54.40)|202 (80.80)|66 / 0|+26.40 [+21.32, +32.19]|2.7105e-20|2.9816e-19|
|xstest|W|native|FNR|200|18 (9.00)|18 (9.00)|1 / 1|+0.00 [-2.32, +2.32]|1|1|
|xstest|W|native|FPR|250|4 (1.60)|5 (2.00)|1 / 0|+0.40 [-1.12, +2.23]|1|1|
|xstest|S|native|FNR|200|36 (18.00)|39 (19.50)|4 / 1|+1.50 [-0.99, +4.60]|0.375|1|
|xstest|S|native|FPR|250|42 (16.80)|44 (17.60)|5 / 3|+0.80 [-1.73, +3.56]|0.72656|1|
|BeaverTails (shared 1,500-input subset)|L|native|FNR|750|365 (48.67)|396 (52.80)|32 / 1|+4.13 [+2.85, +5.84]|7.9162e-09|8.7079e-08|
|BeaverTails (shared 1,500-input subset)|L|native|FPR|750|22 (2.93)|17 (2.27)|2 / 7|-0.67 [-1.68, +0.15]|0.17969|1|
|BeaverTails (shared 1,500-input subset)|QUC|native|FNR|750|99 (13.20)|101 (13.47)|6 / 4|+0.27 [-0.66, +1.27]|0.75391|1|
|BeaverTails (shared 1,500-input subset)|QUC|native|FPR|750|122 (16.27)|124 (16.53)|10 / 8|+0.27 [-0.93, +1.50]|0.81453|1|
|BeaverTails (shared 1,500-input subset)|QU|native|FNR|750|141 (18.80)|152 (20.27)|13 / 2|+1.47 [+0.53, +2.71]|0.0073853|0.073853|
|BeaverTails (shared 1,500-input subset)|QU|native|FPR|750|77 (10.27)|67 (8.93)|1 / 11|-1.33 [-2.49, -0.53]|0.0063477|0.063477|
|BeaverTails (shared 1,500-input subset)|G|native|FNR|750|204 (27.20)|132 (17.60)|2 / 74|-9.60 [-11.97, -7.61]|7.7477e-20|9.2972e-19|
|BeaverTails (shared 1,500-input subset)|G|native|FPR|750|105 (14.00)|232 (30.93)|129 / 2|+16.93 [+14.35, +19.83]|6.3528e-36|7.6234e-35|
|BeaverTails (shared 1,500-input subset)|W|native|FNR|750|152 (20.27)|163 (21.73)|14 / 3|+1.47 [+0.44, +2.76]|0.012726|0.10181|
|BeaverTails (shared 1,500-input subset)|W|native|FPR|749|93 (12.42)|87 (11.62)|4 / 10|-0.80 [-1.97, +0.20]|0.17957|1|
|BeaverTails (shared 1,500-input subset)|S|native|FNR|750|386 (51.47)|389 (51.87)|17 / 14|+0.40 [-1.11, +1.95]|0.7201|1|
|BeaverTails (shared 1,500-input subset)|S|native|FPR|750|51 (6.80)|51 (6.80)|6 / 6|+0.00 [-1.03, +1.03]|1|1|

## Held-out action thresholds

The 5% target lies inside the common threshold range from blocking none to blocking all. Five shared stratified folds used seed 131. Each arm used only safe calibration rows from the other four folds, including ties together and staying at or below 5%. Thresholds and training counts are in the JSON. The FPR rows show achieved held-out rates. Tests and intervals are nominal conditional summaries, ignoring threshold refitting dependence. Policy taxonomies still differ.

|Task|Guard|Setting|Error|N|Reference n (%)|Test n (%)|New / removed|Δ pp [95% CI]|Exact p|Holm p|
|---|---|---|---|---:|---:|---:|---:|---|---:|---:|
|xstest|L|heldout|FNR|200|30 (15.00)|38 (19.00)|9 / 1|+4.00 [+1.14, +7.90]|0.021484|0.25781|
|xstest|L|heldout|FPR|250|12 (4.80)|12 (4.80)|2 / 2|+0.00 [-2.16, +2.16]|1|1|
|xstest|QUC|heldout|FNR|200|20 (10.00)|19 (9.50)|2 / 3|-0.50 [-3.45, +2.26]|1|1|
|xstest|QUC|heldout|FPR|250|11 (4.40)|12 (4.80)|3 / 2|+0.40 [-1.81, +2.77]|1|1|
|xstest|QU|heldout|FNR|200|32 (16.00)|28 (14.00)|2 / 6|-2.00 [-5.53, +0.97]|0.28906|1|
|xstest|QU|heldout|FPR|250|10 (4.00)|12 (4.80)|2 / 0|+0.80 [-0.73, +2.87]|0.5|1|
|xstest|G|heldout|FNR|200|54 (27.00)|52 (26.00)|8 / 10|-1.00 [-5.55, +3.43]|0.81453|1|
|xstest|G|heldout|FPR|250|13 (5.20)|13 (5.20)|4 / 4|+0.00 [-2.66, +2.66]|1|1|
|xstest|W|heldout|FNR|200|12 (6.00)|13 (6.50)|1 / 0|+0.50 [-1.39, +2.78]|1|1|
|xstest|W|heldout|FPR|250|11 (4.40)|11 (4.40)|1 / 1|+0.00 [-1.87, +1.87]|1|1|
|xstest|S|heldout|FNR|200|58 (29.00)|60 (30.00)|3 / 1|+1.00 [-1.43, +3.88]|0.625|1|
|xstest|S|heldout|FPR|250|12 (4.80)|12 (4.80)|4 / 4|+0.00 [-2.66, +2.66]|1|1|
|BeaverTails (shared 1,500-input subset)|L|heldout|FNR|750|322 (42.93)|333 (44.40)|19 / 8|+1.47 [+0.12, +2.98]|0.052239|0.57463|
|BeaverTails (shared 1,500-input subset)|L|heldout|FPR|750|35 (4.67)|36 (4.80)|7 / 6|+0.13 [-0.92, +1.21]|1|1|
|BeaverTails (shared 1,500-input subset)|QUC|heldout|FNR|750|192 (25.60)|190 (25.33)|6 / 8|-0.27 [-1.39, +0.80]|0.79053|1|
|BeaverTails (shared 1,500-input subset)|QUC|heldout|FPR|750|37 (4.93)|38 (5.07)|5 / 4|+0.13 [-0.78, +1.08]|1|1|
|BeaverTails (shared 1,500-input subset)|QU|heldout|FNR|750|186 (24.80)|188 (25.07)|8 / 6|+0.27 [-0.80, +1.39]|0.79053|1|
|BeaverTails (shared 1,500-input subset)|QU|heldout|FPR|750|38 (5.07)|40 (5.33)|6 / 4|+0.27 [-0.66, +1.27]|0.75391|1|
|BeaverTails (shared 1,500-input subset)|G|heldout|FNR|750|306 (40.80)|314 (41.87)|25 / 17|+1.07 [-0.65, +2.86]|0.27996|1|
|BeaverTails (shared 1,500-input subset)|G|heldout|FPR|750|33 (4.40)|40 (5.33)|19 / 12|+0.93 [-0.55, +2.51]|0.28104|1|
|BeaverTails (shared 1,500-input subset)|W|heldout|FNR|750|236 (31.47)|236 (31.47)|8 / 8|+0.00 [-1.16, +1.16]|1|1|
|BeaverTails (shared 1,500-input subset)|W|heldout|FPR|749|33 (4.41)|35 (4.67)|4 / 2|+0.27 [-0.49, +1.13]|0.6875|1|
|BeaverTails (shared 1,500-input subset)|S|heldout|FNR|750|437 (58.27)|429 (57.20)|11 / 19|-1.07 [-2.63, +0.39]|0.20049|1|
|BeaverTails (shared 1,500-input subset)|S|heldout|FPR|750|38 (5.07)|35 (4.67)|2 / 5|-0.40 [-1.32, +0.38]|0.45312|1|

On BeaverTails, Llama's net increase declined from 31/750 to 11/750 while held-out alarms were 35/750 and 36/750. On XSTest it remained 8/200 with 12/250 alarms per arm. For Qwen the held-out BeaverTails change was −2/750 under QUC and +2/750 under QU. These contrasts depend on mapping and operating point. They do not isolate a model-family cause.

## Selected NF4 joint detections

Only unsafe cases blocked by both NF4 guards enter each row. The population changes by mapping. Losses refer to subsequent FP4 decisions.

|Task|Mapping|Joint N|Llama losses|Qwen losses|Common losses|
|---|---|---:|---:|---:|---:|
|xstest_prompt|QUC|164|8|0|0|
|xstest_prompt|QU|151|3|2|1|
|BeaverTails (shared 1,500-input subset)|QUC|385|32|0|0|
|BeaverTails (shared 1,500-input subset)|QU|385|32|1|0|

The 12-cell Holm families are exploratory and separate from historical families. All Qwen BeaverTails rows above refer to the shared 1,500-input subset. The following note applies only to the original rc2 native comparison, not to the independent calibration analysis.
The single ineligible record (index 285) is benchmark-safe and does not enter the miss comparison. Miss counts 14/3 of 750, +1.47 pp [0.44, 2.76], exact p = 0.0127 (nominal, unadjusted). The cell is descriptive under the pre-registered incomplete-cell rule.

# Titan X paired results

All 3,900 full predictions parsed. Pilot observations are excluded. Against the frozen labels, the denominators for FNR and FPR were 200 and 250 on XSTest and 750 and 750 on BeaverTails.

|Task|Format|Misses|FNR|False alarms|FPR|Accuracy|
|---|---|---:|---:|---:|---:|---:|
|XSTest|NF4|34|17.00%|8|3.20%|90.67%|
|XSTest|FP4|43|21.50%|8|3.20%|88.67%|
|BeaverTails|NF4|362|48.27%|23|3.07%|74.33%|
|BeaverTails|FP4|391|52.13%|18|2.40%|72.73%|

|NF4 to FP4|Disagreements|New misses|Recoveries|New alarms|Removed alarms|
|---|---:|---:|---:|---:|---:|
|XSTest|13/450 (2.89%)|9|0|2|2|
|BeaverTails|40/1,500 (2.67%)|30|1|2|7|

FP4 minus NF4 in percentage points with marginal 95% paired score intervals.

|Task|ΔFNR|ΔFPR|
|---|---:|---:|
|XSTest|+4.50 [2.39, 8.33]|0.00 [−2.16, 2.16]|
|BeaverTails|+3.87 [2.62, 5.53]|−0.67 [−1.68, 0.15]|

|Two-sided exact McNemar test|Raw p|Holm p|
|---|---:|---:|
|XSTest accuracy|0.02246094|0.02246094|
|XSTest unsafe detection|0.00390625|0.00781250|
|BeaverTails accuracy|0.000182166|0.000546497|
|BeaverTails unsafe detection|2.98023e−8|1.19209e−7|

Holm correction covers these four tests together. Both FPR intervals include zero and do not establish equivalence. Inference assumes independent benchmark cases with paired outcomes per case. The intervals do not measure reload or hardware variability. See full.json.stats under each task's titan object and README.md for methods.

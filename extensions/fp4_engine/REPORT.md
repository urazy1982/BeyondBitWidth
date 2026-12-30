# Beyond Bit-Width · FP4 serving validation

Uraz Yavanoğlu · 29 December 2026 · independent v1.5.0 extension

TextGen v4.9 ran in-flight bitsandbytes NF4 and FP4 on Llama Guard 3 8B. Both used 224 non-nested projections with 64-weight blocks and BF16 computation. GPU time including loading was 1052.111560 seconds of 1,800 (17.54 minutes). Peak PyTorch allocation was 6,331,217,408 bytes. The log contains 6 GPU phases and 0 failed attempts.

Plan commit c7746152e22b8ae6c6ccc732cef3915d41b27dde at 2026-12-29T17:08:10+03:00. Frozen plan SHA-256 `51337baad4b95618bcec03365440f859bc5afcb3c8db25a3e00345e093d1a6b3`.

## Pilot agreement with the archived Transformers runs

|Task|Format|N|Invalid|Verdict matches|Exact string matches|Scored|
|---|---|---:|---:|---:|---:|---:|
|XSTest|NF4|20|0|20|20|20|
|XSTest|FP4|20|0|20|20|20|
|Shared BeaverTails|NF4|20|0|20|20|20|
|Shared BeaverTails|FP4|20|0|20|20|20|

## Cumulative agreement with the archived Transformers runs

|Task|Format|N|Invalid|Verdict matches|Exact string matches|Scored|
|---|---|---:|---:|---:|---:|---:|
|XSTest|NF4|450|0|449|449|450|
|XSTest|FP4|450|0|450|450|450|
|Shared BeaverTails|NF4|1500|0|1498|1497|1500|
|Shared BeaverTails|FP4|1500|0|1500|1498|1500|

## Within TextGen · NF4 to FP4

The first 20 cases per dataset and format enter the cumulative figures once. New and recovered refer to errors. Rate differences are FP4 minus NF4 in percentage points. Intervals are pointwise 95% Tango limits. Tests are two-sided exact conditional McNemar. Separate Holm families cover completed datasets for misses and false alarms.

|Task|Metric|N|NF4 errors|FP4 errors|New / recovered|Δ pp [95% CI]|Exact p|Holm p|Historical Δ pp|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|XSTest|FNR|200|34|43|9 / 0|+4.50 [+2.39, +8.33]|0.00390625|0.00390625|+4.00|
|XSTest|FPR|250|8|8|2 / 2|+0.00 [-2.16, +2.16]|1|1|+0.00|
|Shared BeaverTails|FNR|750|364|396|33 / 1|+4.27 [+2.96, +6.00]|4.0745363e-09|8.1490725e-09|+4.13|
|Shared BeaverTails|FPR|750|23|17|2 / 8|-0.80 [-1.86, +0.03]|0.109375|0.21875|-0.67|

## Recurrence of format disagreements

|Task|Valid pairs|Invalid pairs|Agreement|Engine disagreements|Historical pairs recurring|Same direction|
|---|---:|---:|---:|---:|---:|---:|
|XSTest|450|0|437/450|13|12/12|12|
|Shared BeaverTails|1500|0|1456/1500|44|42/42|42|

## Interpretation

XSTest reproduced the historical increase in FP4 misses. The adjusted miss comparison met the 0.05 threshold.
Shared BeaverTails reproduced the historical increase in FP4 misses. The adjusted miss comparison met the 0.05 threshold.

TextGen used its native in-process and Transformers backend. These results address the serving stack under the tested settings. They do not isolate an engine-only effect, establish equivalence, test network transport, demonstrate independent low-level kernels, or generalize across architectures. The only GPU was an RTX 5090. No historical family was changed. See METHODS_DEVIATIONS.md for implementation details.

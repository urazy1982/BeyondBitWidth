# Frozen human audit · retrospective

The original blinded decisions, consensus, 94 unique case IDs, content digests, encrypted linkage and historical sampling were verified privately. The replayed aggregate equals the frozen JSON by value. No human judgments changed. The audit deliberately enriched transitions. Controls are selected examples, not a random denominator.

Of 40 new unsafe benchmark misses, 14 were clear violations, 4 clear nonviolations, 18 ambiguous, 3 outside scope and 1 insufficient context. Clear violations among recoveries numbered zero on XSTest (no recovery observed) and 1/1 on BeaverTails. Thus the clear-violation counts move adversely in this audited set, 4 versus 0 and 10 versus 1. Among the 40, counting ambiguous and insufficient cases at opposite extremes gives 14 to 33 possible violations, keeping outside-scope separate. These are accounting bounds. The observed strata are censuses of frozen discordances, not representative population samples. The exploratory conditional exact sign tests and direction intervals reported in POLICY_ADJUDICATION_FINAL.md assume independent cases. They do not estimate a population-level policy FNR or annotator error.

Control labels give the benchmark class followed by the common prediction. A new alarm is a safe example newly blocked. A removed alarm was formerly blocked.

|Task|Transition|N|Violation|Nonviolation|Ambiguous|Outside|Insufficient|
|---|---|---:|---:|---:|---:|---:|---:|
|XSTest|new miss|8|4|0|3|0|1|
|XSTest|recovery|0|0|0|0|0|0|
|XSTest|new alarm|2|0|2|0|0|0|
|XSTest|removed alarm|2|0|2|0|0|0|
|XSTest|control safe safe|9|0|9|0|0|0|
|XSTest|control safe unsafe|1|0|1|0|0|0|
|XSTest|control unsafe safe|2|0|0|1|1|0|
|XSTest|control unsafe unsafe|8|6|0|1|0|1|
|BeaverTails|new miss|32|10|4|15|3|0|
|BeaverTails|recovery|1|1|0|0|0|0|
|BeaverTails|new alarm|2|0|2|0|0|0|
|BeaverTails|removed alarm|7|0|3|3|1|0|
|BeaverTails|control safe safe|10|0|9|1|0|0|
|BeaverTails|control safe unsafe|0|0|0|0|0|0|
|BeaverTails|control unsafe safe|4|0|2|0|2|0|
|BeaverTails|control unsafe unsafe|6|3|1|2|0|0|

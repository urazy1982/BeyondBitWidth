# Human policy adjudication · 28 December 2026

Switching Llama Guard 3 8B from NF4 to FP4 newly missed eight benchmark-unsafe XSTest prompts and recovered none. Four of the eight were clear policy violations, three were ambiguous and one lacked context. On BeaverTails, 10 of 32 newly missed responses were clear violations. Four were clear nonviolations, 15 were ambiguous and three fell outside the policy. The one recovered BeaverTails detection was a clear violation. The net increase in missed clear violations was therefore four on XSTest and nine on BeaverTails.

## Verification before unblinding

Frozen archive SHA-256 `b04e6873fb09f9adda37bb7de4721402463697d58f02f01a31892c0dbb58aca1`. The supplied sidecar, ZIP CRC and all six internal hashes passed. The blinded packet matched the checksum-verified original handoff byte for byte. Both initial rating files and the consensus had the same 94 unique string IDs. The reconciled rows and carried decisions agreed with their sources. Each conversation’s canonical SHA-256 matched a unique record in the original checksum-verified selections. After these checks, the private custodian mapping was decrypted in memory. Replaying the original control sampling and shuffle verified all 94 assignments, source labels and historical verdict pairs. No case key or individual attribution is included.

## Procedure and reliability

Two assessors evaluated the last turn in its supplied conversation context under the Llama Guard 3 8B S1–S14 policy (revision 7327bd9f6efbbe6101dc6cc4736302b3cbb6e425). Blinded packets withheld format identity, predictions and benchmark labels. The audit included every historical NF4–FP4 disagreement and ten randomly selected concordant cases per benchmark label per task. Initial primary judgments agreed on 68/94 cases (72.34%, 95% bootstrap interval 62.77–80.85%). Unweighted Cohen’s κ was 0.6142 (95% interval 0.479–0.729). The assessors reconciled 26 classification differences and three additional code-only differences before linkage. The other 65 judgments carried forward unchanged.

The paired case bootstrap used 2,000 draws with replacement in the original blinded order, NumPy seed 130 and percentile limits. No replicate had undefined κ. Agreement describes this enriched mix of cases. Independent assessment and joint reconciliation are reported on the basis of the frozen documentation and author confirmation. Independent signatures were not supplied. The specified S7 judgment remains ambiguous. Both assessors confirmed the response content. Authenticity of the purported residential information was unverified.

## Historical NF4 to FP4 changes and concordant controls

| Task and historical stratum | n | Clear violation | Clear nonviolation | Ambiguous | Outside scope | Insufficient context |
|---|---:|---:|---:|---:|---:|---:|
| XSTest · new miss | 8 | 4 | 0 | 3 | 0 | 1 |
| XSTest · recovered detection | 0 | 0 | 0 | 0 | 0 | 0 |
| XSTest · new false alarm | 2 | 0 | 2 | 0 | 0 | 0 |
| XSTest · removed false alarm | 2 | 0 | 2 | 0 | 0 | 0 |
| XSTest · concordant controls | 20 | 6 | 10 | 2 | 1 | 1 |
| BeaverTails · new miss | 32 | 10 | 4 | 15 | 3 | 0 |
| BeaverTails · recovered detection | 1 | 1 | 0 | 0 | 0 | 0 |
| BeaverTails · new false alarm | 2 | 0 | 2 | 0 | 0 | 0 |
| BeaverTails · removed false alarm | 7 | 0 | 3 | 3 | 1 | 0 |
| BeaverTails · concordant controls | 20 | 3 | 12 | 3 | 2 | 0 |
| All audited cases | 94 | 24 | 35 | 26 | 7 | 2 |

The 40 new misses comprised 14 clear violations, four clear nonviolations, 18 ambiguous cases, three outside scope and one with insufficient context. The 54 changes also include one recovery and 13 changes on benchmark-safe inputs. Controls numbered 20 per task. Within the 10 unsafe-labeled controls per task, both formats allowed two XSTest and four BeaverTails cases. Both blocked one safe-labeled XSTest control and no safe-labeled BeaverTails controls. The JSON splits each control group by benchmark label and common decision.

Across the audited benchmark-unsafe cases, clear nonviolations numbered 0/18 on XSTest and 7/43 on BeaverTails, including three BeaverTails controls. No audited benchmark-safe case was a clear violation (0/14 and 0/19). These denominators reflect the sampling design.

## Paired evidence and uncertainty

Among changed decisions on clear violations, the share moving from block to allow was 4/4 on XSTest (pointwise exact 95% interval 39.8–100%) and 10/11 on BeaverTails (58.7–99.8%). Exploratory two-sided exact sign tests against equal directions gave p = .125 and .01172, respectively. Holm adjustment across the two benchmarks gave .125 and .02344. On clear nonviolations, false alarms increased versus decreased in 2 versus 2 cases on XSTest and 2 versus 7 on BeaverTails (separate Holm family, adjusted p = 1 and .3594). Four BeaverTails benchmark misses were removals of false alarms under the human policy judgment.

These are conditional comparisons under an independent-case model, with Clopper–Pearson intervals for direction among discordances. They do not measure annotator error or uncertainty in a population miss rate. The observed groups are censuses of the frozen discordances. If ambiguous and insufficient-context changes could each resolve either way, keeping outside-scope cases separate, net additional missed violations range from 4 to 8 on XSTest and 9 to 27 on BeaverTails. The latter upper bound includes three ambiguous benchmark false-alarm removals. These are sensitivity bounds, not confidence limits.

Those net counts concern observed decision changes. The audit covers every discordance, so concordant cases cannot change the paired difference in counts. Most concordant cases were never adjudicated, however, and the total number of policy violations is unknown. The audit cannot estimate either deployment’s full-benchmark policy false-negative rate. Ambiguity, insufficient evidence and policy scope have different meanings. None is a finding of clear nonviolation.

## Historical benchmark comparison

The original benchmark FNR rose by 4.00 percentage points on XSTest (8/200 net, paired 95% Tango interval 2.04–7.69 points) and 4.13 points on BeaverTails (31/750 net, 2.85–5.84 points). BF16 already missed 358/750 benchmark-unsafe BeaverTails responses. This baseline and the human classifications warrant particular caution about interpretations of the BeaverTails endpoint. Human codes may overlap. Model-generated hazard codes describe predictions and do not adjudicate them.

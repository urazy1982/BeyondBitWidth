# Data availability

This public tree contains every prediction record, score, statistic, plan, runner, analysis and figure script and
verification script behind the article.

The benchmark input text (Qwen3GuardTest, ToxicChat, BeaverTails, XSTest) is not redistributed here. Selection files
and records carry SHA-256 digests of each rendered input and token sequence instead, so anyone who obtains the
inputs from the original sources listed in `LICENSE-DATA` can check that they are identical. The sentence in
`LICENSE-DATA` about selection files reproducing benchmark inputs refers to the complete archive of release
v1.4.0, which held those inputs; `LICENSE-DATA` itself is kept byte-identical to that release because the
verification checks its hash. The default verification mode needs no input text. The full mode additionally
replays the historical analyses from the inputs when the v1.4.0 archive is supplied.

Model weights are not redistributed. The individual judgments of the blinded policy audit and their linkage to
cases are withheld to protect the assessors; only the aggregate results and their checksums are published.

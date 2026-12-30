## Runtime
One line per measured run start. A shared timer spans successive datasets within an arm. The interval excludes imports and final process teardown. Weight census passes include reading weights. Peak is PyTorch maximum allocated bytes in GiB, or sampled whole-device memory for GGUF. Do not compare those memory definitions directly. Failed launches without complete timers and offline compilation are excluded. E2's peak can carry over within a process.

Recorded run intervals sum to 7.798 hours. This is elapsed run time, not GPU busy time.

|UTC start|Experiment and representative record|Seconds|Peak GiB|
|---|---|---:|---:|
|2026-12-27T11:32:10+00:00|E1/E4 · results/v13_llama_scores/bf16_beavertails_response_pilot.json|19.5|15.05|
|2026-12-27T11:32:47+00:00|E1/E4 · results/v13_llama_scores/bf16_beavertails_response.json|182.3|15.12|
|2026-12-27T11:35:52+00:00|E1/E4 · results/v13_llama_scores/nf4_beavertails_response.json|208.7|5.90|
|2026-12-27T11:39:24+00:00|E1/E4 · results/v13_llama_scores/fp4_beavertails_response.json|201.3|5.90|
|2026-12-27T11:42:52+00:00|E2 · results/v13_actual_weights/meta-llama.json|241.8|1.51|
|2026-12-27T11:46:53+00:00|E2 · results/v13_actual_weights/Qwen.json|94.4|1.51|
|2026-12-27T11:48:32+00:00|E3/E5 · results/v13_qwen_pinned/bf16_beavertails_response_pilot.json|12.4|8.59|
|2026-12-27T11:49:01+00:00|E1/E4 · results/v13_llama_scores/int8_beavertails_response_pilot.json|21.6|8.64|
|2026-12-27T11:49:27+00:00|E2 diagnostic · results/v13_codes/meta-llama.json|3.6|0.61|
|2026-12-27T11:49:31+00:00|E2 diagnostic · results/v13_codes/Qwen.json|1.5|0.61|
|2026-12-27T11:49:55+00:00|E3/E5 · results/v13_qwen_pinned/nf4_beavertails_response.json|3305.5|3.75|
|2026-12-27T12:45:08+00:00|E3/E5 · results/v13_qwen_pinned/fp4_beavertails_response.json|3208.5|3.75|
|2026-12-27T13:38:43+00:00|E3/E5 · results/v13_qwen_pinned/bf16_beavertails_response.json|2579.2|8.59|
|2026-12-27T14:21:46+00:00|E1/E4 · results/v13_llama_scores/fp8_beavertails_response_pilot.json|24.6|9.13|
|2026-12-27T14:22:13+00:00|E1/E4 · results/v13_llama_scores/fp8_beavertails_response.json|275.8|9.13|
|2026-12-27T14:26:53+00:00|E1/E4 · results/v13_llama_scores/int8_beavertails_response.json|613.4|8.66|
|2026-12-27T14:37:09+00:00|E9 · results/v13_profile/profile.json|22.0|5.21|
|2026-12-27T14:37:35+00:00|E3/E5 · results/v13_qwen_pinned/fp8_beavertails_response_pilot.json|21.4|5.21|
|2026-12-27T14:38:00+00:00|E3/E5 · results/v13_qwen_pinned/fp8_beavertails_response.json|4473.1|5.21|
|2026-12-27T15:52:36+00:00|E3/E5 · results/v13_qwen_pinned/int8_beavertails_response_pilot.json|33.7|5.21|
|2026-12-27T15:53:12+00:00|E3/E5 · results/v13_qwen_pinned/int8_beavertails_response.json|10775.2|5.21|
|2026-12-27T18:53:13+00:00|E6 · results/v13_excluded/nf4_qwen_thinking.json|178.9|3.75|
|2026-12-27T18:56:14+00:00|E6 · results/v13_excluded/fp4_qwen_thinking.json|182.2|3.75|
|2026-12-27T18:59:20+00:00|E8 · results/v13_alt/nf4_beavertails_response.json|221.2|5.90|
|2026-12-27T19:03:04+00:00|E8 · results/v13_alt/fp4_beavertails_response.json|210.3|5.90|
|2026-12-27T19:07:04+00:00|E7 · results/v13_gguf/Q4_0_beavertails_response_pilot.json|5.4|6.38|
|2026-12-27T19:07:25+00:00|E7 · results/v13_gguf/IQ4_NL_beavertails_response_pilot.json|3.3|6.42|
|2026-12-27T19:07:38+00:00|E7 · results/v13_gguf/Q4_0_beavertails_response.json|107.8|6.38|
|2026-12-27T19:09:36+00:00|E7 · results/v13_gguf/IQ4_NL_beavertails_response.json|100.7|6.43|
|2026-12-27T19:11:30+00:00|E3/E5 · results/v13_qwen_pinned/int8_toxicchat_prompt.json|742.1|5.21|

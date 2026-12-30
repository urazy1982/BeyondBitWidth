# Maxwell compatibility

All four loads passed. The GeForce GTX TITAN X (Maxwell 5.2, 12,288 MiB, driver 582.78) ran the pinned Llama Guard 3 8B checkpoint and tokenizer at commit 7327bd9f6efbbe6101dc6cc4736302b3cbb6e425. Each load verified 224 bitsandbytes Linear4bit modules with the requested NF4 or FP4 quantization state, FP16 compute and no nested quantization. All model parameters resided on cuda:0. No stack changes were made.

The historical environment used PyTorch 2.11.0+cu128, CUDA 12.8, Transformers 5.22.2 and bitsandbytes 0.50.2. The Titan ran Python 3.12.3, PyTorch 2.5.1+cu118, CUDA 11.8, Transformers 4.46.3 and bitsandbytes 0.47.0. FP16 replaced BF16 because Maxwell lacks native BF16 support. See environment.log, freeze.txt and source/reference_code/environment.json.

The pinned tokenizer's official S1–S14 policy evaluated the last user turn for XSTest and assistant response for BeaverTails. Template SHA-256 was 5a5561f4ea9576d49d8b81328d0c7c42353549a9d610e0855ff107bf9a04c1f8. The historical runner used the same pinned template call. No separate historical template digest was supplied. All 450 and 1,500 message hashes respectively were unique. No truncation or exclusions occurred. Decoding used one example, greedy selection and a 16-token generation cap.

Memory in MiB rounded to nearest unit. Device use includes other processes and equals CUDA total minus free at sampling time. Peak refers to PyTorch allocated memory.

|Load|Device before|Device loaded|Allocated loaded|Peak allocated|Peak reserved|Minimum free after generation|
|---|---:|---:|---:|---:|---:|---:|
|full/fp4|929|6814|5780|6036|6196|5143|
|full/nf4|929|6814|5780|6036|6196|5143|
|pilot/fp4|929|6814|5780|6036|6150|5189|
|pilot/nf4|929|6814|5780|6036|6150|5189|

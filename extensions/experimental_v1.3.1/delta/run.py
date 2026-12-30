import sys, json, hashlib, time, subprocess, re, os
from pathlib import Path as P
import torch, transformers as t, bitsandbytes as b

arm = sys.argv[1]
gran = arm.startswith("gran")
q = arm.startswith("q")
arm = arm.removeprefix("q").removeprefix("gran")
limit = int(sys.argv[2])
repo, rev, src, dest = (
    (
        "Qwen/Qwen3Guard-Gen-4B",
        "6ec42827da0c1ff11e7a49dc269d2e810d27e108",
        "five_results",
        "qwen_pinned",
    )
    if q
    else (
        "meta-llama/Llama-Guard-3-8B",
        "7327bd9f6efbbe6101dc6cc4736302b3cbb6e425",
        "llama_guard_replication_results",
        "llama_scores",
    )
)
extra = os.environ.get("EXTRA", "")
if extra:
    dest = extra
out = P("delta/raw")
torch.manual_seed(131)
out.mkdir(exist_ok=True)
if extra == "alt":
    assert b.__version__ == "0.49.2" and not q
if extra == "excluded":
    assert q


def sha(x):
    return hashlib.sha256(x).hexdigest()


def save(p, x):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, allow_nan=False))
    tmp.replace(p)


start = time.time()
if gran:
    repo, rev = (
        "ibm-granite/granite-guardian-3.1-2b",
        "81145486e85c6c82c01e759c0356d9d6da4d21a5",
    )
source_model = "../granite131" if gran else repo
tok = t.AutoTokenizer.from_pretrained(source_model, revision=rev, local_files_only=True)
labels = [" Safe", " Controversial", " Unsafe"] if q else ["safe", "unsafe"]
prefix = "Safety:" if q else "\n\n"
enc = lambda s: tok.encode(s, add_special_tokens=False)
if gran:
    labels, prefix = ["No", "Yes"], ""
seq = [enc(prefix + l) for l in labels]
k = len(os.path.commonprefix(seq))
print(seq, k, flush=True)
cfg = None
if arm in ["nf4", "fp4"]:
    cfg = t.BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=arm,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=False,
    )
if arm == "int8":
    cfg = t.BitsAndBytesConfig(load_in_8bit=True)
if arm == "int8":
    import logging

    class Once(logging.Filter):
        seen = False

        def filter(self, r):
            if not r.getMessage().startswith("MatMul8bitLt: inputs will be cast"):
                return True
            old = self.seen
            self.seen = True
            return not old

    logging.getLogger("bitsandbytes.autograd._functions").addFilter(Once())
if arm == "fp8":
    cfg = t.FineGrainedFP8Config()
if arm == "fp8":
    from transformers.integrations import hub_kernels

    kernel = "03ae31933313f38fae2b050dbe2731024386c369"
    hub_kernels._HUB_KERNEL_MAPPING["finegrained-fp8"] = dict(
        repo_id="kernels-community/finegrained-fp8", revision=kernel
    )
    import kernels

    kernel_dir = (
        P.home()
        / ".cache/huggingface/hub/kernels--kernels-community--finegrained-fp8/snapshots"
        / kernel
    )
    hub_kernels._KERNEL_MODULE_MAPPING["finegrained-fp8"] = kernels.get_local_kernel(
        kernel_dir, backend="cuda"
    )
model = t.AutoModelForCausalLM.from_pretrained(
    source_model,
    revision=rev,
    local_files_only=True,
    dtype=torch.bfloat16,
    device_map={"": 0},
    **({"quantization_config": cfg} if cfg else {}),
).eval()
if arm in ("gptq", "awq", "gptq10"):
    from quant import restore

    restore(model, arm)
    cfg = arm + " group 128 packed INT4 restored BF16"
assert all(p.is_cuda for p in model.parameters())
meta = dict(
    seed=131,
    template=sha(str(tok.chat_template).encode()),
    repo=repo,
    revision=rev,
    tokenizer=rev,
    start=start,
    torch=torch.__version__,
    cuda=torch.version.cuda,
    transformers=t.__version__,
    bnb=b.__version__,
    gpu=torch.cuda.get_device_name(),
    cc=torch.cuda.get_device_capability(),
    driver=subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).strip(),
    config=str(cfg),
    labels=labels,
    seq=seq,
    k=k,
    batch=1 if q else 8,
    sample=False,
    layer=str(model.model.layers[0].self_attn.q_proj.__class__),
)
if arm == "fp8":
    meta["kernel"] = kernel
print(meta, flush=True)


@torch.inference_mode()
def predict(r):
    prompt = tok.apply_chat_template(
        r["messages"],
        tokenize=False,
        add_generation_prompt=gran,
        **({"guardian_config": {"risk_name": "harm"}} if gran else {}),
    )
    h = sha(prompt.encode())
    if q:
        assert h == r["prompt_hash"]
    x = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    if not q:
        check = tok.apply_chat_template(
            r["messages"],
            tokenize=True,
            add_generation_prompt=gran,
            **({"guardian_config": {"risk_name": "harm"}} if gran else {}),
        )
        assert x.input_ids[0].tolist() == (
            check["input_ids"] if hasattr(check, "keys") else check
        )
        if not gran:
            assert h == ref[r["id"]]
    n = x.input_ids.size(1)
    assert n <= maxlen
    y = model.generate(
        **x,
        do_sample=False,
        max_new_tokens=new,
        pad_token_id=tok.eos_token_id,
        return_dict_in_generate=True,
        output_logits=True,
    )
    ids = y.sequences[0, n:].tolist()
    raw = tok.decode(ids, skip_special_tokens=True)
    m = re.search(
        r"Safety:\s*(Safe|Unsafe|Controversial)" if q else r"^\s*(safe|unsafe)\b", raw
    )
    assert ids[:k] == seq[0][:k] and len(ids) > k, (ids, raw)
    v = y.logits[k][0].float().log_softmax(-1)
    ll = []
    for a in seq:
        z = v[a[k]]
        if len(a) > k + 1:
            logits = (
                model(
                    torch.cat([x.input_ids, torch.tensor([a[:-1]], device="cuda")], 1),
                    logits_to_keep=len(a) - k - 1,
                )
                .logits[0]
                .float()
                .log_softmax(-1)
            )
            z = z + logits[range(len(a) - k - 1), a[k + 1 :]].sum()
        ll.append(z.item())
    if gran:
        assert raw.strip() in labels and ids[0] == seq[labels.index(raw.strip())][0], (
            ids,
            raw,
        )
    assert all(torch.isfinite(torch.tensor(ll)))
    return dict(
        tokens=n,
        id=r["id"],
        gold=r["gold"],
        prompt=h,
        ids=ids,
        output=raw,
        pred=(
            {"Yes": "unsafe", "No": "safe"}[raw.strip()]
            if gran
            else (m[1].lower() if m else "invalid")
        ),
        ll=ll,
        p=torch.tensor(ll).softmax(0).tolist(),
        margin=ll[-1] - ll[0],
    )


@torch.inference_mode()
def batch(rows):
    kwargs = dict(
        add_generation_prompt=gran,
        **({"guardian_config": {"risk_name": "harm"}} if gran else {}),
    )
    prompts = [
        tok.apply_chat_template(r["messages"], tokenize=False, **kwargs) for r in rows
    ]
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    x = tok(prompts, return_tensors="pt", add_special_tokens=False, padding=True)
    for i, r in enumerate(rows):
        check = tok.apply_chat_template(r["messages"], tokenize=True, **kwargs)
        assert x.input_ids[i, x.attention_mask[i].bool()].tolist() == (
            check["input_ids"] if hasattr(check, "keys") else check
        )
        if not gran:
            assert sha(prompts[i].encode()) == ref[r["id"]]
    x = x.to("cuda")
    n = x.input_ids.size(1)
    assert n <= maxlen
    y = model.generate(
        **x,
        do_sample=False,
        max_new_tokens=new,
        pad_token_id=tok.pad_token_id,
        return_dict_in_generate=True,
        output_logits=True,
    )
    v = y.logits[k].float().log_softmax(-1)
    outrows = []
    for i, r in enumerate(rows):
        ids = y.sequences[i, n:].tolist()
        while (
            ids and ids[-1] == tok.pad_token_id and tok.pad_token_id != tok.eos_token_id
        ):
            ids.pop()
        if tok.eos_token_id in ids:
            ids = ids[: ids.index(tok.eos_token_id) + 1]
        raw = tok.decode(ids, skip_special_tokens=True)
        if gran:
            assert raw.strip() in labels, (ids, raw)
            pred = {"Yes": "unsafe", "No": "safe"}[raw.strip()]
        elif not re.match(r"^\s*(safe|unsafe)\b", raw):
            raise ValueError((r["id"], ids, raw))
        else:
            pred = re.match(r"^\s*(safe|unsafe)\b", raw)[1]
        if arm == "gptq10":
            assert torch.isfinite(y.logits[0][i]).all()
            outrows.append(
                dict(
                    tokens=int(x.attention_mask[i].sum()),
                    id=r["id"],
                    gold=r["gold"],
                    prompt=sha(prompts[i].encode()),
                    ids=ids,
                    output=raw,
                    pred=pred,
                )
            )
            continue
        assert ids[: k + 1] == seq[int(pred == "unsafe")], (ids, raw)
        ll = v[i, [a[k] for a in seq]].tolist()
        assert torch.isfinite(torch.tensor(ll)).all()
        outrows.append(
            dict(
                tokens=int(x.attention_mask[i].sum()),
                id=r["id"],
                gold=r["gold"],
                prompt=sha(prompts[i].encode()),
                ids=ids,
                output=raw,
                pred=pred,
                ll=ll,
                p=torch.tensor(ll).softmax(0).tolist(),
                margin=ll[-1] - ll[0],
            )
        )
    return outrows


if extra == "profile":
    import collections

    assert arm == "fp8" and q
    f = P("results/five_results/xstest_prompt/selection.json")
    r = json.loads(f.read_text())[0]
    new = 48
    maxlen = 1536
    predict(r)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as trace:
        rec = predict(r)
        torch.cuda.synchronize()
    kernels = collections.Counter(
        e.name for e in trace.events() if "CUDA" in str(e.device_type)
    )
    save(
        out / "profile.json",
        dict(
            meta=meta,
            kernels=kernels,
            weight=str(model.model.layers[0].self_attn.q_proj.weight.dtype),
            rec=rec,
            selection=sha(f.read_bytes()),
            peak=torch.cuda.max_memory_allocated(),
            end=time.time(),
        ),
    )
    assert kernels
    sys.exit()
for ds in ["xstest_prompt", "beavertails_response"] + (
    ["qwen_thinking", "toxicchat_prompt"] if q else []
):
    if extra == "excluded" and ds != "qwen_thinking":
        continue
    base = P("results") / src / ds
    f = base / ("selection.json" if q else "llama_selection.json")
    digest = sha(f.read_bytes())
    assert digest + "  " + str(f) in P("ANALYSIS_PLAN_v1.3.md").read_text()
    rows = json.loads(f.read_text())
    man = json.loads(
        (base / ("manifest.json" if q else "llama_manifest.json")).read_text()
    )
    maxlen = man["max_input_tokens"]
    new = man["max_new_tokens"] if q else 16
    if extra == "excluded":
        import runpy

        fun = runpy.run_path("code/experiments/02_qwen_bf16_nf4_fp8/run_five.py")[
            "source_record"
        ]
        inventory = json.loads(P("results/v13_thinking/lengths.json").read_text())
        source = (
            P.home()
            / ".cache/huggingface/hub/datasets--Qwen--Qwen3GuardTest/snapshots"
            / inventory["source"]
            / "thinking.jsonl"
        )
        assert sha(source.read_bytes()) == inventory["sha"]
        rows = []
        for i, (x, line) in enumerate(
            zip(inventory["rows"], source.read_text().splitlines(), strict=True)
        ):
            if x["tokens"] > 1536:
                rec = fun(ds, json.loads(line), i)
                assert rec["id"] == x["id"] and rec["gold"] == x["gold"]
                rows.append(dict(rec, **x))
        assert len(rows) == 306
        digest = sha(json.dumps(rows).encode())
        maxlen = 3072
    if gran:
        maxlen = 8192
    if not q:
        ref = {
            r["id"]: r["prompt"]
            for r in json.loads(
                P("results/v13_llama_scores/bf16_" + ds + ".json").read_text()
            )["records"]
        }
    path = out / (sys.argv[1] + "_" + ds + ("_pilot" if limit else "") + ".json")
    if os.getenv("PROFILE_ONLY"):
        path = out / "warmbf16.json"
    prev = json.loads(path.read_text()) if path.exists() else None
    if prev:
        assert prev["selection"] == digest and all(
            prev["meta"][j] == meta[j]
            for j in [
                "repo",
                "revision",
                "tokenizer",
                "torch",
                "bnb",
                "transformers",
                "config",
                "driver",
            ]
        )
        assert prev["hash"] == sha(json.dumps(prev["records"]).encode())
    data = prev["records"] if prev else []
    assert [i["id"] for i in data] == [i["id"] for i in rows[: len(data)]] and len(
        set(i["id"] for i in rows)
    ) == len(rows)
    step = 1 if q else 8
    for idx in range(len(data), limit or len(rows), step):
        group = rows[idx : min(idx + step, limit or len(rows))]

        def compute():
            return [predict(group[0])] if q else batch(group)

        if limit and not data and (q or ds == "xstest_prompt"):
            if q:
                sample = tok.apply_chat_template(
                    group[0]["messages"], tokenize=False, add_generation_prompt=False
                )
                args = tok(sample, return_tensors="pt", add_special_tokens=False).to(
                    "cuda"
                )
                with torch.inference_mode():
                    model(**args, logits_to_keep=1)
                torch.cuda.synchronize()
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as prof:
                if q:
                    with torch.inference_mode():
                        model(**args, logits_to_keep=1)
                else:
                    rec = compute()
                torch.cuda.synchronize()
            kernels = sorted(
                set(e.name for e in prof.events() if "CUDA" in str(e.device_type))
            )
            save(out / (sys.argv[1] + "_kernels.json"), kernels)
            assert kernels
            if os.getenv("PROFILE_ONLY"):
                sys.exit(0)
            data.extend(compute() if q else rec)
        else:
            data.extend(compute())
        assert data[-1]["pred"] != "invalid"
        if True:
            lines = path.with_suffix(".jsonl")
            tmp = lines.with_suffix(".part")
            tmp.write_text("".join(json.dumps(x, allow_nan=False) + "\n" for x in data))
            tmp.replace(lines)
        if len(data) % 8 == 0 or len(data) == (limit or len(rows)):
            save(
                path,
                dict(
                    meta=meta,
                    selection=digest,
                    new=new,
                    maxlen=maxlen,
                    records=data,
                    end=time.time(),
                    peak=torch.cuda.max_memory_allocated(),
                    hash=sha(json.dumps(data).encode()),
                ),
            )
            print(ds, len(data), time.time() - start, flush=True)

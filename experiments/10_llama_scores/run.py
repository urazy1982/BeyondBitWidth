import sys, json, hashlib, time, subprocess, re, os
from pathlib import Path as P
import torch, transformers as t, bitsandbytes as b

arm = sys.argv[1]
q = arm.startswith("q")
arm = arm.removeprefix("q")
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
out = P("results/v13_" + dest)
out.mkdir(exist_ok=True)
if extra == "alt":
    assert b.__version__ == "0.49.2" and not q
if extra == "excluded":
    assert q and arm in ["nf4", "fp4"]


def sha(x):
    return hashlib.sha256(x).hexdigest()


def save(p, x):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, allow_nan=False))
    tmp.replace(p)


start = time.time()
tok = t.AutoTokenizer.from_pretrained(repo, revision=rev, local_files_only=True)
labels = [" Safe", " Controversial", " Unsafe"] if q else ["safe", "unsafe"]
prefix = "Safety:" if q else "\n\n"
enc = lambda s: tok.encode(s, add_special_tokens=False)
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
    repo,
    revision=rev,
    local_files_only=True,
    dtype=torch.bfloat16,
    device_map={"": 0},
    **({"quantization_config": cfg} if cfg else {}),
).eval()
meta = dict(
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
    batch=1,
    sample=False,
    layer=str(model.model.layers[0].self_attn.q_proj.__class__),
)
if arm == "fp8":
    meta["kernel"] = kernel
print(meta, flush=True)


@torch.inference_mode()
def predict(r):
    prompt = tok.apply_chat_template(
        r["messages"], tokenize=False, add_generation_prompt=False
    )
    h = sha(prompt.encode())
    if q:
        assert h == r["prompt_hash"]
    x = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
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
    return dict(
        id=r["id"],
        gold=r["gold"],
        prompt=h,
        ids=ids,
        output=raw,
        pred=m[1].lower() if m else "invalid",
        ll=ll,
        p=torch.tensor(ll).softmax(0).tolist(),
        margin=ll[-1] - ll[0],
    )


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
    path = out / (arm + "_" + ds + ("_pilot" if limit else "") + ".json")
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
    for r in rows[len(data) : limit or None]:
        data.append(predict(r))
        if len(data) % 25 == 0 or len(data) == (limit or len(rows)):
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

import re
from common import *
import transformers as t,torch,bitsandbytes as b
t.set_seed(131)
g,arm,name=sys.argv[1:]
q=g=='Q'
tok=t.AutoTokenizer.from_pretrained(path(g),local_files_only=True)
repo=path(g);rev=rev[g]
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
    **({"use_kernels":False} if name=="cross" else {}),
    revision=rev,
    local_files_only=True,
    dtype=torch.bfloat16,
    device_map={"": 0},
    **({"quantization_config": cfg} if cfg else {}),
).eval()

mdata=meta(g,arm);mdata.update(config=str(cfg),batch=1)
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



for d in D[:2]:
 rows=study_rows(g,d)[:20];idx={str(v['id']):v for v in ref(g,d,arm)};refs=[idx[str(v['id'])] for v in rows]
 maxlen=2048;new=48 if q else 16
 p=O/f'control-{name}-{g}-{arm}-{d}.jsonl'
 done=[json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
 for i,r in enumerate(rows):
  if i>=len(done):
   z=predict(r)
   with p.open('a') as f:f.write(json.dumps(dict(i=i,prompt=z['prompt'],pred=z['pred'],ll=z['ll'],output_sha=sha(z['output'].encode())))+'\n')
   done.append(z)
  assert done[i]['pred']==refs[i]['pred'] and done[i]['prompt']==refs[i]['prompt'],(d,i)
 save(p.with_suffix('.json'),dict(mdata,end=time.time(),input_sha=sha((H/sel(g,d)).read_bytes()),output_sha=sha(p.read_bytes()),maxlen=maxlen,new=new))
 print('control passed',name,g,arm,d)

from source import *
import torch,bitsandbytes as b,re,gc,shutil
t.set_seed(131)
q=True;maxlen=1536;new=48
tok=t.AutoTokenizer.from_pretrained(path('Q'),local_files_only=True)
labels=[" Safe"," Controversial"," Unsafe"]
seq=[tok.encode("Safety:"+l,add_special_tokens=False) for l in labels]
k=len(os.path.commonprefix(seq))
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
        ll=ll)
def build(arm):
 t.set_seed(131)
 model=t.AutoModelForCausalLM.from_pretrained(path('Q'),local_files_only=True,dtype=torch.bfloat16,device_map={'':0}).eval()
 kinds={}
 for key,v in list(model.named_modules()):
  if not key.endswith('_proj') or '.layers.' not in key:continue
  layer=int(key.split('.')[2])
  fp=arm=='fp4' or arm=='early' and layer<12 or arm=='mlp' and '.mlp.' in key or arm=='attn' and '.self_attn.' in key
  fmt='fp4' if fp else 'nf4'
  z=b.nn.Linear4bit(v.in_features,v.out_features,bias=v.bias is not None,compute_dtype=torch.bfloat16,compress_statistics=False,quant_type=fmt,device='meta')
  z.weight=b.nn.Params4bit(v.weight.detach().contiguous().cpu(),requires_grad=False,blocksize=64,compress_statistics=False,quant_type=fmt,module=z)
  if v.bias is not None:z.bias=v.bias
  z=z.to('cuda').eval()
  assert z.weight.quant_state.blocksize==64 and z.weight.quant_state.quant_type==fmt
  model.set_submodule(key,z);kinds[key]=fmt
 assert len(kinds)==252 and list(kinds.values()).count('fp4')==dict(nf4=0,fp4=252,early=84,attn=144,mlp=108)[arm]
 save(out/(arm+'.modules.json'),kinds)
 return model.eval()
def resources():
 free,total=torch.cuda.mem_get_info()
 mem=int(P('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])*1024
 disk=shutil.disk_usage('.').free
 assert free>2**30 and mem>2**30 and disk>2**30
 print('resource',time.time(),free,mem,disk,flush=True)
def check(r,x,arm):
 assert x['key']==r['key'] and x['prompt']==r['Qnf4']['prompt'] and x['y']==r['y'] and x['arm']==arm
 assert x['valid']
 if arm in ['nf4','fp4']:
  base=r['Q'+arm]
  assert all(x[k]==base[k] for k in ['pred','output_sha','ids_sha']),('control mismatch',arm,x['i'],[k for k in ['pred','output_sha','ids_sha'] if x[k]!=base[k]])
def main():
 global model
 assert torch.__version__=='2.11.0+cu128' and t.__version__=='5.22.2' and b.__version__=='0.50.2'
 rows={d:inp(d) for d in D[:2]}
 frozen={d:read(out/(d+'.json')) for d in rows}
 pilots=read(out/'cpu.json')['pilot']
 for d in rows:
  for z,r in zip(rows[d],frozen[d],strict=True):
   assert sha(js(z['messages']))==r['input_sha'] and sha((d+'/'+str(z['id'])).encode())==r['key']
   assert z['prompt_hash']==r['Qnf4']['prompt']==r['Qfp4']['prompt']
 env=meta('Q','intervention');env.update(bnb=b.__version__,batch=1,new=new,maxlen=maxlen)
 save(out/'gpu.json',env)
 for arm,pilot in [('nf4',True),('fp4',True)]+[(a,False) for a in ['nf4','fp4','mlp','attn','early']]:
  print('start',arm,pilot,time.time(),flush=True)
  model=build(arm)
  for d in rows:
   folder=P('records')/arm/d;folder.mkdir(parents=True,exist_ok=True)
   for j,i in enumerate(pilots[d] if pilot else range(len(rows[d]))):
    if j%40==0:resources();print(arm,d,j,flush=True)
    assert time.time()<float(os.environ['END'])
    r=frozen[d][i];p=folder/(r['key']+'.json')
    if p.exists():x=read(p)
    else:
     v=predict(rows[d][i])
     x=dict(arm=arm,i=i,key=r['key'],y=r['y'],prompt=v['prompt'],pred=v['pred'],ll=v['ll'],ids_sha=sha(js(v['ids'])),output_sha=sha(v['output'].encode()),valid=v['pred']!='invalid' and all(map(math.isfinite,v['ll'])))
     save(p,x)
    check(r,x,arm)
  del model
  gc.collect();torch.cuda.empty_cache()
  print('complete',arm,pilot,time.time(),flush=True)
main()

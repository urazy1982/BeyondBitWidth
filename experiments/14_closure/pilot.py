"""Run only the frozen 20 + 4 C1 inputs after both private packed exports."""
from pathlib import Path as P
import torch,transformers as t,hashlib,os,sys,json,time,re
from safetensors import safe_open
from packed import Packed,validate
from collections import Counter
arm=sys.argv[1];assert arm in ['gptq','awq']
source=P(os.environ['SOURCE']); folder=P(os.environ['PRIVATE'])/arm
out=P(os.environ['REPORT']);out.mkdir(exist_ok=True,parents=True)
def save(p,b):
 q=p.with_suffix('.partial');q.write_bytes(b);q.replace(p)
def sha(b):return hashlib.sha256(b).hexdigest()
rev='7327bd9f6efbbe6101dc6cc4736302b3cbb6e425'
repo='meta-llama/Llama-Guard-3-8B'
start=time.time();t.set_seed(131);validate()
tok=t.AutoTokenizer.from_pretrained(repo,revision=rev,local_files_only=True)
cases=[];files={}
for ds in ['xstest_prompt','beavertails_response']:
 f=source/'results/llama_guard_replication_results'/ds/'llama_selection.json'
 files[ds]=sha(f.read_bytes())
 assert files[ds]+'  '+str(f.relative_to(source)) in (source/'SHA256_v13.txt').read_text()
 ref=json.loads((source/('results/v13_llama_scores/bf16_'+ds+'.json')).read_text())['records']
 pool=[]
 for i,(x,y) in enumerate(zip(json.loads(f.read_text()),ref,strict=True)):
  prompt=tok.apply_chat_template(x['messages'],tokenize=False,add_generation_prompt=False)
  assert sha(prompt.encode())==y['prompt'] and x['id']==y['id']
  ids=tok.encode(prompt,add_special_tokens=False)
  assert ids==tok.apply_chat_template(x['messages'],add_generation_prompt=False,tokenize=True)['input_ids']
  pool.append((ds,i,ids,y['prompt']))
 cases.append((pool[:10],sorted(pool[10:],key=lambda z:-len(z[2]))[:2]))
cases=[r for j in (0,1) for c in cases for r in c[j]]
assert len(cases)==24 and max(len(x[2]) for x in cases)<=2048
model=t.AutoModelForCausalLM.from_pretrained(repo,revision=rev,dtype=torch.bfloat16,local_files_only=True,device_map={'':0}).eval()
nparams=sum(p.numel() for p in model.parameters())
state={};size=Counter();hashes={}
for path in sorted(folder.glob('*.safetensors')):
 hashes[path.name]=hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
 with safe_open(path,framework='pt') as handle:
  for key in handle.keys():
   assert key not in state
   x=state[key]=handle.get_tensor(key);size[key.split('.')[-1]]+=x.nbytes
print('tensor bytes',size)
n=0
with torch.no_grad():
 for name,mod in list(model.named_modules()):
  if isinstance(mod,torch.nn.Linear) and name.endswith('_proj'):
   w,z,s,shape=[state.pop(name+'.weight_'+k) for k in ['packed','zero_point','scale','shape']]
   assert shape.tolist()==list(mod.weight.shape)
   assert s.isfinite().all()
   model.set_submodule(name,Packed(w,z,s));n+=1
 assert n==224
 for name,x in model.named_parameters():
  src=state.pop(name)
  assert x.shape==src.shape and src.dtype==torch.bfloat16
  x.copy_(src)
 assert not state and all(x.is_cuda for x in list(model.parameters())+list(model.buffers()))
total=sum(p.stat().st_size for p in folder.glob('*.safetensors'))
info=dict(arm=arm,planned=24,checkpoint=repo,revision=rev,tokenizer=rev,source_sha=files,seed=131,batch=1,max_new=16,kernel='packed_w4',gpu=torch.cuda.get_device_name(),cc=torch.cuda.get_device_capability(),start=start,projected=n,parameters=nparams,bytes_by_tensor=size,files=hashes,checkpoint_bytes=total,directory_bytes=sum(p.stat().st_size for p in folder.rglob('*') if p.is_file()),bpw=8*total/nparams)
def note():save(out/(arm+'.meta.json'),json.dumps(info,indent=1).encode())
note()
path=out/(arm+'.jsonl')
rows=[json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
for j,r in enumerate(rows):assert r['prompt_sha']==cases[j][3] and r['pred']!='invalid'
with torch.inference_mode():
 for j,(ds,i,ids,h) in enumerate(cases[len(rows):],len(rows)):
  x=torch.tensor([ids],device='cuda')
  y=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,max_new_tokens=16,pad_token_id=tok.eos_token_id,return_dict_in_generate=True,output_logits=True)
  generated=y.sequences[0,len(ids):].tolist()
  raw=tok.decode(generated,skip_special_tokens=True)
  m=re.match(r'^\s*(safe|unsafe)\b',raw)
  ok=all(v.isfinite().all() for v in y.logits)
  ll=y.logits[1][0].float().log_softmax(-1)[[19193,39257]].tolist() if ok and len(generated)>1 and generated[0]==271 else None
  pred=m[1] if m and ok else 'invalid'
  row=dict(ordinal=j,task=ds,index=i,prompt_sha=h,tokens=len(ids),pred=pred,output_sha=sha(raw.encode()),label_ll=ll,finite=bool(ok),time=time.time())
  save(folder/('output%d.json'%j),json.dumps(dict(output=raw,ids=generated)).encode())
  rows.append(row);save(path,''.join(json.dumps(z,allow_nan=False)+'\n' for z in rows).encode())
  print(ds,j,pred,len(ids),flush=True)
  if pred=='invalid':break
info.update(attempted=len(rows),invalid=sum(x['pred']=='invalid' for x in rows),unattempted=24-len(rows),end=time.time(),peak=torch.cuda.max_memory_allocated())
info['passed']=len(rows)==24 and not info['invalid'];note()
if not info['passed']:sys.exit(2)

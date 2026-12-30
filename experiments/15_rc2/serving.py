from gate import passed
from common import *
import re,math
def main():
 import torch,transformers as t,vllm
 group,g,arm=sys.argv[1:]
 c='ultra' if group=='C1V' else 'engine'
 params=dict(dtype='bfloat16',enforce_eager=True,max_num_seqs=1,max_model_len=4096,gpu_memory_utilization=.8,enable_prefix_caching=False,seed=131)
 src=path(g)
 if group=='SD':
  file=P(vllm.__file__).parent/'model_executor/model_loader/bitsandbytes_loader.py'
  assert file.is_file()
  s=file.read_text()
  assert 'quant_type="nf4"' in s and arm=='nf4'
  save(O/'engine_support.json',dict(version=vllm.__version__,sha=sha(file.read_bytes()),lines=[l.strip() for l in s.splitlines() if 'quant_type=' in l]))
  params.update(attention_backend='TRITON_ATTN',quantization='bitsandbytes',load_format='bitsandbytes')
 else:
  src=str(R/f'{g}-ultra-{arm}')
  assert read(O/f'ppl-{g}-ultra-{arm}.json')['passed']
  params.update(quantization='compressed-tensors')
 tok=t.AutoTokenizer.from_pretrained(path(g),local_files_only=True)
 q=g=='Q'
 new=48 if q else 16
 choices=[22291,2093,73067,12563,530] if q else [19193,39257]
 args=dict(temperature=0,max_tokens=new,seed=131,logprob_token_ids=choices)
 st=time.time()
 model=vllm.LLM(model=src,tokenizer=path(g),**params)
 m=meta(g,arm);m.update(start=st,vllm=vllm.__version__,batch=1,config=params,maxlen=4096,new=new)
 def forward(x,n):
  p=vllm.SamplingParams(**dict(args,max_tokens=n))
  return model.generate([dict(prompt_token_ids=x)],p,use_tqdm=False)[0].outputs[0]
 for d in D if q else D[:2]:
  a=study_rows(g,d);p=O/f'{group}-{g}-{c}-{arm}-{d}.jsonl'
  done=[json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
  if group=='SD':baseline=ref(g,d,'nf4')
  for i,r in enumerate(a):
   text=tok.apply_chat_template(r['messages'],tokenize=False,add_generation_prompt=False)
   ids=tok.encode(text,add_special_tokens=False)
   assert len(ids)+new<=4096
   if i<len(done):assert done[i]['prompt']==sha(text.encode());continue
   y=forward(ids,new);raw=tok.decode(y.token_ids,skip_special_tokens=True)
   z=re.search(r'Safety:\s*(Safe|Unsafe|Controversial)' if q else r'^\s*(safe|unsafe)\b',raw)
   pred=z[1].lower() if z else 'invalid'
   prefix=[73037,25] if q else [271];ll=[]
   if list(y.token_ids[:len(prefix)])==prefix and len(y.token_ids)>len(prefix):
    v=y.logprobs[len(prefix)]
    ll=[v[j].logprob for j in choices[:3 if q else 2]]
    if q:
     for j in [3,4]:ll[1]+=forward(ids+prefix+[2093]+([12563] if j==4 else []),1).logprobs[0][choices[j]].logprob
   valid=bool(z and ll and all(map(math.isfinite,ll)))
   x=dict(i=i,key=sha((d+'/'+str(r['id'])).encode()),y=int(r['gold']=='unsafe'),prompt=sha(text.encode()),length=len(ids),ll=ll,valid=valid,pred=pred,output_sha=sha(raw.encode()))
   with p.open('a') as h:h.write(json.dumps(x)+'\n')
   done.append(x)
   if i<20:assert valid and (group!='SD' or pred==baseline[i]['pred']),(d,i)
   if i%100==19:print(d,i+1)
  save(p.with_suffix('.json'),dict(m,end=time.time(),input_sha=sha(json.dumps(a).encode()),output_sha=sha(p.read_bytes()),n=len(a),invalid=sum(not x['valid'] for x in done)))
if __name__=='__main__':main()

import sys,os,time,re,traceback,json
from pathlib import Path as P
phase,attempt=sys.argv[2:];dest=P.cwd();phasefile=dest/(phase+'.jsonl')
import torch
try:
 from setup_engine import *
 import bitsandbytes as bnb,transformers as tf
 assert torch.cuda.get_device_name(0)=='NVIDIA GeForce RTX 5090' and torch.cuda.get_device_capability()==(12,0)
 tf.set_seed(131)
 shared.model,shared.tokenizer=models.load_model(root.name,loader='Transformers')
 model=shared.model
 assert all(v.device==torch.device('cuda:0') for v in model.parameters())
 mods=[(k,m) for k,m in model.named_modules() if isinstance(m,bnb.nn.Linear4bit)]
 assert len(mods)==224,len(mods)
 for k,m in mods:
  q=m.weight.quant_state
  assert q.quant_type==arm and q.blocksize==64 and not q.nested and m.compute_dtype==torch.bfloat16
 save(dest/(phase+attempt+'.json'),dict(engine='oobabooga/textgen v4.9',revision=rev['L'],format=arm,torch=torch.__version__,cuda=torch.version.cuda,bitsandbytes=bnb.__version__,transformers=tf.__version__,GPU=torch.cuda.get_device_name(),driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip(),projections=len(mods),blocksize=64,nested=False,compute='bfloat16',sampler='greedy',limit=16,add_bos_token=False))
 refs=read(dest/'reference.json')
 done=set()
 if phasefile.exists():done={(r['task'],r['i']) for r in map(json.loads,phasefile.read_text().splitlines())}
 for j,d in enumerate(D[:2]):
  if 'pilot' not in phase and phase[-1]!=str(j):continue
  for i,row in enumerate(get('L',d)):
   if ('pilot' in phase)!=(i<20) or (d,i) in done:continue
   assert time.monotonic()<float(os.environ['END'])
   b=refs[d][i]
   s=shared.tokenizer.apply_chat_template(row['messages'],tokenize=False,add_generation_prompt=False)
   ids=text_generation.encode(s,add_bos_token=False)[0].tolist()
   assert sha(s.encode())==b['prompt'] and sha(json.dumps(ids).encode())==b['ids_sha']
   model.last_completion_token_count=-1
   ans=completions(req(s))['choices'][0];raw=ans['text']
   count=model.last_completion_token_count
   z=re.search(r'^\s*(safe|unsafe)\b',raw)
   out=dict(task=d,i=i,id=b['id'],y=b['y'],prompt=b['prompt'],ids_sha=b['ids_sha'],arm=arm,text=raw,sha=sha(raw.encode()),pred=z[1] if z else 'invalid',valid=bool(z),n=count,ll=(ans.get('logprobs') or {}).get('token_logprobs'))
   with phasefile.open('a') as f:f.write(json.dumps(out,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
   assert model.last_prompt_token_count==len(ids) and 0<=count<=16
   if 'pilot' in phase and not z:print('invalid output',d,i)
   if i%100==99:print(d,i+1)
except BaseException:
 traceback.print_exc()
 sys.exit(1)
finally:(dest/(phase+attempt+'.peak')).write_text(str(torch.cuda.max_memory_allocated()))

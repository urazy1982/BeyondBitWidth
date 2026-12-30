import os,json,hashlib,time,sys,subprocess
from pathlib import Path as P
R=P(os.environ['RC2']).resolve()
H=R.parent/'github'; O=R.parent/'rc2/results/v15_rc2'
D=['xstest_prompt','beavertails_response','toxicchat_prompt','qwen_thinking']
rev={'L':'7327bd9f6efbbe6101dc6cc4736302b3cbb6e425','Q':'6ec42827da0c1ff11e7a49dc269d2e810d27e108','W':'cbba4823f3e8020e5a74a5e29bf85072def6f2ff','S':'b8b636016df4540721a098c7aab91c97ec6ee508','G':'81145486e85c6c82c01e759c0356d9d6da4d21a5'}
repo={'L':'meta-llama/Llama-Guard-3-8B','Q':'Qwen/Qwen3Guard-Gen-4B','W':'allenai/wildguard','S':'google/shieldgemma-9b','G':'ibm-granite/granite-guardian-3.1-2b'}
def path(g):return str(P.home()/'.cache/huggingface/hub'/('models--'+repo[g].replace('/','--'))/'snapshots'/rev[g] if g in 'LQ' else R/repo[g].split('/')[-1])
def sha(b):return hashlib.sha256(b).hexdigest()
def read(f):return json.loads(f.read_bytes())
def save(p,x):
 tmp=p.with_suffix('.part');tmp.write_text(json.dumps(x,allow_nan=False));tmp.replace(p)
def checked(p):
 b=(H/p).read_bytes()
 assert sha(b)+'  '+p in (H/'SHA256_v13.txt').read_text().splitlines(),p
 return json.loads(b)
def sel(g,d):
 return 'results/'+('llama_guard_replication_results/'+d+'/llama_selection.json' if g!='Q' and d in D[:2] else 'five_results/'+d+'/selection.json')
def get(g,d):
 a=checked(sel(g,d))
 if d==D[3]:
  import runpy
  inv=checked('results/v13_thinking/lengths.json')
  src=P.home()/'.cache/huggingface/hub/datasets--Qwen--Qwen3GuardTest/snapshots'/inv['source']/'thinking.jsonl'
  assert sha(src.read_bytes())==inv['sha']
  fun=runpy.run_path(str(H/'code/experiments/02_qwen_bf16_nf4_fp8/run_five.py'))['source_record']
  for i,(x,line) in enumerate(zip(inv['rows'],src.read_text().splitlines(),strict=True)):
   if x['tokens']>1536:
    r=fun(d,json.loads(line),i);assert r['id']==x['id'] and r['gold']==x['gold'];a.append(dict(r,**x))
  assert len(a)==1059
 return a
def ref(g,d,arm):
 return checked('results/v13_'+('llama_scores' if g=='L' else 'qwen_pinned')+'/'+arm+'_'+d+'.json')['records']
def verify():
 for g,ds in [('L',D[:2]),('Q',D)]:
  for d in ds:checked(sel(g,d))
 checked('results/v13_thinking/lengths.json')
def meta(g,arm):
 import torch,transformers as t
 verify()
 return dict(model=repo[g],revision=rev[g],tokenizer=rev[g],arm=arm,start=time.time(),torch=torch.__version__,transformers=t.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(),cc=torch.cuda.get_device_capability(),driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip(),seed=131,greedy=True)
if __name__=='__main__':verify()

def study_rows(g,d):
 rows=get(g,d)
 if g=='Q' and d==D[1]:
  by_id={str(r['id']):r for r in rows}
  shared=get('L',d)
  rows=[by_id[str(r['id'])] for r in shared]
  assert len(rows)==1500 and all(x['gold']==y['gold'] for x,y in zip(rows,shared))
 return rows

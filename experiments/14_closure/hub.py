"""Collect public metadata only, without credentials or remote code execution."""
from pathlib import Path
import datetime,json,hashlib,subprocess,concurrent.futures,sys,re
root=Path('results/v15_audit')
def fetch(x):
 u='https://huggingface.co/'+x['id']+'/resolve/'+x['sha']+'/config.json'
 a=dict(model=x['id'],revision=x['sha'],downloads=x.get('downloads'),signals=[w for w in ['gguf','gptq','awq','bitsandbytes','bnb','fp4','nf4'] if w in (' '.join([x['id']]+x['tags'])).lower()])
 if x['gated']:return dict(a,state='gated')
 if not any(i['rfilename']=='config.json' for i in x.get('siblings',[])):return dict(a,state='no_config_listed')
 r=subprocess.run(['curl','-sL','-w','%{http_code}','--max-filesize','2000000','--max-time','14',u],capture_output=True)
 status=r.stdout[-3:].decode(errors='ignore')
 if r.returncode or status!='200':return dict(a,state='failed',status=status,exit=r.returncode)
 try:
  c=json.loads(r.stdout[:-3]);q=c.get('quantization_config') or {}
  typ=q.get('bnb_4bit_quant_type');m=q.get('quant_method')
  return dict(a,state='no_quantization_config' if not q else 'specified' if m or typ else 'unknown_method',method=m,bnb_type=typ,config_sha256=hashlib.sha256(r.stdout[:-3]).hexdigest())
 except Exception:return dict(a,state='malformed')
if __name__=='__main__':
 src=Path(sys.argv[1]);stamp=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
 for f,org in [('Llama-Guard-3','meta-llama'),('Qwen3Guard','Qwen')]:
  meta=json.loads((src/(f+'.meta')).read_text());raw=(src/(f+'.raw')).read_bytes()
  assert hashlib.sha256(raw).hexdigest()==meta['sha256'] and not meta['pagination']
  xs=json.loads(raw); assert len({x['id'] for x in xs})==len(xs)
  include=[x for x in xs if not x['private'] and x['author']!=org]
  assert all(re.fullmatch('[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+',x['id']) and re.fullmatch('[0-9a-f]{40}',x['sha']) for x in include)
  t=stamp()
  with concurrent.futures.ThreadPoolExecutor(4) as e:rows=list(e.map(fetch,include))
  (root/(f+'.json')).write_text(json.dumps(dict(query=meta,excluded=[x['id'] for x in xs if x not in include],start=t,end=stamp(),rows=rows),indent=1))

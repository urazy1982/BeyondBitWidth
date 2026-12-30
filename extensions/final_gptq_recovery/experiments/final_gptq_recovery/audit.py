from common import *
from decimal import Decimal
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
if __name__=='__main__':
 root=P(path('L')); h={}
 for p in root.iterdir():
  if p.is_file():
   a=digest(p); b=p.readlink().name
   if len(b)==64:assert a==b,(p.name,a,b)
   elif len(b)==40:assert hashlib.sha1(b'blob '+str(p.stat().st_size).encode()+b'\0'+p.read_bytes()).hexdigest()==b
   h[p.name]=a
 for arm in ['gptq','awq']:
  s='L-ultra-'+arm
  for p in (R/s).iterdir():
   if p.is_file():h[s+'/'+p.name]=digest(p)
  assert h[s+'/model.safetensors']==read(O/(s+'.json'))['sha']
 for d in D[:2]:
  rows=get('L',d);h[sel('L',d)]=digest(H/sel('L',d))
  for stem in ['pilotOnly-L-ultra-gptq-','C1-L-ultra-awq-']:
   p=O/(stem+d+'.jsonl');assert digest(p)==read(p.with_suffix('.json'))['output_sha']
   h[p.name]=digest(p)
   for i,line in enumerate(p.read_text().splitlines()):
    v=json.loads(line);assert v['key']==sha((d+'/'+str(rows[i]['id'])).encode()) and v['y']==int(rows[i]['gold']=='unsafe')
 for s in ['ref-bf16','ultra-gptq','ultra-awq']:
  p=O/('ppl-L-'+s+'.jsonl');assert digest(p)==read(p.with_suffix('.json'))['output_sha'];h[p.name]=digest(p)
 w=read(R/'wikiL.json');assert len(w)==128 and [sha(json.dumps(v).encode()) for v in w]==read(O/'wikiL.json')['windows']
 h['wikiL.json']=digest(R/'wikiL.json')
 for s in ['model','evaluate','layer_one','bounded','common']:h[s+'.py']=digest(P(os.environ['PYTHONPATH'])/(s+'.py'))
 save(P('audit.json'),dict(hashes=h,revision=rev['L'],gate=str(Decimal(str(read(O/'ppl-L-ref-bf16.json')['ppl']))*Decimal('1.15'))))
 print('audit pass')

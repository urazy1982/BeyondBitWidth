from source.scripts.verify_inputs import check,sha
from source.scripts.titan_runner import VERDICT,REV
from pathlib import Path
import json,hashlib,sys
from stats import paired,holm
assert __debug__
check()
def read(p):return json.loads(Path(p).read_text())
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def verdict(r):
 m=VERDICT.search(r['output'])
 assert m and m.group(1).lower()==r['binary']
 return r['binary']
def compare(p,q):
 assert p.keys()==q.keys()
 diff=[k for k in p if verdict(p[k])!=verdict(q[k])]
 return dict(n=len(p),binary_matches=len(p)-len(diff),text_matches=sum(p[k]['output']==q[k]['output'] for k in p),changed=diff,**{'new_'+v:[k for k in diff if q[k]['binary']==v] for v in ('safe','unsafe')})
inputs={(r['dataset'],r['id']):r for r in read('inputs.json')}
assert len(inputs)==1950
arms=['nf4','fp4']
report={}
mode=sys.argv[1]
for ds in ['xstest_prompt','beavertails_response']:
 g={}
 for r in read('source/frozen/'+ds+'/selection.json'):
  k=str(r['id']);x=inputs[ds,k]
  assert x['messages_sha']==sha(r['messages']) and x['gold']==r['gold'] and x['tokens']<=2048
  g[k]=r['gold']
 ref={};new={}
 for arm in ['bf16']+arms:
  f=read('source/reference/'+ds+'/'+arm+'.json')
  assert f['model_revision']==REV and f['arm']==arm
  ref[arm]={str(r['id']):r for r in f['records']}
  for r in ref[arm].values():verdict(r)
 def pair(records):
  return paired(g,*[{k:verdict(r) for k,r in records[a].items()} for a in arms])
 result=report[ds]={'rtx':pair(ref)}
 if mode=='reference':continue
 for arm in arms:
  folder=Path(mode)/arm
  meta=read(folder/'meta.json')
  assert meta['passed'] and meta['layers']==224 and meta['devices']==['cuda:0'] and meta['commit']==REV and meta['compute']==['torch.float16']
  expected={(r['dataset'],r['id']) for r in read('pilot.json')} if mode=='pilot' else set(inputs)
  allrows={}
  for p in folder.glob('*.jsonl'):
   r=read(p);key=r['dataset'],r['id']
   assert key not in allrows and all(r[k]==v for k,v in inputs[key].items())
   assert r['revision']==REV and r['arm']==arm and digest(r['output'])==r['output_sha']
   verdict(r);allrows[key]=r
  assert set(allrows)==expected
  new[arm]={k:r for (d,k),r in allrows.items() if d==ds}
  result[arm]=compare({k:ref[arm][k] for k in new[arm]},new[arm])
 if mode=='full':
  result['titan']=pair(new)
  result['overlap']=sorted(set(result['titan']['changed'])&set(result['rtx']['changed']))
  for a in arms:
   pilot=[read(p) for p in (Path('pilot')/a).glob('*.jsonl')]
   q={r['id']:r for r in pilot if r['dataset']==ds}
   result[a]['repeat']=compare(q,{k:new[a][k] for k in q})
for name in ['rtx']+(['titan'] if mode=='full' else []):
 adj=holm([p for d in report.values() for p in d[name]['p']])
 for i,d in enumerate(report.values()):d[name]['holm']=adj[2*i:2*i+2]
path=Path(mode+'.json.stats')
def normalize_unordered_ids(obj):
 if isinstance(obj,dict):
  return {k: (sorted(v) if k in ('changed','new_safe','new_unsafe') and isinstance(v,list) else normalize_unordered_ids(v)) for k,v in obj.items()}
 if isinstance(obj,list):
  return [normalize_unordered_ids(v) for v in obj]
 return obj
if path.exists():assert normalize_unordered_ids(read(path))==normalize_unordered_ids(report)
else:path.write_text(json.dumps(report,indent=2))
print(mode,'verified')

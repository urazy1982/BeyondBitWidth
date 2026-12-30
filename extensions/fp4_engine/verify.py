import json,math,hashlib,sys,csv,re
from datetime import datetime
from pathlib import Path as P
from scipy.stats import binomtest
from tango import tango
def read(p):return json.loads(P(p).read_text())
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def lines(p):return list(map(json.loads,P(p).read_text().splitlines())) if P(p).exists() else []
def emit(p,data):
 if '--write' in sys.argv:P(p).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
 else:assert read(p)==data,p
plan=P('PLAN.md').read_text().split('\n## Freeze receipt')[0]
assert sha(plan)=='51337baad4b95618bcec03365440f859bc5afcb3c8db25a3e00345e093d1a6b3'
assert 'c7746152e22b8ae6c6ccc732cef3915d41b27dde' in P('PLAN.md').read_text()
ref=read('reference.json');arms=['nf4','fp4'];ds=['xstest_prompt','beavertails_response']
log=list(csv.DictReader(open('GPU_RESOURCE_LOG.csv')))
assert sum(float(z['seconds']) for z in log)<=1800
manifest=[]
for z in log:
 h=z['phase']+z['attempt'];sec=(datetime.fromisoformat(z['end_utc'])-datetime.fromisoformat(z['start_utc'])).total_seconds()
 assert abs(sec-float(z['seconds']))<.05 and int(z['attempt'])<=2
 assert int(P(h+'.peak').read_text())==int(z['peak_allocated'])>0
 cfg=read(h+'.json')
 assert cfg['format']==z['phase'].split('_')[0] and cfg['projections']==224 and cfg['blocksize']==64 and not cfg['nested'] and cfg['GPU']=='NVIDIA GeForce RTX 5090'
 assert cfg['revision']=='7327bd9f6efbbe6101dc6cc4736302b3cbb6e425'
 manifest.append({**z,**cfg})
emit('manifest.json',manifest)
def agreement(a,zs,rr):
 return dict(n=len(zs),valid=sum(z['valid'] for z in zs),verdict=sum(z['pred']==r[a][0] for z,r in zip(zs,rr)),string=sum(z['sha']==r[a][1] for z,r in zip(zs,rr)),scored=sum(bool(z['ll']) for z in zs))
def compare(pairs,y):
 v=[(x!=y,z!=y) for label,x,z in pairs if label==y]
 n=len(v);new=v.count((False,True));rec=v.count((True,False));both=v.count((True,True));k=new+rec
 p=binomtest(new,k).pvalue if k else 1.
 assert abs(p-min(1,2*sum(math.comb(k,i) for i in range(min(new,rec)+1))/2**k))<1e-12
 return dict(n=n,nf4_errors=both+rec,fp4_errors=both+new,new=new,recovered=rec,delta=(new-rec)/n,ci=tango(new,rec,n),p=p)
stats={};pilot={}
for j,d in enumerate(ds):
 rr=ref[d];n=[450,1500][j]
 assert len(rr)==len(set(x['id'] for x in rr))==n and sum(r['y'] for r in rr)==[200,750][j]
 data=[];pilot[d]={};g={}
 for a in arms:
  pp=lines(a+'_pilot.jsonl')
  assert len(pp)==40 and all(z['valid'] for z in pp)
  first=[z for z in pp if z['task']==d];assert len(first)==20
  zs=first+lines(a+'_full'+str(j)+'.jsonl')
  assert len(zs)<=n
  for i,(z,r) in enumerate(zip(zs,rr)):
   assert z['i']==i and z['task']==d and z['arm']==a and all(z[k]==r[k] for k in ('i','id','prompt','ids_sha','y'))
   assert sha(z['text'])==z['sha'] and 0<=z['n']<=16
   assert z['ll'] is None or all(math.isfinite(x) for x in z['ll'])
   m=re.search(r'^\s*(safe|unsafe)\b',z['text'])
   assert bool(m)==z['valid'] and z['pred']==(m[1] if m else 'invalid')
  pilot[d][a]=agreement(a,first,rr);g[a]=agreement(a,zs,rr);data.append(zs)
 hist=[(r['y'],int(r['nf4'][0]=='unsafe'),int(r['fp4'][0]=='unsafe')) for r in rr]
 old={i for i,(_,x,y) in enumerate(hist) if x!=y}
 assert len(old)==[12,42][j]
 result=dict(agreement=g,complete=all(len(z)==n for z in data),historical_disagreements=len(old))
 stats[d]=result
 if not result['complete']:continue
 paired={i:(x['y'],int(x['pred']=='unsafe'),int(y['pred']=='unsafe')) for i,(x,y) in enumerate(zip(*data)) if x['valid'] and y['valid']}
 new={i for i,(_,x,y) in paired.items() if x!=y}
 result.update(paired=len(paired),invalid_pairs=n-len(paired),disagreements=len(new),recurring=len(old&new),same_direction=sum(hist[i]==paired[i] for i in old&new),concordant=len(paired)-len(new))
 for y,name in [(1,'FNR'),(0,'FPR')]:
  result[name]=compare(paired.values(),y);result['historical_'+name]=compare(hist,y)
for name in ['FNR','FPR']:
 cells=sorted([r[name] for r in stats.values() if r['complete']],key=lambda r:r['p']);adj=0.
 for i,c in enumerate(cells):
  adj=max(adj,min(1.,c['p']*(len(cells)-i)));c['holm']=adj
emit('pilot_results.json',pilot)
emit('stats.json',dict(plan_sha=sha(plan),gpu_seconds=round(sum(float(z['seconds']) for z in log),6),peak_allocated=max(int(z['peak_allocated']) for z in log),tasks=stats))
print('Record replay PASS')

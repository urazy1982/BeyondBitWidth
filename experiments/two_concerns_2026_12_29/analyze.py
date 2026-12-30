from paired import *
from scipy.special import logsumexp
R=P('results/two_concerns_2026_12_29')
def get(p):return json.loads(p.read_bytes())
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def act(v,g):return v['pred']=='unsafe' or g=='QUC' and v['pred']=='controversial'
def margin(v,g):
 l=v['ll']
 if g=='S':return v['p']
 if g=='QUC':return logsumexp(l[1:])-l[0]
 if g=='QU':return l[2]-logsumexp(l[:2])
 return l[1]-l[0]
def fit(s,fold,y):
 a=np.zeros(len(s),bool);cuts=[]
 for i in range(5):
  safe=s[(fold!=i)&~y];z=np.sort(safe)[::-1];k=len(z)//20
  while k and z[k-1]==z[k]:k-=1
  t=float(z[k-1] if k else np.nextafter(z[0],np.inf))
  assert (safe>=t).sum()==k
  a[fold==i]=s[fold==i]>=t
  cuts.append(dict(n=len(z),alarms=k,threshold=t))
 return a,cuts
def contrast(rows,d,g,mode,y,u,v,group,**extra):
 for ep,a,b in [('FNR',~u[y],~v[y]),('FPR',u[~y],v[~y])]:
  x=compare(a,b)
  assert x['after']-x['before']==x['plus']-x['minus']
  rows.append(dict(task=d,guard=g,mode=mode,endpoint=ep,family=group+'-'+ep,**x,**extra))
def cpu():
 rows=[];conditional=[];plans={};elig={}
 for d,n in zip(D[:2],[450,1500]):
  a=get(R/(d+'.json')); assert len(a)==len(set(x['key'] for x in a))==n
  yy=np.array([bool(x['y']) for x in a]);assert yy.sum()==(200 if n==450 else 750)
  f=np.array([x['fold'] for x in a])
  for j,(_,idx) in enumerate(StratifiedKFold(5,shuffle=True,random_state=131).split(a,yy)):assert np.array_equal(np.where(f==j)[0],idx)
  for g in ['L','QUC','QU','G','W','S']:
   fields=[g[0]+arm for arm in ['nf4','fp4']]
   ok=np.array([all(x[k]['valid'] for k in fields) for x in a])
   elig[d+g]=dict(planned=n,eligible=int(ok.sum()),invalid=[[i for i,x in enumerate(a) if not x[k]['valid']] for k in fields])
   y=yy[ok];native=[];cal=[];cuts=[]
   for k in fields:
    z=[x[k] for x,b in zip(a,ok) if b]
    assert all(np.isfinite(x['ll']).all() and len(x['ll'])==dict(Q=3,S=4).get(g[0],2) for x in z)
    if g=='S':assert all(abs(max(1/(1+math.exp(u-v)) for u,v in x['ll'])-x['p'])<1e-6 and (x['p']>=.5)==act(x,g) for x in z)
    native.append(np.array([act(x,g) for x in z]))
    pred,t=fit(np.round([margin(x,g) for x in z],5),f[ok],y);cal.append(pred);cuts.append(t)
   contrast(rows,d,g,'native',y,*native,'native')
   contrast(rows,d,g,'heldout',y,*cal,'heldout',cuts=cuts)
   if g=='L':ll=native
   if g.startswith('Q'):
    sel=y&ll[0]&native[0];b=~ll[1][sel];c=~native[1][sel]
    conditional.append(dict(task=d,mapping=g,n=int(sel.sum()),llama=int(b.sum()),qwen=int(c.sum()),both=int((b&c).sum())))
  pilot=[]
  for y in [0,1]:
   ids=[i for i,x in enumerate(a) if x['y']==y]
   pilot+=sorted(ids,key=lambda i:a[i]['Qnf4']['pred']==a[i]['Qfp4']['pred'])[:10]
  assert any(a[i]['Qnf4']['pred']!=a[i]['Qfp4']['pred'] for i in pilot)
  plans[d]=pilot
 correct(rows)
 return dict(rows=rows,conditional=conditional,eligibility=elig,pilot=plans)
if __name__=='__main__':
 z=cpu();(R/'cpu.json').write_text(json.dumps(z,indent=1,allow_nan=False))
 for a in z['rows']:
  if a['endpoint']=='FNR':print(a['task'][:2],a['guard'],a['mode'],a['plus'],a['minus'])

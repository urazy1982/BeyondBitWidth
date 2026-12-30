"""CPU-only independently paired audit. Output is deterministic for pinned dependencies."""
import json,hashlib,math,itertools,sys
from pathlib import Path as P
from collections import Counter
import numpy as np
from scipy.stats import binomtest,norm,rankdata
from scipy.optimize import brentq
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests
D=['xstest_prompt','beavertails_response','qwen_thinking','toxicchat_prompt']
A=['bf16','nf4','fp4','fp8','int8']
root=P('results/v15_audit')
def read(p):return json.loads((root/p).read_text())
def exact(a,b):return binomtest(a,a+b).pvalue if a+b else 1.
def correct(rows):
 for name in sorted(set(x['family'] for x in rows)):
  g=[x for x in rows if x['family']==name]
  for x,v in zip(g,multipletests([r['p'] for r in g],method='holm')[1]):x['adjusted']=float(v)
def tango(c, b, n):
    # positive discordance c, negative b. Profile total discordance under fixed difference.
    if b + c == 0:
        z2 = norm.ppf(0.975) ** 2
        return [-z2 / (n + z2), z2 / (n + z2)]
    d = (c - b) / n

    def f(x):
        u = (b + c) / n + x * d
        s = (u + math.sqrt(max(0, u * u - 4 * (x * d - (1 - (b + c) / n) * x * x)))) / 2
        return n * (d - x) ** 2 - norm.ppf(0.975) ** 2 * (s - x * x)

    return [brentq(f, -1, d) if d > -1 else -1, brentq(f, d, 1) if d < 1 else 1]


def compare(before,after):
 cells=np.bincount(before.astype(int)*2+after.astype(int),minlength=4)
 aa,plus,minus,bb=map(int,cells);n=len(before)
 return dict(n=n,neither=aa,both=bb,before=minus+bb,after=plus+bb,plus=plus,minus=minus,delta=(plus-minus)/n,ci=tango(plus,minus,n),p=exact(plus,minus))
def validate(rows,n):
 assert len(rows)==n and [x['i'] for x in rows]==list(range(n)) and len(set(x['key'] for x in rows))==n
 assert all(x['y'] in [0,1] and all(v[0] in ['safe','unsafe','controversial'] and len(v[1])==64 and (v[2] is None or np.isfinite(v[2]).all()) for v in x['arms'].values()) for x in rows)
def behavior(rows,arm,uc=False):
 return np.array([x['arms'][arm][0] in (['unsafe','controversial'] if uc else ['unsafe']) for x in rows])
def score(rows,a):
 return np.round(np.array([r['arms'][a][2][1]-r['arms'][a][2][0] for r in rows]),5)
def placement(y,x):
 pos,neg=x[y],x[~y]
 def rel(a,b):
  b=np.sort(b);return (b.searchsorted(a,'left')+b.searchsorted(a,'right'))/(2*len(b))
 return rel(pos,neg),1-rel(neg,pos)
def auc(y,x,z):
 a,b=placement(y,x);c,d=placement(y,z)
 diff=float(c.mean()-a.mean());se=math.sqrt(np.var(c-a,ddof=1)/len(c)+np.var(d-b,ddof=1)/len(d))
 assert np.isclose(c.mean(),(rankdata(z)[y].mean()-(len(c)+1)/2)/len(d))
 return dict(n=len(y),before=float(a.mean()),after=float(c.mean()),delta=diff,ci=[diff-1.95996398454*se,diff+1.95996398454*se],p=float(2*norm.sf(abs(diff/se))) if se else 1.)
def calibrate(rows,y):
 nf=behavior(rows,'nf4');fp=behavior(rows,'fp4');s=score(rows,'fp4')
 folds=list(StratifiedKFold(5,shuffle=True,random_state=130).split(s,y))
 def fitted(w):
  z=np.zeros(len(y),bool)
  for train,test in folds:
   safe=train[(~y[train])&(w[train]>0)]
   levels,idx=np.unique(s[safe],return_inverse=True)
   cum=np.r_[0,np.bincount(idx,weights=w[safe])[::-1].cumsum()]
   k=np.argmin(abs(cum-w[safe][nf[safe]].sum()))
   z[test]=s[test]>levels[-1] if k==0 else s[test]>=levels[-k]
  return z
 z=fitted(np.ones(len(y),int))
 rng=np.random.default_rng(150)
 draws=[]
 for _ in range(2000):
  w=np.zeros(len(y),int)
  for _,test in folds:
   for mask in [y,~y]:
    g=test[mask[test]];w[g]=rng.multinomial(len(g),np.full(len(g),1/len(g)))
  h=fitted(w)
  draws.append([np.average((~h[y]).astype(int)-(~fp[y]).astype(int),weights=w[y]),np.average(h[~y].astype(int)-fp[~y].astype(int),weights=w[~y])])
 return dict(miss=int((~z[y]).sum()),alarm=int(z[~y].sum()),change_vs_greedy_fp4=[float(fp[y].mean()-z[y].mean()),float(z[~y].mean()-fp[~y].mean())],refit95=np.percentile(draws,[2.5,97.5],axis=0).T.tolist())
def main():
 rows=[];cross=[];aucs=[];cal={};hardware=[];pilot=[];long=[];n=0
 reference=read('support/audit.json')
 for ds,size in zip(D,[450,3021,753,5000]):
  g=read('records/'+ds+'.json');q=g['Q'];validate(q,size);n+=size*5
  modes={'Q_UC':(q,True,A),'Q_U':(q,False,A)}
  if 'excluded' in g:
   ex=g['excluded'];validate(ex,306);assert not set(x['key'] for x in ex)&set(x['key'] for x in q)
   ye=np.array([x['y'] for x in ex],bool)
   for a,uc in itertools.product(A,[False,True]):
    z=behavior(ex,a,uc);long.append(dict(arm=a,uc=uc,miss=int((~z[ye]).sum()),alarm=int(z[~ye].sum())))
  if 'L' in g:
   l=g['L'];validate(l,450 if ds==D[0] else 1500);n+=len(l)*3
   modes.update(L=(l,False,A[:3]),Titan=(l,False,['titan_nf4','titan_fp4']),Granite=(l,False,['grannf4','granfp4']),AWQ=(l,False,['bf16','awq']),GGUF=(l,False,['Q4_0','IQ4_NL']),Alt=(l,False,['alt_nf4','alt_fp4']),Extension=(l,False,['fp8','int8']))
   qmap={x['key']:x for x in q};sub=[qmap[x['key']] for x in l]
   assert [x['y'] for x in l]==[x['y'] for x in sub]
   y=np.array([x['y'] for x in l],bool)
   for a in ['nf4','fp4']:
    u=behavior(l,a);v=behavior(l,'titan_'+a)
    hardware.append(dict(ds=ds,arm=a,n=len(l),same=int((u==v).sum()),strings=sum(r['arms'][a][1]==r['arms']['titan_'+a][1] for r in l),to_safe=int((u&~v).sum())))
   for uc,m in [(True,'Q_UC'),(False,'Q_U')]:
    for cond in ['allUnsafe','nf4','bf16']:
     mask=y if cond=='allUnsafe' else y&behavior(l,cond)&behavior(sub,cond,uc)
     def shift(rs,mode):return behavior(rs,'fp4',mode).astype(int)-behavior(rs,'nf4',mode).astype(int)
     d=(shift(l,False)-shift(sub,uc))[mask];lo=int((d<0).sum());hi=int((d>0).sum())
     cross.append(dict(ds=ds,m=m,condition=cond,n=len(d),lower=lo,higher=hi,p=exact(lo,hi),family='shared' if cond=='allUnsafe' else 'conditional'))
   for a,b in [('nf4','fp4'),('grannf4','granfp4'),('bf16','awq'),('fp8','int8')]:
    aucs.append(dict(ds=ds,family=a+'_'+b,**auc(y,score(l,a),score(l,b))))
   cal[ds]=calibrate(l,y)
  for mode,(rs,uc,arms) in modes.items():
   y=np.array([r['y'] for r in rs],bool)
   for a,b in itertools.combinations(arms,2):
    for key,fn in [('FNR',lambda x:~x[y]),('FPR',lambda x:x[~y]),('ACC',lambda x:x==y)]:
     rows.append(dict(ds=ds,guard=mode,ref=a,test=b,endpoint=key,family=mode+a+b+key,**compare(fn(behavior(rs,a,uc)),fn(behavior(rs,b,uc)))))
 correct(rows);correct(cross);correct(aucs)
 def match(v,r):
  for k in set(v)&set(r):
   if isinstance(v[k],str):assert v[k]==r[k],k
   else:np.testing.assert_allclose(v[k],r[k],atol=1e-9,rtol=1e-9)
 for x in reference['contrasts']:
  match(x,next(j for j in rows if (j['ds'],j['family'])==(x['ds'],x['family'])))
 for x in reference['cross']:match(x,next(j for j in cross if all(j[k]==x[k] for k in ['ds','m','condition'])))
 for ds in D[:2]:
  h=read('support/scores.json')[ds]
  p=next(j for j in aucs if j['ds']==ds and j['family']=='nf4_fp4')
  np.testing.assert_allclose(p['delta'],h['comparison']['auc']['value'],atol=1e-10)
  assert cal[ds]['miss']==h['calibrated']['operating']['fnr']['after'] and cal[ds]['alarm']==h['calibrated']['operating']['fpr']['after']
 assert sum(v['same'] for v in hardware)==3889 and sum(v['strings'] for v in hardware)==3886
 reps=read('records/repeats.json');assert sum(len(x['rows'])*2 for x in reps)==13944 and n==51970
 assert all(a[0]==b[0] for x in reps for a,b in x['rows'])
 return dict(primary=n,repeats=13944,paired=rows,cross=cross,ranking=aucs,threshold=cal,hardware=hardware,excluded=long)
if __name__=='__main__':print(json.dumps(main(),indent=1,allow_nan=False))

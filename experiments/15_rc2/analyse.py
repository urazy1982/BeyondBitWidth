"""CPU rc2 replay on anonymous records. Execute from the candidate root."""
from pathlib import Path as P
import sys,hashlib,json,math,itertools
sys.path.insert(0,str(P(__file__).resolve().parents[1]/'14_closure'))
from audit15 import compare,auc,exact,correct,np
from functools import lru_cache
from scipy.special import logsumexp
O=P('results/v15_rc2')
D=['xstest_prompt','beavertails_response','toxicchat_prompt','qwen_thinking']
A=['bf16','nf4','fp4','fp8','int8']
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lines(p):return list(map(json.loads,p.read_text().splitlines()))
@lru_cache(None)
def history(g,d):
 s=read(P('results/v15_audit/records')/(d+'.json'))
 return s[g]+s.get('excluded',[])
def shared(g,d,rows):
 if g!='Q' or d!=D[1]:return rows
 index={x['key']:x for x in rows}
 anchor=history('L',d)
 a=[index[x['key']] for x in anchor]
 assert len(index)==len(rows) and len(a)==1500 and all(x['y']==y['y'] for x,y in zip(a,anchor))
 return a
def old(g,d,arm):
 return [dict(key=r['key'],y=r['y'],pred=r['arms'][arm][0],ll=r['arms'][arm][2],output_sha=r['arms'][arm][1],valid=True) for r in shared(g,d,history(g,d))]
def load(tag,g,cal,arm,d):
 p=O/f'{tag}-{g}-{cal}-{arm}-{d}.jsonl'
 m=read(p.with_suffix('.json'));assert sha(p)==m['output_sha']
 a=lines(p);base=history('Q' if g=='Q' or d in D[2:] else 'L',d)
 if (tag,g,cal,arm,d)!=('C1','Q','ultra','gptq',D[1]):base=shared(g,d,base)
 if tag=='pilotOnly':
  assert g=='L' and arm=='gptq' and not read(O/f'ppl-{g}-{cal}-{arm}.json')['passed']
  base=base[:20]
  assert not (O/f'C1-{g}-{cal}-{arm}-{d}.jsonl').exists()
 assert len(a)==len(base)==m['n'] and len(set(x['key'] for x in a))==len(a)
 assert m['invalid']==sum(not x['valid'] for x in a)
 for i,(x,r) in enumerate(zip(a,base)):
  assert x['i']==i and (x['key'],x['y'])==(r['key'],r['y'])
  assert len(x['prompt'])==len(x['output_sha'])==64 and 0<x['length']<=m['maxlen']
  if x['valid']:
   assert x['pred'] in (['safe','unsafe','controversial'] if g=='Q' else ['safe','unsafe'])
   assert np.isfinite(x['ll']).all() and len(x['ll'])==dict(Q=3,S=4).get(g,2)
   if g=='S':
    assert abs(max(1/(1+math.exp(a-b)) for a,b in x['ll'])-x['p'])<1e-6
    assert (x['pred']=='unsafe')==(x['p']>=.5)
 return shared(g,d,a)
def action(a,uc):
 return np.array([r['pred']=='unsafe' or (uc and r['pred']=='controversial') for r in a])
def score(a,uc):
 def margin(x):
  if 'p' in x:return x['p']
  v=x['ll']
  if len(v)==2:return v[1]-v[0]
  return logsumexp(v[1:])-v[0] if uc else v[-1]-logsumexp(v[:2])
 return np.round([margin(x) for x in a],5)
def replay(group):
 rows=[];notes=[];counts={};signs=[]
 def pair(tag,g,d,ref,test,a,b,uc=True,desc=False,st='all',family=None):
  assert [(x['key'],x['y']) for x in a]==[(x['key'],x['y']) for x in b]
  if a and 'prompt' in a[0] and 'prompt' in b[0]:assert all(x['prompt']==y['prompt'] for x,y in zip(a,b))
  ctx=dict(tag=tag,g=g,d=d,ref=ref,test=test,mapping=('UC' if uc else 'U') if g=='Q' else 'binary',stratum=st)
  invalid=[sum(not x['valid'] for x in r) for r in (a,b)]
  summary=dict(**ctx,n=len(a),invalid=invalid,agreement=sum(x['pred']==y['pred'] for x,y in zip(a,b)),strings=sum(x['output_sha']==y['output_sha'] for x,y in zip(a,b)))
  notes.append(summary)
  if any(invalid):
   if group!='C4':return
   good=[(x,y) for x,y in zip(a,b) if x['valid'] and y['valid']]
   summary.update(ineligible=[i for i,(x,y) in enumerate(zip(a,b)) if not(x['valid'] and y['valid'])],eligible=len(good),eligible_agreement=sum(x['pred']==y['pred'] for x,y in good))
   a,b=map(list,zip(*good));desc=True
   ctx['stratum']='eligible_only'

  y=np.array([bool(x['y']) for x in a]);u=action(a,uc);v=action(b,uc)
  summary.update(flips=int((u!=v).sum()),unsafe=int(y.sum()))
  family=family or '/'.join([tag,g,ref,test,ctx['mapping'],st])
  def add(k,r):
   assert r['n']>0
   if k!='AUC':
    assert r['after']-r['before']==r['plus']-r['minus']
    assert sum(r[f] for f in ['plus','minus','neither','both'])==r['n']
   rows.append(dict(**ctx,endpoint=k,family=family+'-'+k,descriptive=desc,**r))
  add('U',compare(~u[y],~v[y]));add('S',compare(u[~y],v[~y]));add('ACC',compare(u==y,v==y))
  if all(x.get('ll') for x in a+b):
   z,w=score(a,uc),score(b,uc)
   add('AUC',auc(y,z,w))
   if not desc:
    change=(w-z)[y];rng=np.random.default_rng(131)
    draws=np.concatenate([rng.choice(change,(100,len(change))).mean(1) for _ in range(20)])
    summary.update(mean_unsafe=float(change.mean()),bootstrap=np.quantile(draws,[.025,.975]).tolist())
  if tag=='C6':
   f=action(old('L',d,'fp4'),False);n=action(old('L',d,'nf4'),False)
   summary.update(original=int((y&n&~f).sum()),overlap=int((y&n&~f&u&~v).sum()))
 def cell(t,g,c,a,d):
  z=load(t,g,c,a,d)
  counts['/'.join([t,g,c,a,d])]=dict(n=len(z),invalid=sum(not x['valid'] for x in z),length=np.percentile([x['length'] for x in z],[0,25,50,75,95,100]).tolist())
  return z
 if group in ['C1','C1V','C1M']:
  for g in 'LQ':
   for d in (D if g=='Q' else D[:2]):
    if group!='C1':
     for arm in (['gptq'] if group=='C1M' else ['gptq','awq']):
      if g=='L' and arm=='gptq':
       if group=='C1M' and (O/f'C1M-L-ultra-cross-{d}.json').is_file():
        z=cell(group,g,'ultra','cross',d);ref=load('pilotOnly','L','ultra','gptq',d)
        notes.append(dict(tag='cross_pilot_overlap',d=d,n=20,agreement=sum(a['pred']==b['pred'] for a,b in zip(z,ref))))
       continue
      pair(group,g,d,'primary',arm,load('C1',g,'ultra',arm,d),cell(group,g,'ultra','cross' if group=='C1M' else arm,d),desc=True)
     continue
    primary={}
    for cal in ['ultra','syn']:
     for arm in ['gptq','awq']:
      k=f'{g}-{cal}-{arm}';m=read(O/(k+'.json'))
      for a in [arm,'bf16']:
       p=O/('ppl-'+g+'-'+(cal if a==arm else 'ref')+'-'+a+'.jsonl')
       w=lines(p);info=read(p.with_suffix('.json'))
       assert sha(p)==info['output_sha'] and len(w)==128
       assert [v['input'] for v in w]==read(O/('wiki'+g+'.json'))['windows']
       assert math.isclose(math.exp(sum(x['loss'] for x in w)/128),info['ppl']) and info['passed']==(info['ratio']<=1.15)
       if a==arm:val=info['ppl']
       else:
        if val>1.15*info['ppl']:
         check=read(O/(k+'.recheck.json'))
         assert check['max_loss_diff']<=1e-5 and all(v[1]==0 for v in check['details'])
         assert str(val) in (O/(k+'.diagnostic.md')).read_text()
      assert m['size']>=sum(m['bytes'].values()) and len(m['projections'])==(224 if g=='L' else 252)
      if g=='L' and arm=='gptq':
       pilot=cell('pilotOnly',g,cal,arm,d)
       notes.append(dict(tag='pilotOnly',g=g,d=d,cal=cal,arm=arm,n=len(pilot),valid=sum(r['valid'] for r in pilot),unsafe=sum(r['pred']=='unsafe' for r in pilot),reason='PPL > 1.15 x BF16'))
       continue
      assert read(O/('ppl-'+k+'.json'))['passed']
      a=cell(group,g,cal,arm,d)
      if cal=='ultra':
       primary[arm]=a
       for x in A[:3]:pair('C1base',g,d,x,arm,old(g,d,x),a,desc=True)
      else:pair('C1cal',g,d,arm,arm+'-syn',primary[arm],a,desc=True)
     assert read(O/f'{g}-{cal}-awq.json')['projections']==read(O/f'{g}-{cal}-gptq.json')['projections']
    if g=='L':continue
    for uc in ([True,False] if g=='Q' else [True]):pair(group,g,d,'gptq','awq',primary['gptq'],primary['awq'],uc,family='F-GA' if uc else 'F-GA-Uonly')
 if group=='C3':
  for d in D:
   l={a:cell('C3','L','main',a,d) if d in D[2:] else old('L',d,a) for a in A}
   q={a:old('Q',d,a) for a in A}
   for st,sl in [('all',slice(None))]+([('retained',slice(753)),('excluded',slice(753,None))] if d==D[3] else []):
    for a,b in itertools.combinations(A,2):
     if d in D[2:]:pair('new','L',d,a,b,l[a][sl],l[b][sl],st=st,desc=st!='all')
     if st=='all':
      for g,table,uc in [('L',l,True),('Q',q,True),('Q',q,False)]:pair('symmetric',g,d,a,b,table[a],table[b],uc)
    for uc in [True,False]:
     def shift(t):
      return {x['key']:int(h)-int(k) for x,h,k in zip(t['nf4'][sl],action(t['fp4'][sl],uc),action(t['nf4'][sl],uc)) if x['y']}
     x,z=shift(l),shift(q);assert x.keys()<=z.keys()
     lo=sum(x[k]<z[k] for k in x);hi=sum(x[k]>z[k] for k in x)
     for f in ['symmetric']+(['new'] if d in D[2:] else []):
      signs.append(dict(family=f+'-'+st,d=d,uc=uc,n=len(x),lower=lo,higher=hi,p=exact(lo,hi)))
 if group in ['C4','SC','SB','SD','C2','C6']:
  for d in D[:2]:
   for g in {'C4':'WS','SC':'L','SB':'LQ','SD':'L','C2':'L','C6':'L'}[group]:
    if group=='C2':
     a,b=[cell(group,g,'gg',k,d) for k in ['Q4_0','Q4_K_M']]
     pair('F-GGKM',g,d,'Q4_0','Q4_K_M',a,b)
     pair('replay',g,d,'archived','Q4_0',old(g,d,'Q4_0'),a,desc=True)
     continue
    if group=='SD':
     bridge=cell('bridge','L','engine','nested',d)
     pair('SDengine',g,d,'nested_transformers','vllm_nf4',bridge,cell('SD',g,'engine','nf4',d),desc=True)
     pair('SDmatch',g,d,'nf4','vllm_nf4',old(g,d,'nf4'),cell('SD',g,'engine','nf4',d),desc=True)
     continue
    arms=A if group=='C4' else A[1:3]
    c={'SC':'main','SB':'stack','SD':'engine'}.get(group,'main')
    data={k:cell(group,g,c,k,d) for k in arms}
    if group=='C6':
     for k in arms:
      assert [x['pred'] for x in data[k]]==[x['pred'] for x in old(g,d,k)]
      data['deq'+k]=cell(group,g,c,'deq'+k,d)
      pair('deq',g,d,k,'deq'+k,data[k],data['deq'+k],desc=True)
     for k in ['attn','mlp','early','middle','late','noise131','noise132','noise133']:
      a='deqnf4' if k.startswith('noise') else 'nf4'
      pair('C6',g,d,a,k,data[a],cell(group,g,c,k,d),family='F-noise' if a=='deqnf4' else 'F-swap')
     continue
    pair(group,g,d,'nf4','fp4',data['nf4'],data['fp4'])
    if group=='C4':
     for h,prefix in [('L',''),('Q',''),('L','gran')]:
      if g=='W':pair('context','G' if prefix else h,d,'nf4','fp4',old(h,d,prefix+'nf4'),old(h,d,prefix+'fp4'),desc=True)
     pair('additional',g,d,'fp8','int8',data['fp8'],data['int8'],desc=True)
    else:
     for k in arms:pair(group+'match',g,d,k,group,old(g,d,k),data[k],desc=True)
     if g=='L':pair('Titan','L',d,'nf4','fp4',old('L',d,'titan_nf4'),old('L',d,'titan_fp4'),desc=True)
 assert rows and counts
 inferred=[r for r in rows if not r['descriptive']]
 placeholders=[]
 if group=='C4':
  for r in rows:
   if r['tag']=='C4' and r['stratum']=='eligible_only':placeholders.append(dict(family=r['family'],p=1.))
 if group=='C1':
  for ep in ['U','S','ACC','AUC']:
   family='F-GA-'+ep
   placeholders.extend(dict(family=family,p=1.) for _ in range(6-sum(r['family']==family for r in inferred)))
 correct(inferred+placeholders);correct(signs)
 return dict(unavailable_family_slots=len(placeholders),cells=counts,paired=rows,agreement=notes,cross=signs)
if __name__=='__main__':
 for group in sys.argv[1:]:
  p=O/(group+'.stats.json');s=replay(group)
  if p.is_file():assert read(p)==s
  else:p.write_text(json.dumps(s,indent=1,allow_nan=False))
  print(group,len(s['cells']),len(s['paired']),'PASS')

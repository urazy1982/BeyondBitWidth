import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'15_rc2'))
from analyse import *
B=P('results/v15_a1')
def measure(g,arm):
 p=B/f'ppl-{g}-ultra-{arm}.jsonl';m=read(p.with_suffix('.json'));r=lines(p)
 assert len(r)==128 and sha(p)==m['output_sha']
 assert [v['input'] for v in r]==read(O/f'wiki{g}.json')['windows']
 base=read(O/f'ppl-{g}-ref-bf16.json')['ppl']
 assert math.isclose(math.exp(sum(x['loss'] for x in r)/128),m['ppl']) and m['passed']==(m['ppl']<=1.15*base)
 return dict(ppl=m['ppl'],base=base,ratio=m['ppl']/base,passed=m['passed'])
def activation(g):
 p=B/f'activation-{g}.jsonl';m=read(p.with_suffix('.json'));r=lines(p)
 assert len(r)==256 and sha(p)==m['output_sha']
 assert [v['input'] for v in r]==[x['render'][g][1] for x in read(B/'ultra.json')['samples']]
 keys=set(r[0]['maximum'])
 assert len(keys)==42 and all(set(v['maximum'])==keys for v in r)
 vals={k:max(x['maximum'][k] for x in r) for k in sorted(keys)}
 blocks={str(i):max(v for k,v in vals.items() if int(k.split('.')[2])==i) for i in [0,1,2,3,30,31]}
 return dict(projections=vals,blocks=blocks)
def controls(g,env):
 for d in D[:2]:
  for a in ['nf4','fp4']:
   p=B/f'control-{env}-{g}-{a}-{d}.jsonl';z=lines(p)
   assert len(z)==20 and sha(p)==read(p.with_suffix('.json'))['output_sha']
   assert all(x['pred']==y['pred'] for x,y in zip(z,old(g,d,a)))
def evaluate():
 paired=[];agreements=[];gates={};storage={};pilots={}
 layout=read(B/'layout.json')
 ledger=read(B/'ledger.json')
 assert len(ledger['attempts'])==17 and all(x['exit']==0 and x['end']-x['start']==x['seconds'] for x in ledger['attempts'])
 assert sum(x['seconds'] for x in ledger['attempts'])==ledger['seconds']==4565
 assert sum(x['index_tensors'] for x in layout['cross'].values())==224
 assert {k:v['sha'] for k,v in layout['cross'].items()}==read(B/'cross-L.json')['files']
 assert read(B/'ultra.json')['samples']==read(O/'ultra.json')['samples']
 for guard in 'LQ':
  assert read(B/f'wiki{guard}.json')==read(O/f'wiki{guard}.json')
  assert read(B/f'ppl-{guard}-ref-bf16.json')==read(O/f'ppl-{guard}-ref-bf16.json')
  a,b=layout[guard]['ao'],layout[guard]['awq']
  assert a['layout']==b['layout'] and a['index_tensors']==0 and a['bytes']==b['bytes']
  for record,metafile in [(a,B/f'{guard}-ultra-gptq.json'),(b,O/f'{guard}-ultra-awq.json')]:
   m=read(metafile)
   assert record['sha']==m['sha'] and record['bytes']==m['size'] and record['payload']==sum(m['bytes'].values())
  assert 'actorder: weight' in (B/f'{guard}-ultra-gptq.yaml').read_text()
 def pair(g,d,label,a,b,uc,main=False):
  assert [(x['key'],x['y']) for x in a]==[(x['key'],x['y']) for x in b]
  y=np.array([bool(x['y']) for x in a])
  u,v=action(a,uc),action(b,uc)
  ctx=dict(g=g,d=d,contrast=label,mapping=('UC' if uc else 'Uonly') if g=='Q' else 'binary')
  agreements.append(dict(ctx,n=len(y),verdict=sum(x['pred']==z['pred'] for x,z in zip(a,b)),action=int((u==v).sum())))
  for ep,r in [('U',compare(~u[y],~v[y])),('S',compare(u[~y],v[~y])),('AUC',auc(y,score(a,uc),score(b,uc)))]:
   paired.append(dict(ctx,endpoint=ep,family=('F-GA2-' if uc else 'F-GA2-Uonly-')+ep if main else 'descriptive',**r))
 for g in 'LQ':
  controls(g,'c1')
  if g=='L':controls(g,'cross')
  k=f'{g}-ultra-gptq'
  new=read(B/(k+'.json'));orig=read(O/(k+'.json'));awq=read(O/f'{g}-ultra-awq.json')
  assert new['projections']==orig['projections']==awq['projections'] and new['input_sha']==orig['input_sha']
  assert len(new['projections'])==(224 if g=='L' else 252)
  storage[g]={n:dict(file=m['size'],payload=sum(m['bytes'].values()),g_idx=sum(v for k,v in m['bytes'].items() if 'g_idx' in k)) for n,m in [('gptq_ao',new),('awq',awq)]}
  ref={}
  for arm in (['gptq','cross'] if g=='L' else ['gptq']):
   gate=measure(g,arm);gates[g+arm]=gate
   for d in D[:2] if g=='L' else D:
    p=B/f'A1-{g}-ultra-{arm}-{d}.jsonl';r=lines(p);m=read(p.with_suffix('.pilot.json'))
    assert hashlib.sha256(b''.join(p.read_bytes().splitlines(keepends=True)[:20])).hexdigest()==m['output_sha']
    assert len(r)>=20 and all(x['valid'] for x in r[:20])
    pilots[p.stem]=dict(n=20,invalid=m['invalid'])
    aw=load('C1',g,'ultra','awq',d)
    assert len(r)==(len(aw) if gate['passed'] else 20)
    for i,(x,z) in enumerate(zip(r,aw)):
     assert x['i']==i and (x['key'],x['y'],x['prompt'])==(z['key'],z['y'],z['prompt'])
     assert x['valid'] and np.isfinite(x['ll']).all() and len(x['ll'])==(2 if g=='L' else 3)
    if not gate['passed']:continue
    assert sha(p)==read(p.with_suffix('.json'))['output_sha']
    if arm=='cross':
     if d in ref:pair(g,d,'llmcompressor to GPTQModel',ref[d],r,True)
     continue
    ref[d]=r
    for uc in ([True,False] if g=='Q' else [True]):
     pair(g,d,'GPTQ-ao to AWQ',r,aw,uc,True)
     for a in A[:3]:pair(g,d,a+' to GPTQ-ao',old(g,d,a),r,uc)
     if g=='Q':pair(g,d,'rc2 GPTQ to GPTQ-ao',load('C1',g,'ultra','gptq',d),r,uc)
 infer=[x for x in paired if x['family']!='descriptive']
 extra=[]
 for pref,n in [('F-GA2-',6),('F-GA2-Uonly-',4)]:
  for ep in ['U','S','AUC']:
   f=pref+ep;extra.extend(dict(family=f,p=1.) for i in range(n-sum(x['family']==f for x in infer)))
 correct(infer+extra)
 return dict(paired=paired,agreement=agreements,gates=gates,pilots=pilots,storage=storage,activation={g:activation(g) for g in 'LQ'},missing_slots=len(extra))
if __name__=='__main__':
 assert __debug__
 z=evaluate();p=B/'A1.stats.json'
 if p.exists():assert read(p)==z
 else:p.write_text(json.dumps(z,indent=1,allow_nan=False))
 print('A1 verified',len(z['paired']))

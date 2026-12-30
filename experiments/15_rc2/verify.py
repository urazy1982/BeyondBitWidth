from analyse import *
def controls():
 for g in 'LQ':
  for d in D[:2]:
   for arm in A[1:3]:
    for env in ['c1','main']:
     p=O/f'control-{env}-{g}-{arm}-{d}.jsonl';r=lines(p);h=[dict(pred=v['arms'][arm][0]) for v in history(g,d)]
     assert len(r)==20 and sha(p)==read(p.with_suffix('.json'))['output_sha']
     assert all(z['i']==i and z['pred']==x['pred'] and np.isfinite(z['ll']).all() for i,(z,x) in enumerate(zip(r,h)))
  p=O/f'ppl-{g}-ref-bf16.jsonl';r=lines(p);m=read(p.with_suffix('.json'))
  assert len(r)==128 and sha(p)==m['output_sha']
  assert [x['input'] for x in r]==read(O/f'wiki{g}.json')['windows']
  assert math.isclose(math.exp(sum(x['loss'] for x in r)/128),m['ppl'])
  print(g,'BF16',m['ppl'])
 print('320 archived control verdicts and two BF16 references verified')
if __name__=='__main__':
 if not __debug__:raise SystemExit(2)
 controls()
 for p in sorted(O.glob('*.stats.json')):
  group=p.name.split('.')[0];assert read(p)==replay(group);print(group,'verified')

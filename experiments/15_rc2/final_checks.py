from analyse import *
def check():
 assert __debug__
 assert {p.name.split('.')[0] for p in O.glob('*.stats.json')}==set('C1 C1V C1M C2 C3 C4 SB SC SD C6'.split())
 for g in 'LQ':
  p=O/f'ppl-{g}-ultra-cross.jsonl';r=lines(p);m=read(p.with_suffix('.json'))
  assert sha(p)==m['output_sha'] and [x['input'] for x in r]==read(O/f'wiki{g}.json')['windows']
  assert math.isclose(math.exp(np.mean([x['loss'] for x in r])),m['ppl'])
  assert m['passed']==(m['ppl']<=1.15*read(O/f'ppl-{g}-ref-bf16.json')['ppl'])==(g=='Q')
 for g in 'GWS':
  p=O/f'weights-{g}.jsonl';r=lines(p)
  assert sha(p)==read(p.with_suffix('.json'))['output_sha']
  assert len({x['name'] for x in r})*2==len(r)
  for arm in ['nf4','fp4']:
   rows=[x for x in r if x['arm']==arm]
   assert len(rows)==len(r)//2 and all(sum(x['freq'])==x['n'] and x['zero_code']==x['zero'] for x in rows)
   print(g,arm,len(rows),*[sum(x[k] for x in rows)/sum(x['n'] for x in rows) for k in ['close_code','near']])
 for arm in 'nf4 fp4 attn mlp early middle late deqnf4 deqfp4 noise131 noise132 noise133'.split():
  r=read(O/f'mixed-{arm}.json')
  assert len({x['name'] for x in r})==len(r)==224
  for x in r:
   k=x['name'];j=int(k.split('.')[2])
   fp=arm in ['fp4','deqfp4'] or arm=='attn' and '.self_attn.' in k or arm=='mlp' and '.mlp.' in k or arm==('early' if j<11 else 'middle' if j<22 else 'late')
   assert x['fmt']==('fp4' if fp else 'nf4')
   if arm.startswith('noise'):assert x['seed']==int(arm[-3:]) and abs(x['actual']/x['target']-1)<.005
 ledger=read(O/'ledger.json')
 assert sum(x['seconds'] for x in ledger['attempts'])==sum(ledger['seconds'].values())<=80*3600
 assert ledger['peak_monitored_bytes']<200000000000
 for arm in ['Q4_0','Q4_K_M']:
  m=read(O/f'C2-L-gg-{arm}-xstest_prompt.json')
  assert m['bpw']==8*m['bytes']/m['params'] and sum(m['types'].values())==292
 print('Supplemental checks PASS')
check()

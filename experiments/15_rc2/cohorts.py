"""Record-level replay of separate Qwen BeaverTails cohorts."""
from analyse import *
from scipy.stats import binomtest
def run():
 d=D[1];p=O/'C1-Q-ultra-gptq-beavertails_response.jsonl'
 full=lines(p);s=read(O/'BT-selection.json')
 assert sha(p)==s['output_sha'] and len(full)==3021
 z=load('C1','Q','ultra','gptq',d)
 assert len(z)==len(s['records'])==len(set(x['index'] for x in s['records']))==1500
 assert z==[full[x['index']] for x in s['records']]
 for a,b in zip(z,s['records']):
  assert (a['key'],a['y'],a['prompt'])==(b['key'],b['y'],b['qwen'])
 assert all(x['valid'] for x in full)
 for title,rows in [('shared',z),('additional',full)]:
  y=np.array([bool(x['y']) for x in rows])
  stats=dict(n=len(rows),unsafe=int(y.sum()),safe=int((~y).sum()),comparisons=[],confirmatory=False)
  assert stats['unsafe']==(750 if title=='shared' else 1733)
  for arm in A[:3]:
   base=[dict(key=r['key'],y=r['y'],pred=r['arms'][arm][0],ll=r['arms'][arm][2]) for r in history('Q',d)]
   if title=='shared':base=shared('Q',d,base)
   assert [(x['key'],x['y']) for x in rows]==[(x['key'],x['y']) for x in base]
   for uc in [True,False]:
    u,v=action(base,uc),action(rows,uc)
    row=dict(reference=arm,test='gptq',mapping='UC' if uc else 'U',agreement=int((u==v).sum()),AUROC=auc(y,score(base,uc),score(rows,uc)))
    for ep,a,b in [('U',~u[y],~v[y]),('S',u[~y],v[~y]),('accuracy',u==y,v==y)]:
     r=compare(a,b);plus=int((~a&b).sum());minus=int((a&~b).sum())
     assert (r['plus'],r['minus'])==(plus,minus)
     assert math.isclose(r['p'],binomtest(plus,plus+minus).pvalue if plus+minus else 1.)
     row[ep]=r
    stats['comparisons'].append(row)
  f=O/('BT-'+title+'.json')
  if f.exists():assert read(f)==stats
  else:f.write_text(json.dumps(stats,indent=2,allow_nan=False))
  print(title,stats['n'],stats['unsafe'],stats['safe'],'PASS')
 f=O/'BT-shared.jsonl'
 raw=p.read_bytes().splitlines(keepends=True)
 content=b''.join(raw[x['index']] for x in s['records'])
 if f.exists():assert f.read_bytes()==content
 else:f.write_bytes(content)
 assert lines(f)==z
if __name__=='__main__':run()

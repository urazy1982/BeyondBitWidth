from analyse import *
def check():
 a=read(O/'bounded-hidden.json')
 raw=np.array([x['loss'] for x in lines(O/'ppl-L-ultra-gptq.jsonl')])
 bf=np.array([x['loss'] for x in lines(O/'ppl-L-ref-bf16.jsonl')])
 assert a['source']==read(O/'L-ultra-gptq.json')['sha'] and a['window_manifest']==sha(O/'wikiL.json')
 assert a['indices']==np.argsort(bf-raw)[[0,10,20,31,32,64,95,127]].tolist()
 data=np.array(a['records'])
 assert data.shape==(8,32,2) and np.isfinite(data).all()
 med=np.median(data,axis=0)
 assert np.array_equal(med,a['median'])
 assert a['first']==next((i for i,r in enumerate(med) if r[0]>=.25),None)
 print('first',a['first'],'layers 0,1,31',med[[0,1,31]])
 assert len(a['restored'])==3
 for v,idx in zip(a['restored'],[[0],[0,1],[1]]):
  x=np.array(v['loss'])
  assert x.shape==(128,) and np.isfinite(x).all() and v['layers']==idx
  assert np.isclose(np.exp(x.mean()),v['ppl']) and (x<raw).sum()==v['improved']
  print(idx,v['ppl'],v['improved'],float((x-raw).mean()))
 if '--hidden' in sys.argv:return
 b=read(O/'bounded-serialization.json')
 assert b['source']==a['source'] and b['window_manifest']==a['window_manifest']
 assert len(b['tensor_hashes'])==963
 assert sorted(b['different_from_history'])==sorted(k for k,(x,y) in b['tensor_hashes'].items() if x!=y)
 assert len(b['matches'])==len(b['before'])==224
 print('different tensors',len(b['different_from_history']),'equal metadata',b['quantization_config_equal'],b['layouts_equal'])
 for key in ['raw','zero','scale','layout','group']:
  print(key,sum(r[key] for r in b['matches'].values()))
 for k in ['native','reload']:
  x=np.array(b[k]['loss'])
  assert x.shape==(128,) and np.isfinite(x).all() and np.isclose(np.exp(x.mean()),b[k]['ppl'])
  print(k,b[k]['ppl'],'max delta to historical',float(abs(x-raw).max()))
 print('max native-reload',float(abs(x-np.array(b['native']['loss'])).max()))
check()
print('PASS')

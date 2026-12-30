"""Resume only the unmeasured layer 1 arm from the original GPTQ weights."""
from bounded import *
@torch.inference_mode()
def resume():
 p,env=init('hidden')
 a=read(R/sys.argv[1])
 assert a['source']==env['source'] and a['window_manifest']==env['window_manifest']
 assert [r['layers'] for r in a['restored']]==[[0],[0,1]]
 model=load('L','gptq','ultra')[0]
 root=P(path('L'));index=read(root/'model.safetensors.index.json')['weight_map']
 keys=[]
 for k,v in projections(model):
  if int(k.split('.')[2])!=1:continue
  key=k+'.weight'
  with safe_open(root/index[key],framework='pt') as q:w=q.get_tensor(key)
  v.weight.copy_(w);assert torch.equal(v.weight.cpu(),w);keys.append(key)
 assert len(keys)==7
 res=measure(model,range(128))
 raw=prior(O/'ppl-L-ultra-gptq.jsonl')
 a['restored'].append(dict(res,layers=[1],added=keys,improved=sum(x<y['loss'] for x,y in zip(res['loss'],raw))))
 save(p,dict(a,end=time.time(),resume=env))
 print('layer 1',res['ppl'])
resume()

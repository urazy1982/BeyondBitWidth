from model import *
from safetensors import safe_open
from pathlib import Path
import numpy as np, gc, shutil
name='L-ultra-gptq'
def init(label):
 p=O/('bounded-'+label+'.json')
 assert not p.exists()
 m=meta('L','gptq')
 env=R/('bounded-'+label+'-'+str(time.time_ns())+'.freeze')
 shutil.copyfile(R/'c1.freeze',env)
 m.update(env_sha=sha(env.read_bytes()),source=read(O/(name+'.json'))['sha'],code_sha=sha(P(__file__).read_bytes()),window_manifest=sha((O/'wikiL.json').read_bytes()))
 save(env.with_suffix('.json'),m)
 return p,m
windows=read(R/'wikiL.json')
dig=read(O/'wikiL.json')['windows']
assert [sha(json.dumps(w).encode()) for w in windows]==dig
@torch.inference_mode()
def measure(model,idx):
 loss=[]
 for i in idx:
  x=torch.tensor([windows[i]],device='cuda')
  z=model(input_ids=x,use_cache=False).logits[0,:-1].float()
  loss.append(torch.nn.functional.cross_entropy(z,x[0,1:]).item())
 return dict(loss=loss,ppl=math.exp(np.mean(loss)))
def tensor_sha(v):return sha(v.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
def projections(model):
 return [(k,v) for k,v in model.named_modules() if k.endswith('_proj') and '.layers.' in k]
@torch.inference_mode()
def hidden():
 p,m=init('hidden')
 raw=prior(O/'ppl-L-ultra-gptq.jsonl')
 base=prior(O/'ppl-L-ref-bf16.jsonl')
 order=sorted(range(128),key=lambda i:base[i]['loss']-raw[i]['loss'])
 idx=[order[j] for j in [0,10,20,31,32,64,95,127]]
 m.update(indices=idx)
 def states(model,i):
  data=[]
  def hook(layer,args,out):
   x=out[0] if isinstance(out,tuple) else out
   data.append(x.detach().cpu())
  handles=[v.register_forward_hook(hook) for v in model.model.layers]
  try:model.model(input_ids=torch.tensor([windows[i]],device='cuda'),use_cache=False)
  finally:
   for h in handles:h.remove()
  assert len(data)==32
  return data
 bf=load('L','bf16','ref')[0]
 old=[states(bf,i) for i in idx]
 del bf
 gc.collect();torch.cuda.empty_cache()
 model=load('L','gptq','ultra')[0]
 records=[]
 for i,orig in zip(idx,old):
  vals=[]
  for a,b in zip(orig,states(model,i)):
   a=a.float().flatten();b=b.float().flatten()
   vals.append([float((b-a).norm()/a.norm()),float(torch.nn.functional.cosine_similarity(a,b,dim=0))])
  records.append(vals)
 med=np.median(records,axis=0).tolist()
 m.update(records=records,median=med,first=next((j for j,x in enumerate(med) if x[0]>=.25),None))
 del old
 root=P(path('L'));index=read(root/'model.safetensors.index.json')['weight_map']
 m['restored']=[]
 original_zero={}
 for j in [0,1,2]:
  if j==2:
   for k,v in projections(model):
    if k in original_zero:v.weight.copy_(original_zero[k])
  keys=[]
  for k,v in projections(model):
   if j==2 or int(k.split(".")[2])!=j:continue
   if j==0:original_zero[k]=v.weight.clone()
   key=k+'.weight'
   with safe_open(root/index[key],framework='pt') as q:w=q.get_tensor(key)
   v.weight.copy_(w);assert torch.equal(v.weight.cpu(),w);keys.append(key)
  assert len(keys)==(7 if j<2 else 0)
  res=measure(model,range(128))
  m['restored'].append(dict(res,layers=[[0],[0,1],[1]][j],added=keys,improved=sum(a<b['loss'] for a,b in zip(res['loss'],raw))))
  print(j,res['ppl'],m['first'])
  save(R/('rescue-'+str(m['start'])+'-'+str(j)+'.json'),m)
 save(p,dict(m,end=time.time()))
if __name__=='__main__':hidden()

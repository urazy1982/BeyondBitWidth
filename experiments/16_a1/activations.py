from model import *
g=sys.argv[1]
m=meta(g,'bf16')
a=read(R/'ultra.json');samples=read(O/'ultra.json')['samples']
ids=[x['ids'][g] for x in a]
assert len(ids)==256 and [[len(v),sha(json.dumps(v).encode())] for v in ids]==[s['render'][g] for s in samples]
model=load(g,'bf16','ref')[0]
vals={}
def hook(key):
 def observe(module,args):vals[key]=args[0].detach().abs().amax()
 return observe
keys=[]
for k,v in model.named_modules():
 if k.endswith('_proj') and '.layers.' in k and int(k.split('.')[2]) in [0,1,2,3,30,31]:
  keys.append(k);v.register_forward_pre_hook(hook(k))
assert len(keys)==42
p=O/f'activation-{g}.jsonl'
data=prior(p)
with torch.inference_mode():
 for i,x in enumerate(ids):
  h=samples[i]['render'][g][1]
  if i<len(data):assert data[i]['input']==h;continue
  vals.clear()
  xx=torch.tensor([x],device='cuda')
  model.model(input_ids=xx,attention_mask=torch.ones_like(xx),use_cache=False)
  assert set(keys)==set(vals)
  maxima=torch.stack([vals[k] for k in keys]).float().tolist()
  append(p,dict(i=i,input=h,maximum=dict(zip(keys,maxima))))
  if i%32==0:print(i)
save(p.with_suffix('.json'),dict(m,end=time.time(),n=256,batch=1,output_sha=sha(p.read_bytes()),input_sha=sha((O/'ultra.json').read_bytes())))

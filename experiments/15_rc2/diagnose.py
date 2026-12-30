from model import *
from safetensors import safe_open
g,cal,arm=sys.argv[1:]
name=f'{g}-{cal}-{arm}'
m=meta(g,arm)
base,tok,cfg=load(g,arm,cal)
f=R/name/'model.safetensors';stat=[]
@torch.no_grad()
def check():
 with safe_open(f,framework='pt') as q:
  for k,v in list(base.named_modules()):
   if not k.endswith('_proj') or '.layers.' not in k:continue
   a=k+'.weight';w=q.get_tensor(a+'_packed').cuda();s=q.get_tensor(a+'_scale').cuda();z=q.get_tensor(a+'_zero_point').cuda()
   def unpack(x):return ((x.unsqueeze(-1)>>torch.arange(0,32,4,dtype=torch.int32,device='cuda'))&15).flatten(-2)
   y=((unpack(w).reshape(len(w),-1,128)-unpack(z.T).T[:,:,None]).float()*s[:,:,None]).flatten(1).bfloat16()
   stat.append([k,int((y!=v.weight).sum()),float((y-v.weight).abs().max())])
   layer=torch.nn.Linear(y.shape[1],len(y),bias=False,device='meta')
   layer.weight=torch.nn.Parameter(y,requires_grad=False);layer.bias=v.bias
   base.set_submodule(k,layer.eval())
 assert len(stat)==(224 if g=='L' else 252)
 wiki=read(R/('wiki'+g+'.json'));reference=prior(O/(key(g,cal,arm)+'.jsonl'))
 assert len(reference)==len(wiki)==128
 p=O/(name+'.recheck.jsonl');a=prior(p)
 for i,v in enumerate(wiki):
  assert reference[i]['input']==sha(json.dumps(v).encode())
  if i<len(a):continue
  x=torch.tensor([v],device='cuda')
  z=base(input_ids=x,use_cache=False).logits[0,:-1].float()
  val=torch.nn.functional.cross_entropy(z,x[0,1:]).item()
  a.append(dict(i=i,loss=val,input=reference[i]['input'],delta=val-reference[i]['loss']));append(p,a[-1])
 sc=math.exp(sum(r['loss'] for r in a)/128)
 save(O/(name+'.recheck.json'),dict(m,end=time.time(),ppl=sc,details=stat,max_loss_diff=max(abs(r['delta']) for r in a),output_sha=sha(p.read_bytes())))
 print(sc,sum(x[1] for x in stat),max(abs(r['delta']) for r in a))
check()

from common import *
import torch
from safetensors import safe_open
torch.set_num_threads(3)
g,cal,arm=sys.argv[1:]
name=f'{g}-{cal}-{arm}'
snap=P(path(g));index=read(snap/'model.safetensors.index.json')['weight_map']
f=R/name/'model.safetensors'
with f.open('rb') as h:digest=hashlib.file_digest(h,'sha256').hexdigest()
assert digest==read(O/(name+'.json'))['sha']
rows=[];other=[]
with safe_open(f,framework='pt') as q:
 for k,v in sorted(index.items()):
  with safe_open(snap/v,framework='pt') as h:w=h.get_tensor(k)
  if k in q.keys():
   other.append([k,torch.equal(w,q.get_tensor(k))]);continue
  assert k.endswith('_proj.weight'),k
  c=q.get_tensor(k+'_packed');s=q.get_tensor(k+'_scale');z=q.get_tensor(k+'_zero_point')
  def unpack(x):return ((x.unsqueeze(-1)>>torch.arange(0,32,4,dtype=torch.int32))&15).flatten(-2)
  zero=unpack(z.T).T
  assert torch.isfinite(s).all() and (s>0).all()
  norm=err=0.;bad=0
  for i in range(0,len(w),256):
   sl=slice(i,i+256);a=w[sl].float()
   y=((unpack(c[sl]).reshape(len(a),-1,128)-zero[sl,:,None]).float()*s[sl,:,None]).flatten(1).bfloat16().float()
   norm+=float(a.square().sum());err+=float((a-y).square().sum());bad+=int((y==0).all(0).sum())
  rows.append(dict(k=k,relative=(err/norm)**.5,minscale=s.min().item(),maxscale=s.max().item(),zero_column_tiles=bad))
assert len(rows)==(224 if g=='L' else 252)
save(O/(name+'.inspection.json'),dict(sha=digest,other=other,matrices=rows))
print(name,len(rows),all(v for k,v in other),max(rows,key=lambda x:x['relative']))

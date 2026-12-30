from model import *
import bitsandbytes as b
from safetensors import safe_open
def mixed(arm):
 model,tok,_=load('L','bf16','none')
 index=read(P(path('L'))/'model.safetensors.index.json')['weight_map']
 rng=torch.Generator(device='cuda').manual_seed(int(arm[-3:]) if arm.startswith('noise') else 131)
 configs=[]
 for k,v in list(model.named_modules()):
  if not k.endswith('_proj') or '.layers.' not in k:continue
  layer=int(k.split('.')[2]);x=v.weight.detach().contiguous()
  assert x.dtype==torch.bfloat16 and k+'.weight' in index
  fp=arm in ['fp4','deqfp4'] or arm=='attn' and '.self_attn.' in k or arm=='mlp' and '.mlp.' in k or arm==['early','middle','late'][int(layer>=11)+int(layer>=22)]
  fmt='fp4' if fp else 'nf4'
  def deq(a):
   z,s=b.functional.quantize_4bit(x,blocksize=64,compress_statistics=False,quant_type=a)
   return b.functional.dequantize_4bit(z,s)
  r=dict(name=k,fmt=fmt)
  if arm.startswith(('deq','noise')):
   y=deq(fmt)
   if arm.startswith('noise'):
    f=x.float()
    target=(deq('fp4').float()-f).square().mean().sqrt()
    e=y.float()-f
    noise=torch.randn(x.shape,device='cuda',dtype=torch.float32,generator=rng)
    noise-=noise.mean()
    ab=(noise*e).mean();aa=noise.square().mean();c=e.square().mean()-target**2
    assert c<=0
    scale=((ab**2-aa*c).sqrt()-ab)/aa
    for _ in range(4):
     y=(f+e+scale*noise).to(torch.bfloat16)
     actual=(y.float()-f).square().mean().sqrt()
     scale=scale+(target**2-actual**2)/(2*(ab+scale*aa))
    r.update(target=target.item(),actual=actual.item(),seed=int(arm[-3:]))
    assert abs(actual/target-1)<.005
   v.weight=torch.nn.Parameter(y,requires_grad=False)
  else:
   q=b.nn.Linear4bit(v.in_features,v.out_features,bias=v.bias is not None,compute_dtype=torch.bfloat16,compress_statistics=False,quant_type=fmt,device='meta')
   q.weight=b.nn.Params4bit(x.cpu(),requires_grad=False,blocksize=64,compress_statistics=False,quant_type=fmt,module=q)
   if v.bias is not None:q.bias=v.bias
   q=q.to('cuda').eval()
   assert q.weight.quant_state.blocksize==64
   model.set_submodule(k,q)
  configs.append(r)
 assert len(configs)==224
 save(O/f'mixed-{arm}.json',configs)
 return model.eval(),tok,arm
if __name__=='__main__':
 g=sys.argv[1];m=meta(g,'census')
 folder=R.parent.parent/'granite131' if g=='G' else P(path(g))
 index=read(folder/'model.safetensors.index.json')['weight_map']
 p=O/f'weights-{g}.jsonl';seen={(z['name'],z['arm']) for z in prior(p)}
 for k,file in sorted(index.items()):
  if not k.endswith('_proj.weight'):continue
  with safe_open(folder/file,framework='pt') as h:w=h.get_tensor(k).to('cuda',dtype=torch.bfloat16).contiguous()
  x=w.float();rms=x.square().mean().sqrt()
  for a in ['nf4','fp4']:
   if (k,a) in seen:continue
   z,s=b.functional.quantize_4bit(w,blocksize=64,compress_statistics=False,quant_type=a)
   y=b.functional.dequantize_4bit(z,s).float()
   freq=sum(torch.bincount(v.long().flatten(),minlength=16) for v in [z>>4,z&15])
   assert freq.sum()==x.numel()
   err=(y-x).abs()
   append(p,dict(name=k,arm=a,n=x.numel(),rms=rms.item(),rmse=err.square().mean().sqrt().item(),mae=err.mean().item(),maximum=err.max().item(),freq=freq.tolist(),zero=int((y==0).sum()),zero_code=int(freq[s.code==0].sum()),close_code=int(freq[s.code.abs()<.01].sum()),near=int((y.abs()<=.01*rms).sum())))
 assert len(prior(p))==14*read(folder/'config.json')['num_hidden_layers']
 save(p.with_suffix('.json'),dict(m,block=64,nested=False,end=time.time(),output_sha=sha(p.read_bytes())))

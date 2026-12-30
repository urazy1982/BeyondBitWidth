"""Bounded separate compressor replay. No historical file is opened for writing."""
from bounded import *
import importlib
def run():
 p,m=init('serialization')
 src=P(__file__).with_name('compress.py').read_bytes()
 assert sha(src)=='11bddbec433ce2b7e58893ae622b2e32b0a719d3bc15ea78089fc05ddddcfdf0'
 m.update(hook_sha=sha(P(__file__).read_bytes()),compress_sha=sha(src))
 entry=importlib.import_module('llmcompressor.entrypoints.oneshot')
 post=entry.post_process
 target=R/('roundtrip-'+str(time.time_ns()))
 assert not target.exists()
 target.mkdir()
 @torch.no_grad()
 def before(**kw):
  model=kw['model_args'].model
  assert P(kw['output_dir'])==target
  info={}
  for k,v in projections(model):
   args=v.quantization_scheme.weights
   w=v.weight;s=v.weight_scale;z=v.weight_zero_point
   info[k]=dict(shape=list(w.shape),dtype=str(w.dtype),stride=list(w.stride()),scale=tensor_sha(s),zero=tensor_sha(z.to(torch.int8)),raw=tensor_sha(w),actorder=str(args.actorder),group=args.group_size,enabled=getattr(v,'quantization_enabled',True),status=str(v.quantization_status),gidx=getattr(v,'weight_g_idx',None) is not None)
  assert len(info)==224
  m['before']=info
  save(target/'before.json',m)
  try:
   model.eval()
   m['native']=measure(model,range(128))
   print('native',m['native']['ppl'])
  except Exception as e:
   import traceback
   traceback.print_exc()
   m['native_error']=type(e).__name__
  save(target/'native.json',m)
  return post(**kw)
 entry.post_process=before
 sys.argv=['compress.py','L','ultra','gptq']
 code=src.decode().split("f=target/'model.safetensors'")[0]
 assert code.count('target=R/name')==1
 scope={'diagnostic_target':target}
 try:exec(compile(code.replace('target=R/name','target=diagnostic_target'),'compress.py','exec'),scope)
 finally:entry.post_process=post
 scope.clear();gc.collect();torch.cuda.empty_cache()
 with (target/'model.safetensors').open('rb') as f:m['replay_sha']=hashlib.file_digest(f,'sha256').hexdigest()
 save(target/'saved.json',m)
 return target
@torch.no_grad()
def after(target):
 p=O/'bounded-serialization.json'
 assert not p.exists()
 m=read(target/'saved.json')
 m['reload_hook_sha']=sha(P(__file__).read_bytes())
 model=t.AutoModelForCausalLM.from_pretrained(str(target),local_files_only=True,dtype=torch.bfloat16,device_map={'':0},quantization_config=t.CompressedTensorsConfig(dequantize=True)).eval()
 m['reload']=measure(model,range(128))
 print('reload',m['reload']['ppl'])
 save(target/('reload-'+str(time.time_ns())+'.json'),m)
 def unpack(x):
  return (((x.unsqueeze(-1)>>torch.arange(0,32,4,dtype=torch.int32,device=x.device))&15)-8).flatten(-2)
 matches={}
 with safe_open(target/'model.safetensors',framework='pt') as q,safe_open(R/name/'model.safetensors',framework='pt') as orig:
  assert set(q.keys())==set(orig.keys())
  m['tensor_hashes']={k:[tensor_sha(f.get_tensor(k)) for f in (orig,q)] for k in q.keys()}
  m['different_from_history']=[k for k,(a,b) in m['tensor_hashes'].items() if a!=b]
  m['metadata']={k:[sha((d/k).read_bytes()) for d in (R/name,target)] for k in ['config.json','recipe.yaml']}
  m['quantization_config_equal']=read(R/name/'config.json')['quantization_config']==read(target/'config.json')['quantization_config']
  m['layouts_equal']=all(q.get_slice(k).get_shape()==orig.get_slice(k).get_shape() and q.get_slice(k).get_dtype()==orig.get_slice(k).get_dtype() for k in q.keys())
  for k,v in projections(model):
   a=k+'.weight';record=m['before'][k]
   packed=q.get_tensor(a+'_packed').cuda()
   s=q.get_tensor(a+'_scale').cuda()
   z=unpack(q.get_tensor(a+'_zero_point').cuda().T).T
   b=unpack(packed).reshape(len(s),-1,128)
   y=((b-z[:,:,None]).float()*s[:,:,None]).flatten(1).bfloat16()
   matches[k]=dict(layout=list(v.weight.shape)==record['shape']==q.get_tensor(a+'_shape').tolist() and v.weight.is_contiguous(),scale=tensor_sha(s)==record['scale'],zero=tensor_sha(z.to(torch.int8))==record['zero'],group=record['group']==128 and record['actorder']=='None' and not record['gidx'] and torch.equal(y,v.weight),raw=tensor_sha(v.weight)==record['raw'])
 m['matches']=matches
 assert len(matches)==224
 print('matched', {k:sum(r[k] for r in matches.values()) for k in next(iter(matches.values()))},'historical differences',len(m['different_from_history']))
 save(p,dict(m,end=time.time()))
if __name__=='__main__':
 after(run() if sys.argv[1]=='fresh' else R/sys.argv[1])

from audit import *
import torch,shutil
from safetensors.torch import save_file,safe_open
torch.set_num_threads(4)
def info(v,src):
 return dict(source=src,shape=list(v.shape),dtype=str(v.dtype),bytes=v.numel()*v.element_size(),sha=sha(v.contiguous().view(torch.uint8).numpy()))
root=P(path('L'));idx=read(root/'model.safetensors.index.json')['weight_map']
def build(a,arm):
 assert P(a+'_runtime.json').exists() and len(P(a+'_pre.jsonl').read_text().splitlines())==40
 assert int(subprocess.check_output(['du','-sb','.']).split()[0])+6500000000<19*2**30
 src=R/('L-ultra-'+arm);dst=P('weights')/a;dst.mkdir(parents=True)
 cfg=read(src/'config.json');q=cfg['quantization_config'];assert q['ignore']==['lm_head']
 old={};new={};mapping={};base='model.layers.1.'
 with safe_open(src/'model.safetensors',framework='pt') as f:
  for k in f.keys():
   v=f.get_tensor(k);old[k]=info(v,arm)
   if not k.startswith(base):new[k]=v;mapping[k]=old[k]
 for k,file in idx.items():
  if k.startswith(base):
   with safe_open(root/file,framework='pt') as f:v=f.get_tensor(k)
   assert v.dtype==torch.bfloat16
   new[k]=v;mapping[k]=info(v,'BF16')
   if '_proj.' in k:q['ignore'].append(k[:-7])
 assert len(q['ignore'])==8 and len(new)==len(old)-21
 for p in src.iterdir():
  if p.name.startswith(('tokenizer','chat_template','generation_config')):shutil.copyfile(p,dst/p.name)
 save(dst/'config.json',cfg)
 target=dst/'model.safetensors';save_file(new,target,metadata={'format':'pt'})
 with safe_open(target,framework='pt') as f:
  assert set(f.keys())==set(mapping)
  for k,b in mapping.items():assert info(f.get_tensor(k),b['source'])==b
 def metrics(t,path):
  proj=[v for k,v in t.items() if '_proj.' in k]
  return dict(packed=sum(k.endswith('weight_packed') for k in t),bf16=sum(k.endswith('_proj.weight') for k in t),projected_bytes=sum(v['bytes'] for v in proj),projected_bpw=8*sum(v['bytes'] for v in proj)/6979321856,model_bytes=path.stat().st_size,payload=sum(v['bytes'] for v in t.values()))
 save(P(a+'_storage.json'),dict(config=cfg,files={p.name:digest(p) for p in dst.iterdir()},sha=digest(target),original=metrics(old,src/'model.safetensors'),mixed=metrics(mapping,target),mapping=mapping,removed={k:v for k,v in old.items() if k.startswith(base)}))
 print(a,metrics(mapping,target))
for a in sys.argv[1:]:build(a,{'B':'gptq','C':'awq'}[a])

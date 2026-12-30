from common import *
if sys.argv[-1]=='awq':os.environ['PYTORCH_ALLOC_CONF']='expandable_segments:True,garbage_collection_threshold:0.70'
import torch,transformers as t
from datasets import Dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.transform import AWQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from safetensors import safe_open
import hashlib
g,cal,arm=sys.argv[1:]
t.set_seed(131)
for a in ('nf4','fp4'):
 for d in D[:2]:assert (O/f'control-c1-{g}-{a}-{d}.json').exists()
if cal=='ultra' and arm=='awq':
 import gc
 original=AWQModifier._compute_best_scale
 def bounded(self,*args,**kw):
  gc.collect();torch.cuda.empty_cache()
  print('allocated reserved',torch.cuda.memory_allocated(),torch.cuda.memory_reserved())
  return original(self,*args,**kw)
 AWQModifier._compute_best_scale=bounded
name=f'{g}-{cal}-{arm}'
target=R/name
m=meta(g,arm)
rows=read(R/(cal+'.json'));ids=[x['ids'][g] for x in rows]
assert [[len(v),sha(json.dumps(v).encode())] for v in ids]==[s['render'][g] for s in read(O/(cal+'.json'))['samples']]
assert len(ids)==(256 if cal=='ultra' else 32) and max(map(len,ids))<=2048
m.update(cal=cal,batch=1,maxlen=2048,input_sha=sha((O/(cal+'.json')).read_bytes()))
if not (target/'model.safetensors').exists():
 tok=t.AutoTokenizer.from_pretrained(path(g),local_files_only=True)
 tok.pad_token=tok.eos_token
 dataset=Dataset.from_dict({'input_ids':ids,'attention_mask':[[1]*len(a) for a in ids]})
 kw=dict(targets=['Linear'],scheme='W4A16_ASYM',ignore=['lm_head'])
 recipe=[GPTQModifier(**kw,dampening_frac=.01,actorder='weight')] if arm=='gptq' else [AWQModifier(duo_scaling=True,n_grid=20,**({'offload_device':torch.device('cpu')} if cal=='ultra' else {})),QuantizationModifier(**kw)]
 model=t.AutoModelForCausalLM.from_pretrained(path(g),local_files_only=True,dtype=torch.bfloat16,device_map={'':'cpu' if cal=='ultra' and arm=='awq' else 0}).eval()
 print('recipe',recipe,flush=True)
 oneshot(model=model,processor=tok,recipe=recipe,dataset=dataset,max_seq_length=2048,num_calibration_samples=len(ids),shuffle_calibration_samples=False,batch_size=1,output_dir=str(target),save_compressed=True,precision='bfloat16',tie_word_embeddings=False)
f=target/'model.safetensors'
with safe_open(f,framework='pt') as a:
 keys=[k for k in a.keys() if k.endswith('weight_packed')]
 assert len(keys)==(224 if g=='L' else 252),len(keys)
 stats={};num=proj=0
 for k in a.keys():
  v=a.get_tensor(k);key=k.split('.')[-1]
  stats[key]=stats.get(key,0)+v.nbytes
  if key=='weight_shape':proj+=int(v.prod())
  elif key in ['weight','bias']:num+=v.numel()
with f.open('rb') as h:digest=hashlib.file_digest(h,'sha256').hexdigest()
m.update(end=time.time(),peak=torch.cuda.max_memory_allocated(),bytes=stats,projections=sorted(keys),params=num+proj,projected=proj,size=f.stat().st_size,folder_bytes=sum(x.stat().st_size for x in target.rglob('*') if x.is_file()),sha=digest)
save(O/(name+'.json'),m)
(O/(name+'.yaml')).write_bytes((target/'recipe.yaml').read_bytes())

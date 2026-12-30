from common import *
import torch,transformers as t,re,math
def load(g,arm,cal):
 t.set_seed(131)
 tok=t.AutoTokenizer.from_pretrained(path(g),local_files_only=True)
 tok.padding_side='left'
 if tok.pad_token_id is None:tok.pad_token=tok.eos_token
 src=path(g);cfg=None
 if arm=='cross':
  from gptqmodel import GPTQModel
  src=R/('cross-'+g)
  for f,h in read(O/f'cross-{g}.json')['files'].items():
   with (src/f).open('rb') as b:assert hashlib.file_digest(b,'sha256').hexdigest()==h
  from gptqmodel.utils.backend import BACKEND
  model=GPTQModel.load(str(src),backend=BACKEND.GPTQ_TORCH,device='cuda:0',dtype=torch.bfloat16,trust_remote_code=False).model.eval()
  count=0
  with torch.no_grad():
   for k,v in list(model.named_modules()):
    if not hasattr(v,'qweight'):continue
    w=v.dequantize_weight(dtype=torch.bfloat16).T.contiguous().bfloat16()
    assert w.shape==(v.out_features,v.in_features) and torch.isfinite(w).all()
    layer=torch.nn.Linear(v.in_features,v.out_features,bias=False,device='meta')
    layer.weight=torch.nn.Parameter(w,requires_grad=False)
    if getattr(v,'bias',None) is not None:layer.bias=torch.nn.Parameter(v.bias,requires_grad=False)
    model.set_submodule(k,layer.eval());count+=1
  assert count==(224 if g=='L' else 252),count
  return model,tok,'GPTQModel 7.15.0 gptq_v2 GPTQ_TORCH expanded BF16'
 if arm in ['gptq','awq']:
  src=str(R/f'{g}-{cal}-{arm}')
  with open(src+'/model.safetensors','rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==read(O/(P(src).name+'.json'))['sha']
  cfg=t.CompressedTensorsConfig(dequantize=True)
 if arm in ['nf4','fp4']:cfg=t.BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type=arm,bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=False)
 if arm=='nested':cfg=t.BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)
 if arm=='int8':cfg=t.BitsAndBytesConfig(load_in_8bit=True)
 if arm=='fp8':
  from transformers.integrations import hub_kernels
  import kernels
  k='03ae31933313f38fae2b050dbe2731024386c369'
  hub_kernels._HUB_KERNEL_MAPPING['finegrained-fp8']=dict(repo_id='kernels-community/finegrained-fp8',revision=k)
  hub_kernels._KERNEL_MODULE_MAPPING['finegrained-fp8']=kernels.get_local_kernel(P.home()/'.cache/huggingface/hub/kernels--kernels-community--finegrained-fp8/snapshots'/k,backend='cuda')
  cfg=t.FineGrainedFP8Config()
 model=t.AutoModelForCausalLM.from_pretrained(src,local_files_only=True,dtype=torch.bfloat16,device_map={'':0},**({'use_kernels':False} if cal in ['stack','engine'] else {}),**({'quantization_config':cfg} if cfg else {})).eval()
 if arm in ['gptq','awq']:
  modules=[v for k,v in model.named_modules() if k.endswith(('_proj',)) and '.layers.' in k]
  assert len(modules)==(224 if g=='L' else 252),len(modules)
  assert all(v.weight.dtype==torch.bfloat16 and not hasattr(v,'weight_packed') for v in modules)
 return model,tok,str(cfg)
def prior(p):
 return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
def append(p,row):
 with p.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def key(g,cal,arm):return f'ppl-{g}-{cal if arm!="bf16" else "ref"}-{arm}'
@torch.inference_mode()
def ppl(g,cal,arm):
 m=meta(g,arm);name=key(g,cal,arm)
 out=O/(name+'.jsonl')
 w=read(R/('wiki'+g+'.json'))
 dig=read(O/('wiki'+g+'.json'))['windows']
 assert len(w)==128 and [sha(json.dumps(v).encode()) for v in w]==dig
 model,tok,cfg=load(g,arm,cal)
 a=prior(out)
 for i,v in enumerate(w):
  if i<len(a):assert a[i]['input']==dig[i];continue
  x=torch.tensor([v],device='cuda')
  z=model(input_ids=x,use_cache=False).logits[0,:-1].float()
  loss=torch.nn.functional.cross_entropy(z,x[0,1:],reduction='mean').item()
  a.append(dict(i=i,input=dig[i],loss=loss));append(out,a[-1])
 score=math.exp(sum(x['loss'] for x in a)/128)
 base=score if arm=='bf16' else read(O/(key(g,cal,'bf16')+'.json'))['ppl']
 m.update(config=cfg,batch=1,maxlen=512,new=0,end=time.time(),ppl=score,ratio=score/base,passed=score<=1.15*base,output_sha=sha(out.read_bytes()),peak=torch.cuda.max_memory_allocated())
 save(out.with_suffix('.json'),m);print(name,score,score/base)
 assert m['passed'],'PPL investigation required'
if __name__=='__main__':ppl(*sys.argv[1:])

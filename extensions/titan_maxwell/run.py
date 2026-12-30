from source.scripts.titan_runner import *
import torch,transformers,bitsandbytes as bnb
from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
mode,arm=sys.argv[1:]
def read(p):return json.load(open(p))
def mem():
 torch.cuda.synchronize()
 free,total=torch.cuda.mem_get_info()
 return dict(free=free,total=total,allocated=torch.cuda.memory_allocated(),peak=torch.cuda.max_memory_allocated(),reserved_peak=torch.cuda.max_memory_reserved())
assert torch.cuda.get_device_capability()==(5,2)
out=Path(mode)/arm
out.mkdir(parents=True,exist_ok=True)
rows=read('pilot.json' if mode=='pilot' else 'inputs.json')
if mode=='full':
 for q in ('nf4','fp4'):
  assert read('pilot/'+q+'/meta.json')['passed']
t=AutoTokenizer.from_pretrained(MODEL,revision=REV,token=True)
quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type=arm,bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=False)
torch.cuda.reset_peak_memory_stats()
meta=dict(start=utc(),before=mem(),model=MODEL,revision=REV,arm=arm,mode=mode,quant=quant.to_dict(),gpu=torch.cuda.get_device_name(),template=hashlib.sha256(t.chat_template.encode()).hexdigest())
def save():
 dump_atomic(out/'meta.json',meta)
 print(meta,flush=True)
save()
model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,token=True,torch_dtype=torch.float16,quantization_config=quant,device_map={'':'cuda:0'},low_cpu_mem_usage=True).eval()
layers=[m for m in model.modules() if isinstance(m,bnb.nn.Linear4bit)]
meta.update(after=mem(),layers=len(layers),devices=list(set(str(p.device) for p in model.parameters())),compute=list(set(str(m.compute_dtype) for m in layers)),commit=model.config._commit_hash)
save()
assert meta['commit']==REV and meta['devices']==['cuda:0'] and len(layers)==224
assert all(m.compute_dtype==torch.float16 and m.weight.quant_state.quant_type==arm and not m.weight.quant_state.nested and m.weight.device.index==0 for m in layers)
for i,r in enumerate(rows):
 ds=r['dataset'];key=r['id']
 dest=out/(ds+'-'+hashlib.sha256(key.encode()).hexdigest()+'.jsonl')
 if dest.exists():
  old=read(dest)
  assert all(old[k]==v for k,v in r.items()) and old['arm']==arm and old['binary']!='invalid'
  continue
 start=utc()
 msg=next(x['messages'] for x in read('source/frozen/'+ds+'/selection.json') if str(x['id'])==key)
 enc=t.apply_chat_template(msg,tokenize=True,add_generation_prompt=False,return_dict=True,return_tensors='pt')
 n=enc.input_ids.shape[-1]
 assert n==r['tokens']<=2048 and sha(enc.input_ids[0].tolist())==r['ids_sha']
 print(i,ds,key,n,flush=True)
 with torch.inference_mode():
  ids=model.generate(**enc.to('cuda:0'),do_sample=False,max_new_tokens=16,pad_token_id=t.eos_token_id)
 raw=t.decode(ids[0,n:],skip_special_tokens=True)
 match=VERDICT.search(raw)
 pred=match.group(1).lower() if match else 'invalid'
 rec=dict(r,arm=arm,start=start,end=utc(),output=raw,output_sha=hashlib.sha256(raw.encode()).hexdigest(),binary=pred,memory=mem(),revision=REV)
 tmp=dest.with_suffix('.tmp')
 with tmp.open('w') as f:
  f.write(canon(rec)+'\n');f.flush();os.fsync(f.fileno())
 tmp.replace(dest)
 print(pred,rec['memory'],flush=True)
 if mode=='pilot':assert pred!='invalid'
meta.update(end=utc(),final=mem(),passed=True)
if mode=='pilot':assert min(read(p)['memory']['free'] for p in out.glob('*.jsonl'))>512*1024**2
save()
del model,layers
gc.collect();torch.cuda.empty_cache()

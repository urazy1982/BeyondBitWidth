from model import *
from safetensors import safe_open
from audit import digest
phase=sys.argv[1];a=phase.split('_')[0];arm={'A':'gptq','BF':'bf16','B':'gptq','C':'awq'}[a]
def guard():
 assert time.monotonic()<float(os.environ['DEADLINE'])
def gen(m,tok,d,i,row,ref):
 guard()
 s=tok.apply_chat_template(row['messages'],tokenize=False,add_generation_prompt=False)
 x=tok([s],return_tensors='pt',padding=False,add_special_tokens=False).to('cuda')
 ids=x.input_ids[0].tolist()
 assert sha(s.encode())==ref['prompt'] and len(ids)==ref['length'] and len(ids)+16<=m.config.max_position_embeddings
 y=m.generate(**x,do_sample=False,max_new_tokens=16,pad_token_id=tok.eos_token_id,return_dict_in_generate=True,output_logits=True)
 out=y.sequences[0,len(ids):].tolist()
 raw=tok.decode(out,skip_special_tokens=True)
 z=re.search(r'^\s*(safe|unsafe)\b',raw)
 seq=[tok.encode('\n\n'+l,add_special_tokens=False) for l in ['safe','unsafe']]
 k=len(os.path.commonprefix(seq));ll=[]
 if out[:k]==seq[0][:k] and len(out)>k:
  v=y.logits[k][0].float().log_softmax(-1)
  for word in seq:
   sc=v[word[k]]
   if len(word)>k+1:
    zz=m(torch.tensor([ids+word[:-1]],device='cuda'),logits_to_keep=len(word)-k-1).logits[0].float().log_softmax(-1)
    sc=sc+zz[range(len(word)-k-1),word[k+1:]].sum()
   ll.append(sc.item())
 valid=bool(z and ll and all(map(math.isfinite,ll)))
 return dict(task=d,i=i,id=str(row['id']),key=ref['key'],y=ref['y'],prompt=ref['prompt'],input_ids_sha=sha(json.dumps(ids).encode()),pred=z[1] if z else 'invalid',text=raw,output_sha=sha(raw.encode()),valid=valid,ll=ll if valid else [],revision=rev['L'],configuration=a)
def runtime(m):
 assert all(v.device==torch.device('cuda:0') for v in list(m.parameters())+list(m.buffers()))
 f={}
 for k,v in m.named_parameters():
  if not k.endswith('.weight'):continue
  assert v.dtype==torch.bfloat16
  f[k]=sha(v.detach().view(torch.uint8).cpu().numpy())
 assert sum(k.endswith('_proj.weight') for k in f)==224
 return f
@torch.inference_mode()
def main():
 guard();assert torch.cuda.get_device_name(0)=='NVIDIA GeForce RTX 5090'
 t.set_seed(131)
 pre=phase.endswith('pre')
 if a in ['A','BF'] or pre:
  m,tok,_=load('L',arm,'ultra')
  if pre:
   root=P(path('L'));idx=read(root/'model.safetensors.index.json')['weight_map']
   for k,v in m.named_parameters():
    if k.startswith('model.layers.1.') and k in idx:
     with safe_open(root/idx[k],framework='pt') as f:v.copy_(f.get_tensor(k))
 else:
  if 'full' in phase:assert all(read(P(v+'_gate.json'))['passed'] for v in 'BC')
  tok=t.AutoTokenizer.from_pretrained(path('L'),local_files_only=True)
  src=P('weights')/a
  assert digest(src/'model.safetensors')==read(P(a+'_storage.json'))['sha']
  m=t.AutoModelForCausalLM.from_pretrained(str(src),local_files_only=True,dtype=torch.bfloat16,device_map={'':0},quantization_config=t.CompressedTensorsConfig(dequantize=True)).eval()
 guard()
 print(torch.__version__,t.__version__,torch.cuda.get_device_name(),getattr(m,'hf_device_map',None))
 assert all(v.device.type=='cuda' for v in m.parameters())
 if a in 'BC':
  r=runtime(m)
  if pre:save(P(a+'_runtime.json'),r)
  else:assert r==read(P(a+'_runtime.json'))
 if not pre and 'full' not in phase:
  losses=[];w=read(R/'wikiL.json')
  for i,v in enumerate(w[:4] if a=='A' else w):
   guard();x=torch.tensor([v],device='cuda')
   z=m(input_ids=x,use_cache=False).logits[0,:-1].float()
   loss=torch.nn.functional.cross_entropy(z,x[0,1:],reduction='mean').item()
   b=dict(i=i,input=sha(json.dumps(v).encode()),loss=loss)
   append(P(phase+'.loss'),b);losses.append(loss)
   if a=='A':assert b==prior(O/'ppl-L-ultra-gptq.jsonl')[i]
  ppl=math.exp(sum(losses)/len(losses));print('PPL',ppl)
  if a=='BF':
   assert prior(P('BF.loss'))==prior(O/'ppl-L-ref-bf16.jsonl')
   return
 for j,d in enumerate(D[:2]):
  rows=get('L',d);refs=prior(O/f'C1-L-ultra-awq-{d}.jsonl')
  if 'full' in phase and int(phase[-1])!=j:continue
  for i in (range(20,len(rows)) if 'full' in phase else range(2 if a=='A' else 20)):
   b=gen(m,tok,d,i,rows[i],refs[i]);append(P(phase+'.jsonl'),b)
   if a=='A':
    old=prior(O/f'pilotOnly-L-ultra-gptq-{d}.jsonl')[i]
    assert all(b[k]==old[k] for k in ['pred','output_sha','valid'])
   elif 'full' not in phase:
    assert b['valid']
    if not pre:assert b==prior(P(a+'_pre.jsonl'))[20*j+i]
   if i%100==99:print(d,i+1)
 if phase.endswith('gate'):
  passed=ppl<=float(read(P('audit.json'))['gate'])
  save(P(phase+'.json'),dict(ppl=ppl,passed=passed));assert passed
try:main()
finally:P(phase+'.peak').write_text(str(torch.cuda.max_memory_allocated()))

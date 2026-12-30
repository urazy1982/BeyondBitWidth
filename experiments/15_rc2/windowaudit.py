"""Independent rc2 Llama alignment check. No benchmark calls."""
from model import *
import pyarrow.parquet as pq
import gc
name=sys.argv[1]
root=P(path('L'));base=read(root/'config.json')
cal,arm=name.split('-')
src=root if arm=='bf16' else R/('L-'+name)
m=meta('L',arm)
cfg=read(src/'config.json');qcfg=cfg.pop('quantization_config',None);assert cfg==base
p=next((R/'wikitext/wikitext-2-raw-v1').glob('*.parquet'))
man=read(O/'wikiL.json');assert sha(p.read_bytes())==man['sha']
text='\n\n'.join(pq.ParquetFile(p).read(columns=['text']).column('text').to_pylist())
w=read(R/'wikiL.json')
assert len(w)==128 and all(len(x)==512 for x in w)
assert [sha(json.dumps(v).encode()) for v in w]==man['windows']
tok=t.AutoTokenizer.from_pretrained(root,local_files_only=True)
ids=tok(text,add_special_tokens=False,truncation=False,padding=False,verbose=False)['input_ids']
assert ids[:65536]==sum(w,[])
tokens={};layers={}
for f in [*root.glob('tokenizer*'),*root.glob('*.json')]:
 tokens[f.name]=sha(f.read_bytes())
if arm=='bf16':
 for f in sorted(root.glob('*.safetensors')):
  with f.open('rb') as h:digest=hashlib.file_digest(h,'sha256').hexdigest()
  assert read(O/'model_sources.json')[repo['L']]['weights'][f.name]==digest
  layers[f.name]=digest
else:
 assert qcfg['quant_method']=='compressed-tensors'
assert root.name==rev['L']
for d in D[:2]:
 refs=ref('L',d,'bf16')
 for row,refrow in zip(get('L',d),refs,strict=True):
  s=tok.apply_chat_template(row['messages'],tokenize=False,add_generation_prompt=False)
  assert sha(s.encode())==refrow['prompt']
  assert tok.encode(s,add_special_tokens=False)==tok.apply_chat_template(row['messages'],tokenize=True,add_generation_prompt=False)['input_ids']
model,tokenizer,config=load('L',arm,cal)
assert tokenizer.encode(text,add_special_tokens=False,verbose=False)==ids
assert model.config.vocab_size==base['vocab_size']
assert model.training is False
priorrows=prior(O/f'ppl-L-{name}.jsonl')
out=O/f'align-L-{name}.jsonl';rows=prior(out)
with torch.inference_mode():
 for i,v in enumerate(w):
  if i<len(rows):assert rows[i]['input']==man['windows'][i];continue
  x=torch.tensor([v],device='cuda');mask=torch.ones_like(x)
  a=model(input_ids=x,attention_mask=mask,labels=x.clone(),use_cache=False)
  logits=a.logits[0,:511].double();y=x[0,1:]
  val=(torch.logsumexp(logits,dim=-1)-logits[torch.arange(511,device='cuda'),y]).mean().item()
  built=a.loss.item()
  old=priorrows[i];assert old['input']==man['windows'][i]
  r=dict(i=i,input=old['input'],mask_sum=512,targets=511,original=old['loss'],builtin=built,independent=val,diff=val-old['loss'])
  append(out,r);rows.append(r)
  del a,logits
err=max(abs(z['diff']) for z in rows)
method=max(abs(z['independent']-z['builtin']) for z in rows)
score=math.exp(sum(z['independent'] for z in rows)/128)
save(out.with_suffix('.json'),dict(m,checkpoint=name,weights=layers,tokenizer_files=tokens,input_sha=man['sha'],output_sha=sha(out.read_bytes()),end=time.time(),ppl=score,max_delta=err,max_method_delta=method,window=512,stride=512,targets=511*128,formatted=False,batch=1,special_tokens=False,template_parity=1950,mask='explicit ones, causal',base_config_match=True))
print(name,score,err,method)
assert method<1e-4 and err<1e-4

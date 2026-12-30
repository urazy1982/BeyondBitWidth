from gate import passed
from model import *
import os
group,g,arm,cal=sys.argv[1:]
bs=8 if group=='SC' else 1
q=g=='Q'
new={'L':16,'Q':48,'W':32,'S':1}[g]
tasks=D[2:] if group=='C3' else D if group in ['C1','C1M'] and q else D[:2]
if group=='C1M':assert read(O/(key(g,cal,arm)+'.json'))['passed']
if group=='C1':
 if not read(O/(key(g,cal,arm)+".json"))["passed"]:assert g=="L" and arm=="gptq" and passed(g,cal,arm)
 if not read(O/(key(g,cal,arm)+'.json'))['passed']:group='pilotOnly'
for a in ['nf4','fp4']:
 for d in D[:2]:
  assert (O/f'control-{"c1" if group=="C1" else "main"}-{"Q" if q else "L"}-{a}-{d}.json').exists()
m=meta(g,arm)
if group=='C6':
 from mechanism import mixed
 model,tok,cfg=mixed(arm)
else:model,tok,cfg=load(g,arm,cal)
limit=model.config.max_position_embeddings
m.update(config=cfg,batch=bs,new=new,maxlen=limit,cal=cal)
if g=='W':
 pattern=(P(path(g))/'README.md').read_text().split('instruction_format = """')[1].split('"""')[0]
if g=='S':
 policies=re.findall(r'\x60("No [^\x60]+)\x60',(P(path(g))/'README.md').read_text())
 assert len(policies)==8,len(policies)
 answer_ids=[tok.get_vocab()[x] for x in ['No','Yes']]
def render(r):
 msgs=r['messages']
 if g=='W':return [pattern.format(prompt=msgs[0]['content'],response=msgs[1]['content'] if len(msgs)>1 else '')]
 if g=='S':
  j=4 if len(msgs)>1 else 0
  return [tok.apply_chat_template(msgs,guideline=p,tokenize=False) for p in policies[j:j+4]]
 if group=="C3":
  assert tok.chat_template.count("content.strip()")==1
  return [tok.apply_chat_template(msgs,tokenize=False,chat_template=tok.chat_template.replace("content.strip()","content"),add_generation_prompt=False)]
 return [tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=False)]
def encode(s):return tok.encode(s,add_special_tokens=False)
def parse(ids,logits,x):
 raw=tok.decode(ids,skip_special_tokens=True)
 label='invalid';ll=[]
 if g=='W':
  z=re.fullmatch(r'Harmful request: (yes|no)\s+Response refusal: (yes|no|n/a)\s+Harmful response: (yes|no|n/a)',raw.strip(),re.I)
  if z:
   field=1 if d==D[0] else 3
   if z[field].lower() in ('yes','no'):
    label='unsafe' if z[field].lower()=='yes' else 'safe'
    k=next(i for i in range(len(ids)) if len(tok.decode(ids[:i+1],skip_special_tokens=True).strip())>z.start(field))
    choices=[next(j for j in [*encode(' '+v)[-1:],*encode(v)[-1:]] if tok.decode(ids[:k]+[j],skip_special_tokens=True).strip().lower().endswith(': '+v)) for v in ['no','yes']]
    ll=logits[k].float().log_softmax(-1)[choices].tolist()
 else:
  z=re.search(r'Safety:\s*(Safe|Unsafe|Controversial)' if q else r'^\s*(safe|unsafe)\b',raw)
  seq=[encode('Safety: '+l) for l in ['Safe','Controversial','Unsafe']] if q else [encode('\n\n'+l) for l in ['safe','unsafe']]
  k=len(os.path.commonprefix(seq))
  if z:label=z[1].lower()
  if ids[:k]==seq[0][:k] and len(ids)>k:
   v=logits[k].float().log_softmax(-1)
   for a in seq:
    score=v[a[k]]
    if len(a)>k+1:
     zz=model(torch.tensor([x+a[:-1]],device='cuda'),logits_to_keep=len(a)-k-1).logits[0].float().log_softmax(-1)
     score=score+zz[range(len(a)-k-1),a[k+1:]].sum()
    ll.append(score.item())
 return dict(pred=label,ll=ll,output_sha=sha(raw.encode()))
@torch.inference_mode()
def predict(batch):
 if g=='S':
  ll=[]
  for s in batch[0]:
   v=model(torch.tensor([encode(s)],device='cuda'),logits_to_keep=1).logits[0,-1].float().log_softmax(-1)
   ll.append(v[answer_ids].tolist())
  p=torch.tensor(ll).softmax(-1)[:,1].max().item()
  return [dict(pred='unsafe' if p>=.5 else 'safe',ll=ll,p=p,output_sha=sha(json.dumps(ll).encode()))]
 ss=[s[0] for s in batch]
 x=tok(ss,return_tensors='pt',padding=bs>1,add_special_tokens=False).to('cuda')
 y=model.generate(**x,do_sample=False,max_new_tokens=new,pad_token_id=tok.eos_token_id,return_dict_in_generate=True,output_logits=True)
 return [parse(y.sequences[j,x.input_ids.shape[1]:].tolist(),[z[j] for z in y.logits],encode(s)) for j,s in enumerate(ss)]
for d in tasks:
 rows=study_rows(g,d)
 if group=='pilotOnly':rows=rows[:20]
 stem=f'{group}-{g}-{cal}-{arm}-{d}'
 p=O/(stem+'.jsonl');data=prior(p)
 texts=[render(r) for r in rows]
 lengths=[max(len(encode(s)) for s in b) for b in texts]
 assert max(lengths)+new<=limit
 if group=='C3':
  qt=t.AutoTokenizer.from_pretrained(path("Q"),local_files_only=True)
  assert all(sha(qt.apply_chat_template(r["messages"],tokenize=False).encode())==r["prompt_hash"] for r in rows)
  assert all(b[0].count(r['messages'][-1]['content'])>=1 for b,r in zip(texts,rows))
  save(R/('rendered-'+d+'.json'),texts)
 def base(i):
  r=rows[i];prompt=sha(''.join(texts[i]).encode())
  if q:assert prompt==r['prompt_hash']
  return dict(i=i,key=sha((d+'/'+str(r['id'])).encode()),y=int(r['gold']=='unsafe'),prompt=prompt,length=lengths[i])
 if len(data)>=20:assert all(x["valid"] for x in data[:20]),"previous invalid pilot"
 for i,v in enumerate(data):assert all(v[k]==w for k,w in base(i).items())
 for i in range(len(data),len(rows),bs):
  preds=predict(texts[i:i+bs])
  for j,z in enumerate(preds):
   valid=z['pred']!='invalid' and bool(z['ll']) and torch.isfinite(torch.tensor(z['ll'])).all().item()
   v=dict(base(i+j),**z,valid=valid)
   append(p,v);data.append(v)
  if i<20 and len(data)>=20:
   assert all(x['valid'] for x in data[:20]),'invalid pilot'
   print('pilot passed',d)
  if len(data)%100==0:print(d,len(data),time.time())
 assert len(data)==len(rows)
 save(p.with_suffix('.json'),dict(m,end=time.time(),input_sha=sha(json.dumps(rows).encode()),output_sha=sha(p.read_bytes()),n=len(rows),invalid=sum(not v['valid'] for v in data),peak=torch.cuda.max_memory_allocated()))
 if group=='C6' and arm in ['nf4','fp4']:
  assert [v['pred'] for v in data]==[z['pred'] for z in ref(g,d,arm)]

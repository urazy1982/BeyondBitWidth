from common import *
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(path('L'),local_files_only=True)
r={}
for d in D[:2]:
 out=[]
 for i,(row,n,f) in enumerate(zip(get('L',d),ref('L',d,'nf4'),ref('L',d,'fp4'),strict=True)):
  s=tok.apply_chat_template(row['messages'],tokenize=False,add_generation_prompt=False)
  assert sha(s.encode())==n['prompt']==f['prompt']
  assert str(n['id'])==str(row['id'])==str(f['id']) and n['gold']==f['gold']==row['gold']
  ids=tok.encode(s,add_special_tokens=False)
  if i==0:print(len(ids),ids[0]==tok.bos_token_id,ids==tok.encode(s,add_special_tokens=True),tok.bos_token_id is None)
  assert len(ids)+16<8192
  out.append(dict(i=i,id=sha((d+'/'+str(row['id'])).encode()),prompt=n['prompt'],ids_sha=sha(json.dumps(ids).encode()),y=int(n['gold']=='unsafe'),nf4=[n['pred'],sha(n['output'].encode())],fp4=[f['pred'],sha(f['output'].encode())]))
 r[d]=out
 print(d,len(out))
save(P('reference.json'),r)

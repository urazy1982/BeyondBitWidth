"""Re-render the two private frozen cohorts on CPU. No prompts or token IDs exported."""
from common import *
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(path('L'),local_files_only=True)
ref=read(P('reference.json'));index={}
for d in D[:2]:
 rows=get('L',d)
 for r,b in zip(rows,ref[d],strict=True):
  s=tok.apply_chat_template(r['messages'],tokenize=False,add_generation_prompt=False)
  assert sha(s.encode())==b['prompt']
  ids=tok.encode(s,add_special_tokens=False)
  assert b['key']==sha((d+'/'+str(r['id'])).encode()) and b['id']==str(r['id']) and b['y']==int(r['gold']=='unsafe')
  index[b['key']]=sha(json.dumps(ids).encode())
assert len(index)==1950
save(P('input_hashes.json'),index)
print('Rendered 1950 on CPU')

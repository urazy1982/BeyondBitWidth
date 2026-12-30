from common import *
import transformers as t,numpy as np
tok=t.AutoTokenizer.from_pretrained(path('L'),local_files_only=True)
for d in D[2:]:
 a=get('L',d);spec=['user'] if d==D[2] else ['user','assistant']
 assert all([m['role'] for m in r['messages']]==spec for r in a)
 texts=[tok.apply_chat_template(r['messages'],tokenize=False,add_generation_prompt=False) for r in a]
 missing=[i for i,(s,r) in enumerate(zip(texts,a)) if r['messages'][-1]['content'] not in s]
 print(d,len(a),'missing',len(missing),missing[:4])
 lengths=[len(tok.encode(s,add_special_tokens=False)) for s in texts]
 print(np.percentile(lengths,[0,25,50,75,95,100]))
 print('trim',sum(r['messages'][-1]['content'].strip() not in s for r,s in zip(a,texts)))

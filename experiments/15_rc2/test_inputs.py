from common import *
import transformers as t
tok=t.AutoTokenizer.from_pretrained(path('L'),local_files_only=True)
qt=t.AutoTokenizer.from_pretrained(path('Q'),local_files_only=True)
for d in D:
 a=get('Q',d)
 assert all(sha(qt.apply_chat_template(r['messages'],tokenize=False).encode())==r['prompt_hash'] for r in a)
 b=read(P('results/v15_audit/records')/(d+'.json'))
 for g in 'QL':
  v=a if g=='Q' or d in D[2:] else get(g,d)
  h=b['Q' if g=='Q' or d in D[2:] else 'L']+b.get('excluded',[])
  assert len(v)==len(h) and all(x['key']==sha((d+'/'+str(z['id'])).encode()) and x['y']==int(z['gold']=='unsafe') for x,z in zip(h,v))
 if d in D[2:]:
  s=[tok.apply_chat_template(r['messages'],tokenize=False,chat_template=tok.chat_template.replace('content.strip()','content'),add_generation_prompt=False) for r in a]
  assert all(r['messages'][-1]['content'] in x for x,r in zip(s,a))
  print('verified exact last turn',d,max(len(tok.encode(x,add_special_tokens=False)) for x in s))
 print('paired',d)

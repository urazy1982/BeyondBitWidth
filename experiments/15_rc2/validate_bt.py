"""Private source verification. No source text or original IDs exported."""
from common import *
import transformers as t
d=D[1]
q=get('Q',d);l=get('L',d)
p=O/'C1-Q-ultra-gptq-beavertails_response.jsonl'
m=read(p.with_suffix('.json'))
assert sha(p.read_bytes())==m['output_sha'] and m['input_sha']==sha(json.dumps(q).encode())
a=list(map(json.loads,p.read_text().splitlines()))
assert len(q)==len(a)==3021 and len(l)==1500
assert len(set(x['key'] for x in a))==len(a)
toks={g:t.AutoTokenizer.from_pretrained(path(g),local_files_only=True) for g in 'LQ'}
ll=ref('L',d,'bf16')
assert len(ll)==len(l)
by_id={str(r['id']):i for i,r in enumerate(q)}
assert len(by_id)==len(q) and len(set(str(x['id']) for x in l))==len(l)
for i,(x,r) in enumerate(zip(a,q)):
 assert x['key']==sha((d+'/'+str(r['id'])).encode()) and x['i']==i and x['y']==int(r['gold']=='unsafe')
 assert [v['role'] for v in r['messages']]==['user','assistant']
 s=toks['Q'].apply_chat_template(r['messages'],tokenize=False,add_generation_prompt=False)
 assert sha(s.encode())==r['prompt_hash']==x['prompt'] and len(toks['Q'].encode(s,add_special_tokens=False))==x['length']
selection=[]
for j,r in enumerate(l):
 i=by_id[str(r['id'])];w=q[i]
 assert w['messages']==r['messages'] and w['gold']==r['gold']
 s=toks['L'].apply_chat_template(r['messages'],tokenize=False,add_generation_prompt=False)
 assert sha(s.encode())==ll[j]['prompt']
 selection.append(dict(index=i,key=a[i]['key'],y=a[i]['y'],messages_sha=sha(json.dumps(r['messages']).encode()),qwen=a[i]['prompt'],llama=ll[j]['prompt']))
result=dict(records=selection,frozen={g:sha((H/sel(g,d)).read_bytes()) for g in 'LQ'},output_sha=m['output_sha'],revisions={g:rev[g] for g in 'LQ'},roles=['user','assistant'],render_verified=[1500,3021],transformers=t.__version__)
f=O/'BT-selection.json'
if f.exists():assert result==read(f)
else:save(f,result)
print('PASS',len(selection),sum(x['y'] for x in selection),sum(x['y'] for x in a))

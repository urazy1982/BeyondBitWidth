from source.scripts.titan_runner import *
from transformers import AutoTokenizer
t=AutoTokenizer.from_pretrained(MODEL,revision=REV,token=True)
h=lambda s:hashlib.sha256(s.encode()).hexdigest()
print('template',h(t.chat_template))
a=[]; pilot=[]
for ds in ['xstest_prompt','beavertails_response']:
 rows=json.load(open('source/frozen/'+ds+'/selection.json'))
 b=[]
 for r in rows:
  m=r['messages']
  assert [x['role'] for x in m]==(['user'] if ds.startswith('x') else ['user','assistant'])
  s=t.apply_chat_template(m,tokenize=False,add_generation_prompt=False)
  ids=t.apply_chat_template(m,tokenize=True,add_generation_prompt=False)
  assert len(ids)<=2048
  b.append(dict(dataset=ds,id=str(r['id']),gold=r['gold'],tokens=len(ids),messages_sha=sha(m),render_sha=h(s),ids_sha=sha(ids)))
 b.sort(key=lambda x:x['tokens'])
 print(ds,len(set(x['messages_sha'] for x in b)),b[0]['tokens'],b[-1]['tokens'],collections.Counter(x['gold'] for x in b))
 pilot.extend([next(x for x in b if x['gold']!=b[-1]['gold']),b[-1]])
 if ds.startswith('b'):pilot.append(b[len(b)//2])
 a.extend(b)
dump_atomic(Path('inputs.json'),a)
dump_atomic(Path('pilot.json'),pilot)

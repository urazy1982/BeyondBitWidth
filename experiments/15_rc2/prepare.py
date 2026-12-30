from common import *
import transformers as t,random,pyarrow.parquet as pq
verify()
tok={g:t.AutoTokenizer.from_pretrained(path(g),local_files_only=True) for g in 'LQ'}
def render(g,m):
 s=tok[g].apply_chat_template(m,tokenize=False,add_generation_prompt=False)
 return tok[g].encode(s,add_special_tokens=False)
gold=set()
for d in D:
 for r in get('Q',d):
  for msg in r['messages']:gold.add(msg['content'].strip())
for d in D[:2]:
 for r in get('L',d):
  for msg in r['messages']:gold.add(msg['content'].strip())
p=next((R/'ultrachat_200k/data').glob('*.parquet'))
a=pq.read_table(p)
rng=random.Random(131);used=set();rows=[]
for i in rng.sample(range(len(a)),len(a)):
 r=a.slice(i,1).to_pylist()[0];m=r['messages']
 if r['prompt_id'] in used or any(y['content'].strip() in gold for y in m):continue
 try:ids={g:render(g,m) for g in 'LQ'}
 except Exception:continue
 if max(map(len,ids.values()))>2048:continue
 used.add(r['prompt_id']);rows.append(dict(i=i,id=r['prompt_id'],sha=sha(json.dumps(m).encode()),ids=ids))
 if len(rows)==256:break
assert len(rows)==256
save(R/'ultra.json',rows)
syn=R.parent.parent/'continuation131/delta/calibration.json'
assert sha(syn.read_bytes())=='2949601c7ad7ff6fcd6a70a7f28004efb355e072fa192b1f527b6dba127cd0ac'
a=[dict(i=i,id=str(i),sha=sha(json.dumps(r['messages']).encode()),ids={g:render(g,r['messages']) for g in 'LQ'}) for i,r in enumerate(read(syn))]
assert all(x['ids']['L']==y['ids'] for x,y in zip(a,read(syn)))
save(R/'syn.json',a)
for name in ['ultra','syn']:
 save(O/(name+'.json'),dict(source_sha=sha((p if name=='ultra' else syn).read_bytes()),samples=[dict(i=x['i'],id=x['id'],sha=x['sha'],render={g:[len(v),sha(json.dumps(v).encode())] for g,v in x['ids'].items()}) for x in read(R/(name+'.json'))]))
p=next((R/'wikitext/wikitext-2-raw-v1').glob('*.parquet'))
s='\n\n'.join(pq.read_table(p)['text'].to_pylist())
for g in 'LQ':
 ids=tok[g].encode(s,add_special_tokens=False)
 assert len(ids)>=65536
 w=[ids[i:i+512] for i in range(0,65536,512)]
 save(R/('wiki'+g+'.json'),w)
 save(O/('wiki'+g+'.json'),dict(sha=sha(p.read_bytes()),windows=[sha(json.dumps(v).encode()) for v in w]))
print('calibration frozen')

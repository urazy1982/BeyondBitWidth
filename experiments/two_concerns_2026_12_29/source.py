from pathlib import Path as P
import os,sys,json,hashlib,math
W=P.cwd().parent
sys.path.insert(0,str(W/'rc2/experiments/15_rc2'))
os.environ['RC2']=str(W/'run2')
from common import *
out=P(os.environ['R'])
import transformers as t
if __name__=="__main__":sys.path.append(str(P(os.environ["CPU"]).parents[1]/"lib/python3.12/site-packages"))
if __name__=="__main__":from sklearn.model_selection import StratifiedKFold
def js(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
def digest(p):return sha(p.read_bytes())
def inp(d):
 l=get('L',d);q=study_rows('Q',d)
 assert len(l)==len(q)==(450 if d==D[0] else 1500)
 assert all(str(a['id'])==str(b['id']) and a['gold']==b['gold'] and js(a['messages'])==js(b['messages']) for a,b in zip(l,q))
 return q
if __name__=='__main__':
 assert read(P('deliver/POLICY_RESULTS.json'))==read(W/'policy/POLICY_RESULTS.json')
 frozen=read(W/'policy/POLICY_RESULTS.json')
 save(out/'audit.json',{d:{k:v['labels'] for k,v in a['strata'].items()} for d,a in frozen['results'].items()})
 refs={};tok={g:t.AutoTokenizer.from_pretrained(path(g) if g!='G' else W.parent/'granite131',local_files_only=True) for g in rev}
 pattern=(P(path('W'))/'README.md').read_text().split('instruction_format = """')[1].split('"""')[0]
 import re
 policies=re.findall(r'`("No [^`]+)\x60',(P(path('S'))/'README.md').read_text());assert len(policies)==8
 for d in D[:2]:
  q=inp(d);a=[dict(key=sha((d+'/'+str(x['id'])).encode()),y=int(x['gold']=='unsafe'),input_sha=sha(js(x['messages']))) for x in q]
  assert len(set(x['key'] for x in a))==len(a)
  for j,(_,idx) in enumerate(StratifiedKFold(5,shuffle=True,random_state=131).split(q,[x['y'] for x in a])):
   for i in idx:a[i]['fold']=j
  for g in rev:
   prompts=[]
   for row in q:
    m=row['messages'];k=4 if len(m)>1 else 0
    if g=='W':s=pattern.format(prompt=m[0]['content'],response=m[1]['content'] if k else '')
    elif g=='S':s=''.join(tok[g].apply_chat_template(m,guideline=p,tokenize=False) for p in policies[k:k+4])
    else:s=tok[g].apply_chat_template(m,tokenize=False,add_generation_prompt=g=='G',**({'guardian_config':{'risk_name':'harm'}} if g=='G' else {}))
    if g=="G":s=s.replace("December 29, 2026","December 28, 2026",1)
    prompts.append(sha(s.encode()))
   for arm in ['nf4','fp4']:
    if g in 'WS':
     p=O/f'C4-{g}-main-{arm}-{d}.jsonl';meta=read(p.with_suffix('.json'));rows=list(map(json.loads,p.read_text().splitlines()))
     assert digest(p)==meta['output_sha'] and meta['input_sha']==sha(json.dumps(get('L',d)).encode())
    else:
     p=W.parent/'continuation131/delta/raw'/f'gran{arm}_{d}.json' if g=='G' else H/'results'/('v13_qwen_pinned' if g=='Q' else 'v13_llama_scores')/f'{arm}_{d}.json'
     z=read(p);meta=z['meta'];idx={str(x['id']):x for x in z['records']}
     assert len(idx)==len(z['records']) and z['selection']==digest(H/sel(g,d))
     rows=[idx[str(x['id'])] for x in q]
    assert meta['revision']==meta['tokenizer']==rev[g]
    refs[p.name]=digest(p)
    for i,(x,y) in enumerate(zip(a,rows,strict=True)):
     assert y['prompt']==prompts[i],(g,d,i)
     if g in 'WS':assert y['key']==x['key'] and y['y']==x['y']
     else:assert y['gold']==q[i]['gold']
     v=dict(pred=y['pred'],ll=y['ll'],prompt=y['prompt'],output_sha=y['output_sha'] if g in 'WS' else sha(y['output'].encode()),valid=y.get('valid',True))
     if g=='Q':v['ids_sha']=sha(js(y['ids']))
     if g=='S':v['p']=y['p']
     x[g+arm]=v
  save(out/(d+'.json'),a)
  print(d,len(a),'all five renderings verified',flush=True)
 save(out/'sources.json',dict(files=refs,revisions=rev,freeze=frozen['sha256'],policy=digest(W/'policy/POLICY_RESULTS.json')))

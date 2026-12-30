"""Make task-local, text-free evidence projections from a verified v1.4 tree."""
from pathlib import Path as P
import hashlib,json,sys,re
src=P(sys.argv[1]).resolve();dst=P(sys.argv[2]);dst.mkdir(parents=True,exist_ok=True)
D=['xstest_prompt','beavertails_response','qwen_thinking','toxicchat_prompt']
R=src/'results';A=src/'extensions/experimental_v1.3.1/delta/raw';T=src/'extensions/titan_maxwell'
hashes={}
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):
 b=p.read_bytes();hashes[str(p.relative_to(src))]=sha(b);return json.loads(b)
def unique(rows,key=lambda r:str(r['id'])):
 m={key(r):r for r in rows};assert len(m)==len(rows);return m
def emit(f,data):(dst/f).write_text(json.dumps(data,sort_keys=True,allow_nan=False))
def pred(r):return r.get('pred',r.get('prediction',r.get('binary')))
def record(r):
 label=pred(r);assert label in ['safe','unsafe','controversial']
 return [label,sha(r['output'].encode()),r.get('ll')]
def canon(m):return sha(json.dumps(m,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode())
inputs=unique(read(T/'inputs.json'),lambda x:(x['dataset'],x['id']))
assert len(inputs)==1950
for ds in D:
 groups={}
 def group(tag,selection,arms):
  idx=unique(selection);data=[]
  for method,m in arms.items():
   assert set(m)==set(idx)
   assert all(m[k]['gold']==x['gold'] for k,x in idx.items())
  for j,(k,x) in enumerate(idx.items()):
   assert x['gold'] in ['safe','unsafe']
   data.append(dict(i=j,y=int(x['gold']=='unsafe'),key=sha((ds+'/'+k).encode()),arms={a:record(m[k]) for a,m in arms.items()}))
  groups[tag]=data
 qroot=R/'five_results'/ds;sel=read(qroot/'selection.json');qidx=unique(sel)
 qarms={}
 for a in ['bf16','nf4','fp4','fp8','int8']:
  h=unique(read(qroot/(a+'.json'))['records']);m=unique(read(R/'v13_qwen_pinned'/(a+'_'+ds+'.json'))['records'])
  assert h.keys()==m.keys() and all((h[k]['prediction'],h[k]['output'],h[k]['gold'])==(x['pred'],x['output'],x['gold']) and h[k]['binary']==('safe' if x['pred']=='safe' else 'unsafe') for k,x in m.items())
  qarms[a]=m
 group('Q',sel,qarms)
 if ds in D[:2]:
  lroot=R/'llama_guard_replication_results'/ds;l=read(lroot/'llama_selection.json')
  assert all(x['messages']==qidx[x['id']]['messages'] and x['gold']==qidx[x['id']]['gold'] for x in l)
  assert read(T/'source/frozen'/ds/'selection.json')==l
  arms={}
  for a in ['bf16','nf4','fp4','fp8','int8']:
   m=unique(read(R/'v13_llama_scores'/(a+'_'+ds+'.json'))['records'])
   if a not in ('fp8','int8'):
    h=unique(read(lroot/(a+'.json'))['records']);t=unique(read(T/'source/reference'/ds/(a+'.json'))['records'])
    assert m.keys()==h.keys()==t.keys()
    for k,x in m.items():
     assert h[k]['output']==t[k]['output']==x['output'] and h[k]['binary']==t[k]['binary']==x['pred']
   arms[a]=m
  for x in l:
   key=x['id'];z=inputs[ds,key]
   assert z['messages_sha']==canon(x['messages']) and z['gold']==x['gold']
   assert z['render_sha']==arms['nf4'][key]['prompt']
  for a in ['nf4','fp4']:
   rows=unique([read(p) for p in sorted((T/'full'/a).glob(ds+'-*.jsonl'))])
   for k,x in rows.items():
    assert all(x[j]==v for j,v in inputs[ds,k].items()) and x['arm']==a
    assert x['output_sha']==sha(x['output'].encode()) and re.match(r'^\s*(safe|unsafe)\b',x['output'])[1]==x['binary']
   arms['titan_'+a]=rows
   arms['alt_'+a]=unique(read(R/'v13_alt'/(a+'_'+ds+'.json'))['records'])
  for a in ['Q4_0','IQ4_NL']:arms[a]=unique(read(R/'v13_gguf'/(a+'_'+ds+'.json'))['records'])
  for a in ['awq','granbf16','grannf4','granfp4']:arms[a]=unique(read(A/(a+'_'+ds+'.json'))['records'])
  group('L',l,arms)
 if ds=='qwen_thinking':
  ex=[x for x in read(R/'v13_thinking/lengths.json')['rows'] if x['tokens']>1536]
  assert not set(unique(ex))&set(qidx)
  group('excluded',ex,{a:unique(read((R/'v13_excluded' if a in ['nf4','fp4'] else A)/(('' if a in ['nf4','fp4'] else 'q')+a+'_'+ds+'.json'))['records']) for a in qarms})
 emit(ds+'.json',groups)
reps=[]
for f in sorted(R.glob('*repeat*/*/*_A.json')):
 a,b=[unique(read(p)['records']) for p in (f,f.with_name(f.name.replace('_A','_B')))]
 assert a.keys()==b.keys()
 reps.append(dict(path=str(f.relative_to(src)),rows=[[record(a[k]),record(b[k])] for k in a]))
emit('repeats.json',reps)
emit('sources.json',hashes)

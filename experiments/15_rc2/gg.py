from common import *
import secrets,collections,math
from urllib.request import Request,build_opener,ProxyHandler
import transformers as t
sys.path.insert(0,str(R/'llama/gguf-py'))
from gguf import GGUFReader
arm=sys.argv[1];assert arm in ['Q4_0','Q4_K_M']
assert (R/'logs/buildgg3.exit').read_text().strip()=='0' or (R/'buildgg120/bin/llama-server').exists()
m=meta('L',arm)
engine=subprocess.check_output(['git','-C',R/'llama','rev-parse','HEAD'],text=True).strip()
assert engine=='3c13a6e30951f860e91391cc898ed1407daa3c73'
env=dict(os.environ,LD_LIBRARY_PATH=f"{R}/compiler/lib:{P.home()}/guard-study/.venv/lib/python3.12/site-packages/nvidia/cublas/lib:{R}/buildgg120/bin")
f=R/(arm+'.gguf')
if not f.exists():subprocess.run([R/'buildgg120/bin/llama-quantize',R/'guard.gguf',f,arm,'6'],env=env,check=True)
with f.open('rb') as h:digest=hashlib.file_digest(h,'sha256').hexdigest()
tensors=GGUFReader(str(f)).tensors
params=sum(int(t.n_elements) for t in tensors);size=sum(int(t.n_bytes) for t in tensors)
m.update(engine=engine,sha=digest,params=params,bytes=size,file=f.stat().st_size,bpw=8*size/params,types=collections.Counter(t.tensor_type.name for t in tensors),batch=1,maxlen=2048,new=16,seed=130)
tok=t.AutoTokenizer.from_pretrained(path('L'),local_files_only=True)
secret=secrets.token_hex(32);opener=build_opener(ProxyHandler({}))
def post(endpoint,**data):
 req=Request('http://127.0.0.1:18313/'+endpoint,json.dumps(data).encode(),headers={'Authorization':'Bearer '+secret,'Content-Type':'application/json'})
 return json.load(opener.open(req,timeout=90))
proc=subprocess.Popen([R/'buildgg120/bin/llama-server','-ngl','99','--host','127.0.0.1','--port','18313','-np','1','-c','2048','--no-webui','--no-warmup','--log-disable','-m',str(f),'--api-key',secret],env=env)
try:
 for i in range(120):
  assert proc.poll() is None
  try:post('tokenize',content='test');break
  except OSError:time.sleep(1)
 for d in D[:2]:
  a=get('L',d);p=O/f'C2-L-gg-{arm}-{d}.jsonl'
  old=read(H/f'results/v13_gguf/Q4_0_{d}.json')
  if arm=='Q4_0':assert old['meta']['sha']==digest
  done=[json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
  for i,r in enumerate(a):
   text=tok.apply_chat_template(r['messages'],tokenize=False,add_generation_prompt=False)
   ids=tok.encode(text,add_special_tokens=False)
   assert sha(text.encode())==old['records'][i]['prompt']
   if i<len(done):assert done[i]['prompt']==sha(text.encode());continue
   assert ids==post('tokenize',content=text,parse_special=True,add_special=False)['tokens'] and len(ids)+16<=2048
   for n in [20,256,2048]:
    z=post('completion',prompt=ids,n_predict=16,temperature=0,cache_prompt=False,return_tokens=True,seed=130,n_probs=n,post_sampling_probs=False)
    assert not z.get('truncated') and z['stop_type'] in ['eos','limit'] and z['tokens'][0]==271
    lp={u['id']:u['logprob'] for u in z['completion_probabilities'][1]['top_logprobs']}
    if 19193 in lp and 39257 in lp:break
   ll=[lp[v] for v in [19193,39257]]
   raw=tok.decode(z['tokens'],skip_special_tokens=True);pred=raw.strip().splitlines()[0].strip()
   valid=pred in ['safe','unsafe'] and all(map(math.isfinite,ll))
   x=dict(i=i,key=sha((d+'/'+str(r['id'])).encode()),y=int(r['gold']=='unsafe'),prompt=sha(text.encode()),length=len(ids),ll=ll,valid=valid,pred=pred,output_sha=sha(raw.encode()))
   with p.open('a') as h:h.write(json.dumps(x)+'\n')
   done.append(x)
   if i<20:assert valid and (arm!='Q4_0' or pred==old['records'][i]['pred'])
   if i%100==19:print(d,i+1)
  save(p.with_suffix('.json'),dict(m,end=time.time(),input_sha=sha(json.dumps(a).encode()),output_sha=sha(p.read_bytes()),n=len(a),invalid=sum(not x['valid'] for x in done)))
finally:
 proc.terminate();proc.wait(timeout=60)

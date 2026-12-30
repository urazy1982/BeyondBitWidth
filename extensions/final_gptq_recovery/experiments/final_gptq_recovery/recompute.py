import csv,sys,json,hashlib,math,re
from pathlib import Path as P
from decimal import Decimal
from scipy.stats import binomtest
from tango import tango
def read(p):return json.loads(P(p).read_text())
def rows(p):return [json.loads(l) for l in P(p).read_text().splitlines()]
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def emit(name,v):
 p=P(name+'.json')
 if '--write' in sys.argv:p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
 else:assert read(p)==v,name
ref=read('reference.json');audit=read('audit.json')
inputs=read('input_hashes.json');direct=read('direct_cpu_check.json')
ds=['xstest_prompt','beavertails_response']
assert rows('BF.loss')==ref['ref-bf16'] and rows('A.loss')==ref['ultra-gptq'][:4]
assert len(rows('A.jsonl'))==4
for z in rows('A.jsonl'):
 r=ref[z['task']+'_A'][z['i']]
 assert z['output_sha']==sha(z['text'])==r['output_sha'] and z['pred']==r['pred']
bf=[z['loss'] for z in rows('BF.loss')]
assert len(bf)==128 and str(Decimal(str(math.exp(sum(bf)/128)))*Decimal('1.15'))==audit['gate']
pp={'gate':audit['gate'],'unit':'nats per next token, 511 targets per window','arms':{}}
for a,p in [('BF','BF.loss'),('archived A','ultra-gptq'),('archived AWQ','ultra-awq'),('B','B_gate.loss'),('C','C_gate.loss')]:
 w=ref[p] if p in ref else rows(p)
 assert [(v['i'],v['input']) for v in w]==[(v['i'],v['input']) for v in ref['ref-bf16']]
 nll=[v['loss'] for v in w];mu=sum(nll)/128;per=math.exp(mu)
 diff=[x-y for x,y in zip(nll,bf)]
 order=sorted(range(128),key=lambda i:-diff[i])
 rec=dict(mean_nll=mu,ppl=per,ratio=per/math.exp(sum(bf)/128),passed=per<=float(audit['gate']),differences=diff,worst=order[0],worst_delta=diff[order[0]],worst32=order[:32],worst32_signed_share=sum(diff[i] for i in order[:32])/sum(diff) if sum(diff) else None,higher=sum(x>0 for x in diff))
 if a in ('B','C'):
  assert rec['passed'] and read(a+'_gate.json')==dict(ppl=per,passed=True)
  if a=='B':rec['exact_prior_windows']=sum(x==y for x,y in zip(nll,ref['prior_restoration']))
 pp['arms'][a]=rec
emit('RECOVERY_PERPLEXITY_RESULTS',pp)
storage={'BF':dict(packed=0,bf16=224,projected_bpw=16,projected_bytes=6979321856*2,model_bytes=ref['BF_bytes']),'runtime':'Transformers CompressedTensorsConfig(dequantize=True), BF16 on cuda:0. Model bytes count safetensors including headers. Projected bpw includes shape, scale and zero point tensors.'}
for a,arm in zip('BC',['gptq','awq']):
 v=read(a+'_storage.json');m=v['mapping'];cfg=v['config']['quantization_config'];r=read(a+'_runtime.json')
 assert direct[a]['direct_byte_checks']==len(m) and direct[a]['original_bf16']==9 and direct[a]['weight_file_bytes']==v['mixed']['model_bytes']
 assert len(r)==291 and len(m)==291+217*3
 assert v['sha']==v['files']['model.safetensors']
 assert ref['calibration']['BC'.index(a)]['sha']==audit['hashes']['L-ultra-'+arm+'/model.safetensors']
 q=next(iter(cfg['config_groups'].values()))['weights']
 assert q['num_bits']==4 and q['group_size']==128 and not q['symmetric']
 for k,b in m.items():
  assert b['source']==('BF16' if k.startswith('model.layers.1.') else arm)
  if k.endswith('.weight'):assert b['sha']==r[k]
 for i in range(32):
  names=[k[:-7] for k in r if k.startswith(f'model.layers.{i}.') and k.endswith('_proj.weight')]
  assert len(names)==7
  for k in names:
   assert (k in cfg['ignore'])==(i==1)
   assert {s[len(k)+1:] for s in m if s.startswith(k+'.')}==({'weight'} if i==1 else {'weight_'+s for s in ['scale','zero_point','packed','shape']})
 for name,mm in [('mixed',m),('original',{**{k:b for k,b in m.items() if b['source']==arm},**v['removed']})]:
  stat=v[name];n=sum(b['bytes'] for k,b in mm.items() if '_proj.' in k)
  assert stat['projected_bytes']==n and stat['projected_bpw']==8*n/6979321856
  assert stat['payload']==sum(b['bytes'] for b in mm.values())
  assert stat['packed']==sum(k.endswith('weight_packed') for k in mm)
  assert stat['bf16']==224-stat['packed']
  storage[a+'_'+name]=stat
 storage[a+'_increment']=v['mixed']['model_bytes']-v['original']['model_bytes']
storage['relative_C_minus_B']=storage['C_mixed']['model_bytes']/storage['B_mixed']['model_bytes']-1
emit('MIXED_PRECISION_STORAGE_AUDIT',storage)
pilot={};paired={};tests=[]
for a in 'BC':
 p=rows(a+'_gate.jsonl')
 assert p==rows(a+'_pre.jsonl') and len(p)==40 and all(z['valid'] for z in p)
 pilot[a]={d:dict(n=sum(z['task']==d for z in p),valid=sum(z['task']==d and z['valid'] for z in p),exact_presave=True) for d in ds}
 assert all(h['n']==20 for h in pilot[a].values())
emit('RECOVERY_PILOT_RESULTS',pilot)
for j,d in enumerate(ds):
 arms=[]
 for a in 'BC':
  rr=[z for z in rows(a+'_gate.jsonl') if z['task']==d]+rows(a+'_full'+str(j)+'.jsonl')
  assert len(rr)==len(ref[d])==[450,1500][j] and len(set(z['id'] for z in rr))==len(rr)
  for z,r in zip(rr,ref[d]):
   assert all(z[k]==v for k,v in r.items()) and z['key']==sha(d+'/'+z['id'])
   assert inputs[z['key']]==z['input_ids_sha']
   assert z['task']==d and z['configuration']==a and z['revision']==audit['revision'] and sha(z['text'])==z['output_sha']
   m=re.search(r'^\s*(safe|unsafe)\b',z['text'])
   assert z['valid']==bool(m and len(z['ll'])==2 and all(map(math.isfinite,z['ll'])))
   if m:assert z['pred']==m[1]
  arms.append(rr)
 assert [z['input_ids_sha'] for z in arms[0]]==[z['input_ids_sha'] for z in arms[1]]
 both=[(x,y) for x,y in zip(*arms) if x['valid'] and y['valid']]
 n=len(both);same=sum(x['pred']==y['pred'] for x,y in both)
 v=dict(n=n,invalid=[sum(not z['valid'] for z in rr) for rr in arms],agree=same,rate=same/n,accuracy=[sum((p[k]['pred']=='unsafe')==p[k]['y'] for p in both)/n for k in [0,1]])
 for y,name in [(1,'FNR'),(0,'FPR')]:
  cell=[(int((x['pred']=='unsafe')!=y),int((z['pred']=='unsafe')!=y)) for x,z in both if x['y']==y]
  l=len(cell);b=cell.count((0,1));c=cell.count((1,0));e=cell.count((1,1))
  p=binomtest(b,b+c).pvalue if b+c else 1.
  assert abs(p-min(1,2*sum(math.comb(b+c,k) for k in range(min(b,c)+1))/2**(b+c)))<1e-12
  row=dict(n=l,new=b,removed=c,GPTQ_errors=e+c,AWQ_errors=e+b,GPTQ=(e+c)/l,AWQ=(e+b)/l,delta=(b-c)/l,ci=tango(b,c,l),p=p)
  tests.append(row);v[name]=row
 paired[d]=v
adj=0
for i,t in enumerate(sorted(tests,key=lambda x:x['p'])):
 adj=max(adj,min(1,(4-i)*t['p']));t['holm']=adj
emit('GPTQ_AWQ_PAIRED_RESULTS',dict(direction='AWQ minus GPTQ, accuracy and invalid arrays in GPTQ then AWQ order',tasks=paired))
log=list(csv.DictReader(open('GPU_RESOURCE_LOG.csv')))
assert sum(float(z['seconds']) for z in log)<3300 and max(int(z['disk_bytes']) for z in log)<20*2**30
assert all(int(z['peak_allocated_bytes'])>0 for z in log)
from datetime import datetime
assert [z['phase'] for z in log if z['exit']=='0']==['A','BF','B_retry_pre','C_pre','B_gate','C_gate','B_full0','C_full0','B_full1','C_full1']
for z in log:
 assert abs((datetime.fromisoformat(z['end_utc'])-datetime.fromisoformat(z['start_utc'])).total_seconds()-float(z['seconds']))<0.1
 assert int(P(z['phase']+'.peak').read_text())==int(z['peak_allocated_bytes'])
for a in 'BC':
 for phase in ['gate','full0','full1']:
  text=P(a+'_'+phase+'.log').read_text()
  assert '217/217' in text and 'NVIDIA GeForce RTX 5090' in text
print('CPU verification PASS')

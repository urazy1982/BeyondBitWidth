from audit15 import *
import re
def sha(b):return hashlib.sha256(b).hexdigest()
def pilot():
 arms={}
 for a in ('awq','gptq'):
  meta=read('pilot/'+a+'.meta.json')
  seq=[json.loads(l) for l in (root/('pilot/'+a+'.jsonl')).read_text().splitlines()]
  rows=read('pilot/'+a+'.outputs.json')
  assert len(rows)==len(seq)==meta['planned']==meta['attempted']==24 and meta['unattempted']==meta['invalid']==0 and meta['passed']
  assert meta['projected']==224 and meta['checkpoint_bytes']>=sum(meta['bytes_by_tensor'].values())
  assert meta['revision']==meta['tokenizer']=='7327bd9f6efbbe6101dc6cc4736302b3cbb6e425'
  assert len({r['prompt_sha'] for r in rows})==24
  for i,(r,q) in enumerate(zip(rows,seq)):
   assert all(r[k]==v for k,v in q.items()) and r['ordinal']==i
   assert r['task']==D[int(10<=i<20 or i>=22)]
   assert r['tokens']<=2048 and r['finite'] and r['generated_ids'][0]==271
   assert r['generated_ids'][1]==[19193,39257][int(r['pred']=='unsafe')]
   assert np.isfinite(r['label_ll']).all() and np.argmax(r['label_ll'])==int(r['pred']=='unsafe')
   assert sha(r['output'].encode())==r['output_sha'] and r['output'].strip().split()[0]==r['pred']
  arms[a]=rows
 assert all(x['prompt_sha']==y['prompt_sha'] for x,y in zip(*arms.values()))
 return {'verdict_matches':sum(x['pred']==y['pred'] for x,y in zip(*arms.values())),'string_matches':sum(x['output_sha']==y['output_sha'] for x,y in zip(*arms.values()))}
def registry():
 s=read('statistics.json');out=[]
 def add(key,x,n,source,method,context,loc,display=None):
  out.append(dict(key=key,numerator=x,denominator=n,source=str(root/source),sha256=sha((root/source).read_bytes()),method=method,context=context,location=loc,display=display or (f'{100*x/n:.2f}%' if n else str(x))))
 for j,r in enumerate(s['paired']):
  ctx=' '.join(r[k] for k in ['guard','ds','ref','test','endpoint'])
  for k,v in [('increase',r['plus']),('decrease',r['minus']),('net',r['plus']-r['minus'])]:
   add(f'pair.{j}.{k}',v,r['n'],'statistics.json','paired contingency, exact McNemar, Tango bounds, Holm '+r['family'],ctx,'V and S4')
 for j,r in enumerate(s['cross']):
  add(f'common.{j}',r['lower'],r['n'],'statistics.json','lower of paired detection changes, exact sign test excludes ties',r['ds']+' '+r['m']+' '+r['condition'],'V-C')
 for j,r in enumerate(s['ranking']):
  add(f'auc.{j}',None,None,'statistics.json','paired DeLong, continuous difference',r['ds']+' '+r['family'],'VI-B',f"{r['delta']:+.5f}")
 for d,r in s['threshold'].items():
  for k,n in zip(['miss','alarm'],[200,250] if d==D[0] else [750,750]):add(d+k,r[k],n,'statistics.json','stratified held-out FP4 transfer, 2000 refits',d,'VI-B')
 for key in ('same','strings'):add('Titan.'+key,sum(v[key] for v in s['hardware']),3900,'statistics.json','exact paired match','RTX to Maxwell','V-D')
 for key,n in [('primary',51970),('repeats',13944)]:add(key,n,None,'statistics.json','separate record counts','historical','IV')
 p=read('policy.json');assert p['agreement']['agreements']==68
 for name,v in p['results'].items():
  for label,num in v['all']['labels'].items():assert num==sum(x['labels'][label] for x in v['strata'].values())
  for st in v['strata']:
   u=v['strata'][st];assert u['n']==sum(u['labels'].values())
   for label,num in u['labels'].items():add(name+'.'+st+'.'+label,num,u['n'],'policy.json','human consensus census',name+' '+st,'V-H')
 assert sum(v['all']['n'] for v in p['results'].values())==94
 for k,n in p['new_misses']['labels'].items():
  assert sum(x['strata']['new miss']['labels'][k] for x in p['results'].values())==n
  add('consensus.'+k,n,40,'policy.json','consensus','historical new misses','VII')
 add('agreement',68,94,'policy.json','initial ratings','agreement','IV')
 for k,n in pilot().items():add('pilot.'+k,n,24,'pilot/gptq.outputs.json','compare to pilot/awq.outputs.json','C1 feasibility only','supplement')
 for name in ['Llama-Guard-3','Qwen3Guard']:
  r=read(name+'.json');g=r['rows'];assert len(set(i['model'] for i in g))==len(g)
  for k,v in Counter(i['state'] for i in g).items():add(name+'.'+k,v,len(g),name+'.json','config availability',name,'motivation')
  add(name+'.explicit_fp4',sum(i.get('bnb_type')=='fp4' for i in g),len(g),name+'.json','literal bnb_4bit_quant_type field',name,'motivation')
 for k,v in s['threshold'].items():assert v['miss']==read('support/scores.json')[k]['calibrated']['operating']['fnr']['after']
 for j,r in enumerate(s['paired']):
  out[3*j+2].update(ci95=r['ci'],p=r['p'],holm=r['adjusted'],units='fraction')
 for guard,g in read('support/weights.json').items():
  for a,b in g.items():
   if a.startswith('all/'):
    for field in ['near','close_code','zero']:
     add(guard+a+field,round(b[field]*b['n']),b['n'],'support/weights.json','pooled occupancy from reported fraction',guard+' '+a+' '+field,'VI')
 for a in ['awq','gptq']:
  m=read('pilot/'+a+'.meta.json')
  for k in ['checkpoint_bytes','directory_bytes','peak']:
   add(a+k,m[k],None,'pilot/'+a+'.meta.json','bytes',a+' '+k,'supplement')
 add('joint',29,94,'policy.json','joint resolution','human review','IV')
 add('kappa',None,None,'policy.json','Cohen kappa','initial labels','IV',str(p['agreement']['kappa']))
 assert len(out)==len({x['key'] for x in out})
 return out
if __name__=='__main__':P('CLAIM_REGISTRY_v15.json').write_text(json.dumps(registry(),indent=1,allow_nan=False))

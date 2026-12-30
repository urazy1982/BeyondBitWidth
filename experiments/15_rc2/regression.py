"""Audit the quarantined Llama checkpoint. Run from candidate root."""
from loss_audit import audit
from analyse import *
assert __debug__
stats,windows=audit(False)
assert stats==read(O/'window_original.json')
cfg=read(O/'recipe_audit.json')
for cal in ['ultra','syn']:
 stem='L-'+cal+'-gptq'
 c=cfg[cal]
 m=read(O/(stem+'.json'))
 assert c['sha256']==m['sha'] and c['header']+c['payload']==m['size']
 assert (c['scales'],c['projections'],c['exempt'])==(54525952,224,67)
 ins=read(O/(stem+'.inspection.json'))
 assert all(b for k,b in ins['other']) and len(ins['other'])==67
 assert c['largest']==max(ins['matrices'],key=lambda x:x['relative'])
 assert c['scale_quantiles'][0]==min(x['minscale'] for x in ins['matrices'])>0
 assert c['scale_quantiles'][-1]==max(x['maxscale'] for x in ins['matrices'])
 x=np.array([r[cal+'-gptq_minus_BF16'] for r in windows])
 print(cal,'higher',sum(x>0),'share of excess in top 13,32',*[np.sort(x)[-k:].sum()/x.sum() for k in [13,32]])
 assert (x>0).all() and not stats[cal+'-gptq']['gate']
for name in ['ref-bf16','ultra-gptq']+([] if '--primary' in sys.argv else ['syn-gptq']):
 p=O/f'align-L-{name}.jsonl';rows=lines(p);meta=read(p.with_suffix('.json'))
 assert sha(p)==meta['output_sha'] and meta['template_parity']==1950 and meta['base_config_match']
 assert meta['input_sha']==read(O/'wikiL.json')['sha']
 assert meta['revision']==meta['tokenizer']=='7327bd9f6efbbe6101dc6cc4736302b3cbb6e425'
 assert not meta['formatted'] and not meta['special_tokens'] and meta['targets']==65408
 for i,(r,w) in enumerate(zip(rows,windows,strict=True)):
  assert r['i']==i and r['input']==w['sha256'] and r['targets']==511 and r['mask_sum']==512
  assert r['original']==w[name] and abs(r['independent']-r['original'])<1e-4 and abs(r['builtin']-r['independent'])<1e-4
 assert math.isclose(math.exp(sum(z['independent'] for z in rows)/128),meta['ppl'])
 print(name,meta['ppl'],meta['max_delta'])
for cal in (['ultra'] if '--primary' in sys.argv else ['ultra','syn']):
 for d in D[:2]:
  rows=load('pilotOnly','L',cal,'gptq',d)
  print(cal,d,len(rows),'malformed indices',[x['i'] for x in rows if not x['valid']],'unsafe',sum(x['pred']=='unsafe' for x in rows))
print('PASS')

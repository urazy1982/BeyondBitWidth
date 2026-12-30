from audit import *
def lines(p):return list(map(json.loads,p.read_text().splitlines()))
v={}
for d in D[:2]:
 rows=get('L',d)
 v[d]=[dict({k:z[k] for k in ['i','key','prompt','y']},id=str(rows[i]['id'])) for i,z in enumerate(lines(O/f'C1-L-ultra-awq-{d}.jsonl'))]
 v[d+'_A']=lines(O/f'pilotOnly-L-ultra-gptq-{d}.jsonl')[:2]
for a in ['ref-bf16','ultra-gptq','ultra-awq']:v[a]=lines(O/('ppl-L-'+a+'.jsonl'))
v['prior_restoration']=next(z['loss'] for z in read(O/'bounded-hidden.json')['restored'] if z['layers']==[1])
v['calibration']=[read(O/('L-ultra-'+a+'.json')) for a in ['gptq','awq']]
assert len(set(z['input_sha'] for z in v['calibration']))==1
v['BF_bytes']=sum(p.stat().st_size for p in P(path('L')).glob('*.safetensors'))
save(P('reference.json'),v)

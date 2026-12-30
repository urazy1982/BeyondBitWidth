"""Private CPU inspection of serialized tensor layouts."""
import json,hashlib
from pathlib import Path as P
src=P('../run3');out=P('results/v15_a1')
def get(p):return json.loads(p.read_bytes())
def inspect(p):
 with p.open('rb') as f:
  s=int.from_bytes(f.read(8),'little');a=json.loads(f.read(s));f.seek(0);digest=hashlib.file_digest(f,'sha256').hexdigest()
 a.pop('__metadata__',None)
 sizes={k:v['data_offsets'][1]-v['data_offsets'][0] for k,v in a.items()}
 assert sum(sizes.values())+8+s==p.stat().st_size
 return dict(bytes=p.stat().st_size,sha=digest,payload=sum(sizes.values()),index_bytes=sum(v for k,v in sizes.items() if 'g_idx' in k),index_tensors=sum('g_idx' in k for k in a),tensors=len(a),layout=hashlib.sha256(json.dumps({k:[v['shape'],v['dtype']] for k,v in a.items()},sort_keys=True).encode()).hexdigest())
data={}
for g in 'LQ':
 a=inspect(src/f'{g}-ultra-gptq/model.safetensors')
 b=inspect(P('../run2')/f'{g}-ultra-awq/model.safetensors')
 assert a['sha']==get(out/f'{g}-ultra-gptq.json')['sha'] and b['sha']==get(P('results/v15_rc2')/f'{g}-ultra-awq.json')['sha']
 assert a['index_bytes']==0 and a['layout']==b['layout'] and a['bytes']==b['bytes']
 assert 'actorder: weight' in (out/f'{g}-ultra-gptq.yaml').read_text()
 data[g]=dict(ao=a,awq=b)
data['cross']={f.name:inspect(f) for f in (src/'cross-L').glob('*.safetensors')}
assert {k:v['sha'] for k,v in data['cross'].items()}==get(out/'cross-L.json')['files']
c=get(src/'cross-L/config.json')['quantization_config']
assert c['desc_act'] and c['group_size']==128 and c['meta']['damp_percent']==.01
(out/'layout.json').write_text(json.dumps(data,indent=1))
print([(k,v['bytes'],v['index_tensors']) for k,v in data['cross'].items()])

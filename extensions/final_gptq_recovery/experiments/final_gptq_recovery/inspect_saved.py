"""Optional local CPU source check. Requires the private weights and rc2 common.py."""
from audit import *
import struct
def index(p):
 with p.open('rb') as f:
  n=struct.unpack('<Q',f.read(8))[0];z=json.loads(f.read(n))
  z.pop('__metadata__',None)
  for v in z.values():v['start'],v['end']=[8+n+b for b in v['data_offsets']]
 return z
def tensor_sha(p,v):
 h=hashlib.sha256()
 with p.open('rb') as f:
  f.seek(v['start']);left=v['end']-v['start']
  while left:
   b=f.read(min(left,8388608));assert b;h.update(b);left-=len(b)
 return h.hexdigest()
root=P(path('L'));bf=read(root/'model.safetensors.index.json')['weight_map'];res={}
for a,arm in zip('BC',['gptq','awq']):
 doc=read(P(a+'_storage.json'));m=doc['mapping']
 parent=R/('L-ultra-'+arm)/'model.safetensors';saved=P('weights')/a/'model.safetensors'
 src=index(parent);dst=index(saved)
 block=lambda k:k.startswith('model.layers.1.')
 assert set(dst)==set(m)=={k for k in src if not block(k)}|{k for k in bf if block(k)}
 n=0
 for k,v in dst.items():
  file=root/bf[k] if block(k) else parent
  orig=index(file)[k] if block(k) else src[k]
  assert orig['shape']==v['shape']==m[k]['shape'] and orig['dtype']==v['dtype']
  assert tensor_sha(saved,v)==m[k]['sha']==tensor_sha(file,orig)
  n+=1
 res[a]=dict(direct_byte_checks=n,original_bf16=sum(map(block,dst)),packed_parent=sum(not block(k) for k in dst),weight_file_bytes=saved.stat().st_size,directory_bytes=sum(p.stat().st_size for p in saved.parent.iterdir()))
 print(a,res[a],flush=True)
save(P('direct_cpu_check.json'),res)

"""CPU-only Llama checkpoint and calibration audit. Export aggregate statistics only."""
from common import *
import numpy as np, torch, transformers, pyarrow.parquet as pq
from collections import Counter
from safetensors import safe_open
torch.set_num_threads(3)
root=P(path('L'))
tok=transformers.AutoTokenizer.from_pretrained(root,local_files_only=True)
def quantiles(v):return np.percentile(v,[0,5,25,50,75,95,100]).tolist()
def audit(cal):
 name='L-'+cal+'-gptq'
 folder=R/name
 rows=read(R/(cal+'.json'))
 manifest=read(O/(cal+'.json'))
 ultra=cal=='ultra'
 src=next((R/'ultrachat_200k/data').glob('*.parquet')) if ultra else R.parent.parent/'continuation131/delta/calibration.json'
 assert sha(src.read_bytes())==manifest['source_sha']
 data=pq.read_table(src,columns=['messages']) if ultra else read(src)
 counts=Counter();lens=[];prefix=None
 for x,y in zip(rows,manifest['samples'],strict=True):
  i=x['i'];msgs=data.slice(i,1).to_pylist()[0]['messages'] if ultra else data[i]['messages']
  assert sha(json.dumps(msgs).encode())==x['sha']==y['sha']
  ids=tok.apply_chat_template(msgs,tokenize=True,add_generation_prompt=False)['input_ids']
  assert ids==x['ids']['L'] and y['render']['L']==[len(ids),sha(json.dumps(ids).encode())]
  counts.update(ids);lens.append(len(ids))
  if prefix is None:prefix=ids
  else:prefix=prefix[:next((j for j,(a,b) in enumerate(zip(prefix,ids)) if a!=b),min(len(prefix),len(ids)))]
 assert max(lens)<=2048 and len(lens)==(256 if ultra else 32)
 n=sum(lens)
 calstats=dict(samples=len(lens),tokens=n,length_quantiles=quantiles(lens),distinct=len(counts),top10_share=sum(v for k,v in counts.most_common(10))/n,special_share=sum(counts[k] for k in set(tok.all_special_ids))/n,common_prefix_length=len(prefix),prefix_share=len(prefix)*len(lens)/n)
 cfg=read(folder/'config.json')['quantization_config']
 assert cfg['config_groups']['group_0']['weights']['group_size']==128
 assert (folder/'recipe.yaml').read_bytes()==(O/(name+'.yaml')).read_bytes()
 f=folder/'model.safetensors'
 with f.open('rb') as h:
  size=int.from_bytes(h.read(8),'little');head=json.loads(h.read(size))
  h.seek(0);digest=hashlib.file_digest(h,'sha256').hexdigest()
 ins=read(O/(name+'.inspection.json'))
 assert digest==ins['sha']==read(O/(name+'.json'))['sha']
 head.pop('__metadata__',None);end=0
 for a,b in sorted(v['data_offsets'] for v in head.values()):
  assert end==a and b>a
  end=b
 assert end+8+size==f.stat().st_size
 keys=set(read(root/'model.safetensors.index.json')['weight_map'])
 projs={f'model.layers.{i}.{g}.{p}_proj.weight' for i in range(32) for g,ps in [('self_attn',['q','k','v','o']),('mlp',['gate','up','down'])] for p in ps}
 assert projs=={v['k'] for v in ins['matrices']} and keys-projs=={k for k,v in ins['other'] if v}
 hist=torch.zeros(32768,dtype=torch.int64)
 expected=keys-projs
 with safe_open(f,framework='pt') as q:
  for k in sorted(projs):
   a,b=q.get_tensor(k+'_shape').tolist()
   for suffix,dt,shape in [('shape','I64',[2]),('packed','I32',[a,b//8]),('zero_point','I32',[a//8,b//128]),('scale','BF16',[a,b//128])]:
    key=k+'_'+suffix;expected.add(key);v=head[key]
    assert v['dtype']==dt and v['shape']==shape
   s=q.get_tensor(k+'_scale')
   assert torch.isfinite(s).all() and (s>0).all()
   hist+=torch.bincount(s.view(torch.int16).flatten().int(),minlength=32768)
 assert expected==set(head)
 ranks=np.floor((hist.sum().item()-1)*np.array([0,.05,.25,.5,.75,.95,1])).astype(int)
 scale=torch.tensor(np.searchsorted(hist.cumsum(0).numpy(),ranks,side='right'),dtype=torch.int16).view(torch.bfloat16).float().tolist()
 return dict(calibration=calstats,sha256=digest,projections=len(projs),exempt=len(keys-projs),payload=end,header=size+8,scales=int(hist.sum()),scale_quantiles=scale,relative_L2_quantiles=quantiles([r['relative'] for r in ins['matrices']]),largest=max(ins['matrices'],key=lambda x:x['relative']),quantization=cfg['config_groups'])
out={c:audit(c) for c in ['ultra','syn']}
p=O/'recipe_audit.json'
if p.exists():assert read(p)==out
else:save(p,out)
print(json.dumps(out))

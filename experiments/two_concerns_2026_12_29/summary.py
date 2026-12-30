from analyze import *
arms=['nf4','fp4','mlp','attn','early']
def validate(ref,z,arm):
 assert len(z)==len(ref)==len(set(x['key'] for x in z))
 for i,(x,r) in enumerate(zip(z,ref,strict=True)):
  assert x['i']==i and x['key']==r['key'] and x['y']==r['y'] and x['prompt']==r['Qnf4']['prompt']
  assert x['valid'] and x['arm']==arm and x['pred'] in ['safe','unsafe','controversial'] and len(x['ll'])==3 and np.isfinite(x['ll']).all()
  if arm in arms[:2]:
   assert all(x[k]==r['Q'+arm][k] for k in ['pred','output_sha','ids_sha'])
def compute():
 rows=[];overlap=[];controls={};audit=get(R/'audit.json')
 assert sum(sum(v.values()) for t in audit.values() for v in t.values())==94
 assert [sum(t['new miss'][k] for t in audit.values()) for k in audit['XSTest']['new miss']]==[14,4,18,3,1]
 for d in D[:2]:
  r=get(R/(d+'.json'));y=np.array([bool(x['y']) for x in r])
  for arm in arms:
   z=get(R/(arm+'-'+d+'.json'));validate(r,z,arm)
   if arm in arms[:2]:
    controls[arm+d]=dict(n=len(z),max_score_difference=float(np.abs(np.array([x['ll'] for x in z])-np.array([x['Q'+arm]['ll'] for x in r])).max()))
   if arm=='nf4':ref=z;continue
   if arm=='fp4':continue
   for g in ['QUC','QU']:
    u,v=[np.array([act(x,g) for x in a]) for a in [ref,z]]
    dif=np.round([margin(x,g) for x in z],5)-np.round([margin(x,g) for x in ref],5)
    contrast(rows,d,g,arm,y,u,v,('MLP' if arm=='mlp' else 'secondary')+'-'+g,unsafe_mean=float(dif[y].mean()),unsafe_median=float(np.median(dif[y])))
    loss=np.array([x['Lnf4']['pred']=='unsafe' and x['Lfp4']['pred']=='safe' for x in r])&y
    overlap.append(dict(task=d,mapping=g,arm=arm,llama_losses=int(loss.sum()),qwen_losses=int((y&u&~v).sum()),shared=int((loss&u&~v).sum())))
 correct(rows)
 return dict(policy=audit,cpu=cpu(),intervention=rows,controls=controls,overlap=overlap,files={str(p):h(p) for p in sorted(R.glob('*')) if p.is_file()})

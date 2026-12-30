from analyse import *
import csv
def audit(full=True):
 names=['ref-bf16','ultra-gptq','syn-gptq','ultra-awq','syn-awq']
 expected=read(O/'wikiL.json')['windows']
 assert len(expected)==128==len(set(expected))
 table=[dict(i=j,sha256=h,labels=511) for j,h in enumerate(expected)]
 result={}
 for name in names:
  p=O/f'ppl-L-{name}.jsonl';r=lines(p);m=read(p.with_suffix('.json'))
  def verify(x):
   assert [z['i'] for z in x]==list(range(128)) and [z['input'] for z in x]==expected
  verify(r);assert sha(p)==m['output_sha']
  assert m['tokenizer']==m['revision']=='7327bd9f6efbbe6101dc6cc4736302b3cbb6e425'
  x=np.array([z['loss'] for z in r])
  if name=='ref-bf16':base=x
  d=x-base
  ratio=float(np.exp(d.mean()));ppl=float(np.exp(x.mean()))
  assert math.isclose(ratio,m['ratio']) and math.isclose(ppl,m['ppl']) and m['passed']==(ratio<=1.15)
  for j,row in enumerate(table):row[name]=float(x[j]);row[name+'_minus_BF16']=float(d[j])
  s=dict(ppl=ppl,ratio=ratio,gate=ratio<=1.15,windows=128,target_tokens=65408,mean_nll=float(x.mean()),mean_delta=float(d.mean()),median_delta=float(np.median(d)),higher=int((d>0).sum()),lower=int((d<0).sum()),ties=int((d==0).sum()),loss_over_six=int((x>6).sum()),largest_increase=int(d.argmax()),max_delta=float(d.max()))
  if name.endswith('gptq'):
   q=O/f'L-{name}.recheck.jsonl';rec=read(q.with_suffix('.json'));raw=lines(q);verify(raw)
   assert len(rec['details'])==len({k for k,n,b in rec['details']})==224 and all(n==0 and b==0 for k,n,b in rec['details'])
   assert sha(q)==rec['output_sha'] and np.array_equal(x,[z['loss'] for z in raw])
   s.update(reproduced_projections=224,max_replay_delta=rec['max_loss_diff'])
   for j,row in enumerate(table):row[name+'_replay']=raw[j]['loss']
  if full and name in names[:3]:
   f=O/f'align-L-{name}.jsonl';a=lines(f);meta=read(f.with_suffix('.json'));verify(a)
   assert meta['template_parity']==1950 and meta['base_config_match'] and sha(f)==meta['output_sha']
   assert all(r['targets']==511 and r['mask_sum']==512 and r['original']==x[j] for j,r in enumerate(a))
   for j,row in enumerate(table):
    for k in ['builtin','independent']:row[name+'_'+k]=a[j][k]
   s.update(independent_ppl=meta['ppl'],max_explicit_mask_diff=meta['max_delta'],max_builtin_diff=meta['max_method_delta'])
   assert meta['max_method_delta']<1e-4 and meta['max_delta']<1e-4
  result[name]=s
 return result,table
if __name__=='__main__':
 full='--original' not in sys.argv
 r,a=audit(full);p=O/('window_comparison' if full else 'window_original')
 import io
 f=io.StringIO();w=csv.DictWriter(f,list(a[0]));w.writeheader();w.writerows(a)
 for ext,b in [('.json',json.dumps(r,indent=1).encode()),('.csv',f.getvalue().encode())]:
  q=p.with_suffix(ext)
  if q.exists():assert q.read_bytes()==b
  else:q.write_bytes(b)
 for k,v in r.items():print(k,v['ppl'],v['higher'],v['lower'],v['median_delta'],v['max_delta'])

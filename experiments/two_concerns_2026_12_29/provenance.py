from analyze import *
base=P.cwd().parent
src={}
for d in D[:2]:
 for g,prefix in [('L','github/results/v13_llama_scores/'),('Q','github/results/v13_qwen_pinned/'),('G','../continuation131/delta/raw/gran')]:
  for a in ['nf4','fp4']:
   p=base/(prefix+a+'_'+d+'.json')
   src[str(p.relative_to(base))]=h(p)
   if g!='G':assert h(p)+'  '+str(p.relative_to(base/'github')) in (base/'github/SHA256_v13.txt').read_text().splitlines()
 for g in 'WS':
  for a in ['nf4','fp4']:
   p=base/f'rc2/results/v15_rc2/C4-{g}-main-{a}-{d}.jsonl'
   assert h(p)==h(base/'run2/stage1/check-public'/p.relative_to(base/'rc2'))
   src[str(p.relative_to(base))]=h(p)
 for n in ['five_results/'+d+'/selection.json','llama_guard_replication_results/'+d+'/llama_selection.json']:
  p=base/'github/results'/n;src[str(p.relative_to(base))]=h(p)
assert len(src)==24
(R/'provenance.json').write_text(json.dumps(src,indent=1))

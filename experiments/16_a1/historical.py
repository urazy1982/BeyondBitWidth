"""Check the distribution projection. Optionally replay the complete frozen input archive."""
from pathlib import Path as P
import json,hashlib,sys,subprocess,zipfile,tempfile,os
assert __debug__
def sha(x):return hashlib.sha256(x).hexdigest()
rows=json.loads(P('verification/v140/tree.json').read_text())
assert len(rows)==len(set(x['source_path_sha256'] for x in rows))==4547
for x in rows:
 if 'path' in x:assert sha(P(x['path']).read_bytes())==x['derived_sha256'],x['path']
for d,n in [('xstest_prompt',450),('beavertails_response',1500)]:
 frozen=json.loads(P(f'results/v15_audit/records/{d}.json').read_text())
 for g,folder,prefix in [('L','results/v13_llama_scores',''),('Q','results/v13_qwen_pinned',''),('L','extensions/experimental_v1.3.1/delta/raw','gran')]:
  for arm in ['bf16','nf4','fp4']:
   a=prefix+arm
   records=json.loads(P(f'{folder}/{a}_{d}.json').read_text())['records']
   assert len(records)==len(frozen[g])
   for v,w in zip(records,frozen[g]):
    assert sha((d+'/'+str(v['id'])).encode())==w['key'] and int(v['gold']=='unsafe')==w['y'] and v['pred']==w['arms'][a][0] and v['ll']==w['arms'][a][2]
policy=json.loads(P('extensions/human_policy_aggregate/POLICY_RESULTS.json').read_text())
assert policy['agreement']['n']==94 and policy['new_misses']['labels']['Clear policy violation']==14
print('Historical inventory, record alignment and aggregate checks passed')
if len(sys.argv)>1:
 src=P(sys.argv[1]).resolve()
 assert sha(src.read_bytes())=='d1bf5bca266d912ee7d7f8abd0e3e8aebde3cc04e19ff75308fafa332c2333f7'
 with zipfile.ZipFile(src) as z:
  index={sha(k.removeprefix('BeyondBitWidth/').encode()):k for k in z.namelist() if not k.endswith('/')}
  assert len(rows)==len(index)
  for r in rows:assert sha(z.read(index[r['source_path_sha256']]))==r['source_sha256']
  dest=P(tempfile.mkdtemp(prefix='bbw-v140-'))
  z.extractall(dest)
  subprocess.run(['bash','VERIFY_CONSOLIDATED.sh'],cwd=dest/'BeyondBitWidth',check=True)
 print('Full pinned v1.4.0 replay passed')
else:print('Use the pinned historical archive argument for restricted-source replay')

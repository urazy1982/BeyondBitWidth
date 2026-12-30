from registry import *
import tempfile,subprocess,copy
assert __debug__
def equal(x,y):
 if type(x)==dict:
  assert x.keys()==y.keys()
  for k in x:equal(x[k],y[k])
 elif type(x)==list:
  assert len(x)==len(y)
  for v,w in zip(x,y):equal(v,w)
 elif isinstance(x,float):assert math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-10)
 else:assert x==y
def reject(f,*args):
 try:f(*args)
 except AssertionError:return
 raise RuntimeError('mutation escaped')
def mutations():
 x=read('records/xstest_prompt.json')['L']
 validate(x,450)
 reject(validate,x[:-1],450)
 reject(validate,x[::-1],450)
 for k,v in [('key',x[1]['key']),('y',2)]:
  y=copy.deepcopy(x);y[0][k]=v;reject(validate,y,450)
 y=copy.deepcopy(x);y[0]['arms']['nf4'][0]='invalid';reject(validate,y,450)
 t=read('statistics.json')['paired']
 reject(equal,t,t[:-1]);reject(equal,t,t[::-1])
 u=copy.deepcopy(t);u[0]['plus']+=1;reject(equal,t,u)
 print('Eight negative checks passed')
def history(path):
 with tempfile.TemporaryDirectory() as tmp:
  dst=P(tmp)/'history';base=P(path).resolve()
  manifest=root/'github_v140.sha256'
  for line in manifest.read_text().splitlines():
   digest,name=line.split('  ',1);p=base/name
   assert p.resolve()==p and base in p.parents
   b=p.read_bytes();assert sha(b)==digest,name
   q=dst/name;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(b)
   if name.endswith('.sh'):q.chmod(0o700)
  assert (base/'CONSOLIDATED_SHA256SUMS.txt').read_bytes()==manifest.read_bytes()
  (dst/'CONSOLIDATED_SHA256SUMS.txt').write_bytes(manifest.read_bytes())
  records=P(tmp)/'records'
  subprocess.run([sys.executable,str(P(__file__).with_name('project.py')),dst,records],check=True)
  def contents(d):return {f.name:sha(f.read_bytes()) for f in d.iterdir()}
  assert contents(records)==contents(root/'records')
  subprocess.run(['bash','VERIFY_CONSOLIDATED.sh'],cwd=dst,check=True)
  subprocess.run([sys.executable,'test_verifier.py'],cwd=dst/'extensions/titan_maxwell',check=True)
  print('Historical replay and reprojection passed')
if __name__=='__main__':
 if not __debug__ or len(sys.argv)>2:raise SystemExit(2)
 mutations();equal(main(),read('statistics.json'));equal(registry(),json.loads(P('CLAIM_REGISTRY_v15.json').read_text()))
 print('CPU projection and registry passed')
 if len(sys.argv)==2:history(sys.argv[1])
 else:print('Historical replay omitted. Supply verified source tree for full check.')

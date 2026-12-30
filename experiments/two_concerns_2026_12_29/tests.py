from summary import *
import unittest,copy
def check_files():
 for line in P('TWO_CONCERNS_SHA256SUMS.txt').read_text().splitlines():
  digest,name=line.split('  ',1)
  assert h(P(name))==digest,name
def verify():
 assert __debug__
 check_files()
 original=get(P('EXPERIMENTAL_RESULTS.json'))
 assert original==compute()
 assert original['cpu']==get(R/'cpu.json')
 assert len(original['cpu']['rows'])==48 and len(original['intervention'])==24
 assert get(R/'timing.json')['seconds']<=6300
 assert get(R/'gpu.json')['revision']=='6ec42827da0c1ff11e7a49dc269d2e810d27e108'
 for arm in arms:
  cfg=get(R/(arm+'.modules.json'))
  assert len(cfg)==252
  for k,v in cfg.items():
   fp=arm=='fp4' or arm=='early' and int(k.split('.')[2])<12 or arm=='attn' and '.self_attn.' in k or arm=='mlp' and '.mlp.' in k
   assert v==('fp4' if fp else 'nf4')
 for row in original['cpu']['rows']+original['intervention']:
  assert row['both']+row['neither']+row['plus']+row['minus']==row['n']
  assert row['ci'][0]<=row['delta']<=row['ci'][1]
  assert row['adjusted']>=row['p']
class Reject(unittest.TestCase):
 def setUp(self):
  self.ref=get(R/(D[0]+'.json'));self.a=get(R/('nf4-'+D[0]+'.json'))
 def reject(self,z):
  with self.assertRaises(AssertionError):validate(self.ref,z,'nf4')
 def test_missing(self):self.reject(self.a[:-1])
 def test_duplicate(self):self.reject([self.a[1]]+self.a[1:])
 def test_changed(self):
  self.a[1]['output_sha']='0'*64;self.reject(self.a)
 def test_wrong_reference(self):
  self.ref[1]['Qnf4']['ids_sha']='0'*64;self.reject(self.a)
 def test_ties(self):
  p,c=fit(np.ones(100),np.arange(100)%5,np.zeros(100,bool))
  self.assertFalse(p.any())
 def test_exact(self):self.assertEqual(exact(8,0),2/256)
 def test_separation(self):
  f=np.arange(200)%5;y=np.arange(200)>99
  a=np.arange(200,dtype=float)
  _,t=fit(a,f,y);a[y|(f==0)]=900
  self.assertEqual(t[0],fit(a,f,y)[1][0])
if __name__=='__main__':
 verify()
 unittest.main()

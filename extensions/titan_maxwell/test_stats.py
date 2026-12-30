from stats import *
from scipy.stats import binomtest
from scipy.optimize import minimize_scalar
from math import log
for a,b,n in [(0,0,20),(1,0,20),(0,8,20),(8,5,20),(10,10,20),(20,0,20),(44,31,750)]:
 assert abs(exact(a,b)-binomtest(a,a+b or 1).pvalue)<1e-12
 l,r=interval(a,b,n)
 assert l<=(a-b)/n<=r
 for x in [l,r]:
  if abs(x)==1:continue
  def loss(s):return -a*log(s+x)-b*log(s-x)-(n-a-b)*log(1-s)
  s=minimize_scalar(loss,bounds=(abs(x),1),method='bounded',options={'xatol':1e-14}).x
  assert abs(n*((a-b)/n-x)**2/(s-x*x)-3.84145882)<1e-5
assert holm([.04,.001,.01,.9])==[.08,.004,.03,.9]
print('Statistical checks passed')

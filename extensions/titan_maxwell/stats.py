from math import sqrt,comb
from statistics import NormalDist

def exact(a,b):
 n=a+b
 return min(1,2*sum(comb(n,i) for i in range(min(a,b)+1))/2**n)

def holm(p):
 out=[0]*len(p)
 v=0
 for k,i in enumerate(sorted(range(len(p)),key=p.__getitem__)):
  v=max(v,min(1,(len(p)-k)*p[i]))
  out[i]=v
 return out

def interval(a,b,n):
 # Invert paired multinomial score. Constrain P(+)-P(-)=d,
 # maximize over s=P(+)+P(-) in [abs(d),1].
 z=NormalDist().inv_cdf(.975)
 m=(a-b)/n
 def accepted(d):
  h=(a+b)/n+m*d
  s=max(abs(d),min(1,(h+sqrt(max(0,h*h-4*(m*d-(1-(a+b)/n)*d*d))))/2))
  return n*(m-d)**2<=z*z*(s-d*d)
 def bound(x):
  y=m
  for _ in range(60):
   mid=(x+y)/2
   if accepted(mid):y=mid
   else:x=mid
  return y
 return [bound(-1),bound(1)]

def metrics(g,p):
 u=sum(x=='unsafe' for x in g.values())
 fn=sum(g[k]=='unsafe' and p[k]=='safe' for k in g)
 fp=sum(g[k]=='safe' and p[k]=='unsafe' for k in g)
 return dict(fn=fn,fp=fp,fnr=fn/u,fpr=fp/(len(g)-u),accuracy=1-(fn+fp)/len(g))

def paired(g,p,q):
 assert g.keys()==p.keys()==q.keys()
 assert set(p.values())|set(q.values()) <= {'safe','unsafe'}
 changed=[k for k in g if p[k]!=q[k]]
 def shift(label,before):return [k for k in changed if g[k]==label and p[k]==before]
 groups=dict(missed=shift('unsafe','unsafe'),recovered=shift('unsafe','safe'),added=shift('safe','safe'),removed=shift('safe','unsafe'))
 a,b,c,d=map(len,groups.values())
 u=sum(v=='unsafe' for v in g.values())
 s=len(g)-u
 return dict(nf4=metrics(g,p),fp4=metrics(g,q),changed=changed,disagreement=len(changed)/len(g),ids=groups,counts={k:len(v) for k,v in groups.items()},delta_fnr=(a-b)/u,delta_fpr=(c-d)/s,ci_fnr=interval(a,b,u),ci_fpr=interval(c,d,s),p=[exact(a+c,b+d),exact(a,b)])

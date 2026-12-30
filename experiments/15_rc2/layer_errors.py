from analyse import *
from statistics import mean,median
a=read(O/'L-ultra-gptq.inspection.json')
def summarize(k):
 rows={}
 for r in a['matrices']:
  rows.setdefault(r['k'].split('.')[k],[]).append(r['relative'])
 means={i:mean(x) for i,x in rows.items()}
 m=median(means.values());mad=median(abs(x-m) for x in means.values())
 return dict(means=means,median=m,mad=mad,upper=m+3*1.4826*mad,high=[i for i,x in means.items() if x>m+3*1.4826*mad])
z=dict(layer=summarize(2),projection=summarize(4),sha=a['sha'],source=sha(O/'L-ultra-gptq.inspection.json'))
p=O/'layer_errors.json'
if p.exists():assert read(p)==z
else:p.write_text(json.dumps(z,indent=2))
print(z['layer']['high'],z['projection'])

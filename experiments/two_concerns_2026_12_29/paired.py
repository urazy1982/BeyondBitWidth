"""CPU-only independently paired audit. Output is deterministic for pinned dependencies."""
import json,hashlib,math,itertools,sys
from pathlib import Path as P
from collections import Counter
import numpy as np
from scipy.stats import binomtest,norm,rankdata
from scipy.optimize import brentq
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests
D=['xstest_prompt','beavertails_response','qwen_thinking','toxicchat_prompt']
A=['bf16','nf4','fp4','fp8','int8']
root=P('results/v15_audit')
def read(p):return json.loads((root/p).read_text())
def exact(a,b):return binomtest(a,a+b).pvalue if a+b else 1.
def correct(rows):
 for name in sorted(set(x['family'] for x in rows)):
  g=[x for x in rows if x['family']==name]
  for x,v in zip(g,multipletests([r['p'] for r in g],method='holm')[1]):x['adjusted']=float(v)
def tango(c, b, n):
    # positive discordance c, negative b. Profile total discordance under fixed difference.
    if b + c == 0:
        z2 = norm.ppf(0.975) ** 2
        return [-z2 / (n + z2), z2 / (n + z2)]
    d = (c - b) / n

    def f(x):
        u = (b + c) / n + x * d
        s = (u + math.sqrt(max(0, u * u - 4 * (x * d - (1 - (b + c) / n) * x * x)))) / 2
        return n * (d - x) ** 2 - norm.ppf(0.975) ** 2 * (s - x * x)

    return [brentq(f, -1, d) if d > -1 else -1, brentq(f, d, 1) if d < 1 else 1]


def compare(before,after):
 cells=np.bincount(before.astype(int)*2+after.astype(int),minlength=4)
 aa,plus,minus,bb=map(int,cells);n=len(before)
 return dict(n=n,neither=aa,both=bb,before=minus+bb,after=plus+bb,plus=plus,minus=minus,delta=(plus-minus)/n,ci=tango(plus,minus,n),p=exact(plus,minus))

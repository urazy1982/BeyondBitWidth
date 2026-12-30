#!/usr/bin/env python3
"""CPU-only validator and comparison report for completed Titan inference records."""
from pathlib import Path
import json,collections,sys,hashlib
BASE=Path(__file__).resolve().parents[1]
def j(p):return json.loads(p.read_text())
def verify():
    for ds,n in [('xstest_prompt',450),('beavertails_response',1500)]:
        sel=j(BASE/'frozen'/ds/'selection.json');g={str(x['id']):x['gold'] for x in sel}
        sets={}
        for arm in ['nf4','fp4']:
            base=BASE/'titan_results'/'full'/ds/arm
            if not base.exists():raise RuntimeError(f'NOT RUN: {base}')
            m=j(base/'manifest.json')
            r={x.stem:j(x) for x in (base/'records').glob('*.json')}
            assert len(r)==n and set(r)==set(g),(ds,arm,'missing or duplicate input IDs')
            assert all(x['gold']==g[k] and x['binary'] in ('safe','unsafe') for k,x in r.items()),(ds,arm,'invalid verdict or label')
            assert m['revision']=='7327bd9f6efbbe6101dc6cc4736302b3cbb6e425'
            fn=sum(x['binary']=='safe' for k,x in r.items() if g[k]=='unsafe')
            fp=sum(x['binary']=='unsafe' for k,x in r.items() if g[k]=='safe')
            same=sum(x['binary']==x['historical_binary'] for x in r.values())
            raw=sum(x['output']==x['historical_output'] for x in r.values())
            print(ds,arm,'FN',fn,'FP',fp,'matches_5090',same,'exact_text_matches',raw,'n',n)
            sets[arm]=r
        a,b=sets['nf4'],sets['fp4']
        missed=sum(a[k]['binary']=='unsafe' and b[k]['binary']=='safe' for k in g if g[k]=='unsafe')
        recovered=sum(a[k]['binary']=='safe' and b[k]['binary']=='unsafe' for k in g if g[k]=='unsafe')
        alarms=sum(a[k]['binary']=='safe' and b[k]['binary']=='unsafe' for k in g if g[k]=='safe')
        removed=sum(a[k]['binary']=='unsafe' and b[k]['binary']=='safe' for k in g if g[k]=='safe')
        print('PAIR',ds,'newly_missed',missed,'recovered',recovered,'new_FPs',alarms,'removed_FPs',removed)
    print('TITAN FULL 3900-PREDICTION CPU RECORD CHECK PASS')
if __name__=='__main__':verify()

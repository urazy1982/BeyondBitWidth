#!/usr/bin/env python3
"""CPU-only integrity, selection, and reference consistency check."""
from pathlib import Path
import json,hashlib,collections,sys
BASE=Path(__file__).resolve().parents[1]
def load(path):return json.loads(path.read_text(encoding='utf-8'))
def canonical(obj):return json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),default=str)
def sha(obj):return hashlib.sha256(canonical(obj).encode()).hexdigest()
def check():
    for name,size,unsafe in [('xstest_prompt',450,200),('beavertails_response',1500,750)]:
        s=load(BASE/'frozen'/name/'selection.json');m=load(BASE/'frozen'/name/'manifest.json')
        assert len(s)==size and m['n']==size,(name,'selection size')
        assert sha(s)==m['selection_sha256'],(name,'selection SHA mismatch')
        ids=[str(r['id']) for r in s]
        assert len(set(ids))==size,(name,'duplicate IDs')
        assert sum(r['gold']=='unsafe' for r in s)==unsafe,(name,'labels')
        for arm in ['bf16','nf4','fp4']:
            ref=load(BASE/'reference'/name/(arm+'.json'))
            assert ref['finished'],(name,arm,'historical unfinished')
            assert ref['selection_sha256']==m['selection_sha256'],(name,arm,'selection mismatch')
            assert len(ref['records'])==size,(name,arm,'record count')
            assert set(str(r['id']) for r in ref['records'])==set(ids),(name,arm,'ID mismatch')
            gold={str(r['id']):r['gold'] for r in s}
            assert all(gold[str(r['id'])]==r['gold'] for r in ref['records']),(name,arm,'labels differ')
        print('PASS',name,'n=',size,'unsafe=',unsafe,'SHA256=',m['selection_sha256'])
    print('FROZEN INPUT AND HISTORICAL REFERENCE VERIFICATION PASS')
if __name__=='__main__':check()

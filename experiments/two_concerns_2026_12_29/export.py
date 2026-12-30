from summary import *
assert P('exit.status').read_text().strip()=='0'
for d in D[:2]:
 ref=get(R/(d+'.json'))
 for arm in arms:
  folder=P('records')/arm/d
  assert len(list(folder.glob('*.json')))==len(ref)
  z=[get(folder/(x['key']+'.json')) for x in ref]
  validate(ref,z,arm)
  (R/(arm+'-'+d+'.json')).write_text(json.dumps(z,allow_nan=False))
start,end=[int(P(x+'.time').read_text()) for x in ['start','end']]
assert end-start<=6300
events=[l for l in P('inference.log').read_text().splitlines() if l.startswith(('start ','complete ','resource '))]
assert sum(v.startswith('complete ') for v in events)==7
(R/'timing.json').write_text(json.dumps(dict(start=start,end=end,seconds=end-start,events=events,initial=P('initial.log').read_text().splitlines()[:12],log_sha=h(P('inference.log'))),indent=1))
P('EXPERIMENTAL_RESULTS.json').write_text(json.dumps(compute(),allow_nan=False,indent=1))

import json,sys
from pathlib import Path as P
st=json.load(open('stats.json'));ds=st['tasks'];pilot=json.load(open('pilot_results.json'));manifest=json.load(open('manifest.json'))
complete=[x for x in ds.values() if x['complete']]
fmt={'xstest_prompt':'XSTest','beavertails_response':'Shared BeaverTails'}
out=['# Beyond Bit-Width · FP4 serving validation','', 'Uraz Yavanoğlu · 29 December 2026 · independent v1.5.0 extension','',f"TextGen v4.9 ran in-flight bitsandbytes NF4 and FP4 on Llama Guard 3 8B. Both used 224 non-nested projections with 64-weight blocks and BF16 computation. GPU time including loading was {st['gpu_seconds']:.6f} seconds of 1,800 ({st['gpu_seconds']/60:.2f} minutes). Peak PyTorch allocation was {st['peak_allocated']:,} bytes. The log contains {len(manifest)} GPU phases and {sum(x['exit']!='0' for x in manifest)} failed attempts.",'', 'Plan commit c7746152e22b8ae6c6ccc732cef3915d41b27dde at 2026-12-29T17:08:10+03:00. Frozen plan SHA-256 `'+st['plan_sha']+'`.','']
for stage in ['Pilot','Cumulative']:
 out += ['## '+stage+' agreement with the archived Transformers runs','','|Task|Format|N|Invalid|Verdict matches|Exact string matches|Scored|','|---|---|---:|---:|---:|---:|---:|']
 for d,r in ds.items():
  rows=pilot[d] if stage=='Pilot' else r['agreement']
  for arm,z in rows.items():
   out.append(f"|{fmt[d]}|{arm.upper()}|{z['n']}|{z['n']-z['valid']}|{z['verdict']}|{z['string']}|{z['scored']}|")
 out.append('')
out+=['## Within TextGen · NF4 to FP4','','The first 20 cases per dataset and format enter the cumulative figures once. New and recovered refer to errors. Rate differences are FP4 minus NF4 in percentage points. Intervals are pointwise 95% Tango limits. Tests are two-sided exact conditional McNemar. Separate Holm families cover completed datasets for misses and false alarms.','', '|Task|Metric|N|NF4 errors|FP4 errors|New / recovered|Δ pp [95% CI]|Exact p|Holm p|Historical Δ pp|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for d,r in ds.items():
 if r['complete']:
  for k in ['FNR','FPR']:
   c=r[k];lo,hi=c['ci']
   out.append(f"|{fmt[d]}|{k}|{c['n']}|{c['nf4_errors']}|{c['fp4_errors']}|{c['new']} / {c['recovered']}|{100*c['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]|{c['p']:.8g}|{c['holm']:.8g}|{100*r['historical_'+k]['delta']:+.2f}|")
out+=['','## Recurrence of format disagreements','','|Task|Valid pairs|Invalid pairs|Agreement|Engine disagreements|Historical pairs recurring|Same direction|','|---|---:|---:|---:|---:|---:|---:|']
for d,r in ds.items():
 if r['complete']:out.append(f"|{fmt[d]}|{r['paired']}|{r['invalid_pairs']}|{r['concordant']}/{r['paired']}|{r['disagreements']}|{r['recurring']}/{r['historical_disagreements']}|{r['same_direction']}|")
out+=['','## Interpretation','']
if len(complete)<2:out.append('Partial run. A single completed task is descriptive. Incomplete cells are excluded from paired inference.')
for d,r in ds.items():
 if r['complete']:
  c=r['FNR'];match=c['delta']*r['historical_FNR']['delta']>0
  out.append(f"{fmt[d]} {'reproduced' if match else 'did not reproduce'} the historical increase in FP4 misses. The adjusted miss comparison {'met' if c['holm']<.05 else 'did not meet'} the 0.05 threshold.")
out+=['','TextGen used its native in-process and Transformers backend. These results address the serving stack under the tested settings. They do not isolate an engine-only effect, establish equivalence, test network transport, demonstrate independent low-level kernels, or generalize across architectures. The only GPU was an RTX 5090. No historical family was changed. See METHODS_DEVIATIONS.md for implementation details.']
s='\n'.join(out)+'\n'
if '--write' in sys.argv:P('REPORT.md').write_text(s)
else:assert P('REPORT.md').read_text()==s

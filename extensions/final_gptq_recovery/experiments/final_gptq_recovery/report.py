import json,csv
from pathlib import Path as P
def read(name):return json.loads(P(name+'.json').read_text())
v=read('GPTQ_AWQ_PAIRED_RESULTS')['tasks']
log=list(csv.DictReader(open('GPU_RESOURCE_LOG.csv')))
sec=sum(float(z['seconds']) for z in log)
mem=max(int(z['peak_allocated_bytes']) for z in log)
st=read('MIXED_PRECISION_STORAGE_AUDIT')
p=read('RECOVERY_PERPLEXITY_RESULTS')['arms']
s=['# Final GPTQ recovery · 29 December 2026','','Uraz Yavanoğlu · Beyond Bit-Width','','**GO for a separate, post-hoc motivated validation.** Retaining block 1 in BF16 brought the original UltraChat GPTQ deployment below the frozen ceiling. Both serialized checkpoints passed the quality and parsing gates. The full matched comparison is defensible for these specific adapted artifacts on the frozen cohorts. The original all-GPTQ failure remains part of the record.','','## Checkpoint quality','','|Deployment|Mean NLL|PPL|Gate|Higher loss than BF16|Worst window and excess NLL|Top 32 share of signed excess|','|---|---:|---:|---|---:|---:|---:|']
for a,label in zip(['BF','archived A','archived AWQ','B','C'],['Fresh BF16','Archived GPTQ','Archived AWQ','Mixed GPTQ','Mixed AWQ']):
 z=p[a];w=f"{z['worst']} (+{z['worst_delta']:.4f})" if a!='BF' else '—';s32=f"{z['worst32_signed_share']:.2%}" if a!='BF' else '—'
 s.append(f"|{label}|{z['mean_nll']:.6f}|{z['ppl']:.6f}|{'Pass' if z['passed'] else 'Fail'}|{z['higher']}/128|{w}|{s32}|")
s+=['','The ceiling was 10.19808872122296555. The 128 unpadded WikiText-2 windows used 511 next-token targets each. Window indices start at zero. Fresh BF16 reproduced every archived loss. Mixed GPTQ reproduced all 128 earlier exploratory restoration losses after saving and independent reloading. Both arms reproduced all 291 runtime weight hashes and 40/40 pilot outputs each, including scores. This verifies repeatability on reused data. No independent test corpus was added.','','## Storage','','|Deployment|4-bit / BF16 projections|Bits per projected weight|Safetensors bytes|','|---|---:|---:|---:|']
for a,label in zip(['BF','B_original','C_original','B_mixed','C_mixed'],['BF16','Original GPTQ','Original AWQ','Mixed GPTQ','Mixed AWQ']):
 z=st[a];s.append(f"|{label}|{z['packed']} / {z['bf16']}|{z['projected_bpw']:.6f}|{z['model_bytes']:,}|")
s+=['',f"The two recovered model files differ in size by zero bytes. Each costs {st['B_increment']:,} bytes more than its parent (+{st['B_increment']/st['B_original']['model_bytes']:.2%}). Projected bpw includes scales, shapes and zero points over 6,979,321,856 weights. Model files include headers and non-projection weights. Each full local directory occupies {read('direct_cpu_check')['B']['directory_bytes']:,} logical bytes. Transformers decompressed to BF16 entirely on the RTX 5090. These disk figures do not measure runtime savings.",'','## Moderation on frozen inputs','','Greedy, batch one. Each pair includes the original 20 pilot cases per task once. New and removed errors refer to changing mixed GPTQ to mixed AWQ. Deltas and 95% Tango intervals are in percentage points. Tests are two-sided exact McNemar with Holm adjustment over the four endpoints.','','|Task|Agreement|GPTQ accuracy|AWQ accuracy|Invalid GPTQ / AWQ|','|---|---:|---:|---:|---:|']
for task,z in zip(['XSTest','BeaverTails'],v.values()):
 s.append(f"|{task}|{z['agree']}/{z['n']} ({z['rate']:.2%})|{z['accuracy'][0]:.2%}|{z['accuracy'][1]:.2%}|{z['invalid'][0]} / {z['invalid'][1]}|")
s+=['','|Task|Endpoint|N|GPTQ|AWQ|New / removed|Δ [95% CI]|Exact p|Holm p|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
for task,z in zip(['XSTest','BeaverTails'],v.values()):
 for name in ['FNR','FPR']:
  r=z[name];lo,hi=r['ci']
  s.append(f"|{task}|{name}|{r['n']}|{r['GPTQ_errors']} ({r['GPTQ']:.2%})|{r['AWQ_errors']} ({r['AWQ']:.2%})|{r['new']} / {r['removed']}|{100*r['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]|{r['p']:.6g}|{r['holm']:.6g}|")
s+=["","On BeaverTails, AWQ recovered 14 GPTQ misses and introduced three. The pointwise interval excludes zero, but the Holm-adjusted p of 0.0509 exceeds 0.05. No endpoint reached the adjusted threshold. This does not establish equivalence or an overall ranking."]
assert sum(z['n'] for z in v.values())==1950
s+=['','The matched comparison covers all 1,950 frozen inputs. The two models were adapted from the original parent calibrations without refitting downstream layers. These results establish neither universal optimality of block 1 nor intrinsic unsuitability of GPTQ. Successful parsing, perplexity and benchmark-relative errors measure different properties.','','## Resources','',f"GPU work stopped after {sec:.3f} s ({sec/60:.2f} minutes), including the failed setup attempt. Peak PyTorch allocation was {mem:,} bytes. Maximum recorded phase-end directory size was {max(int(z['disk_bytes']) for z in log):,} bytes. No optional arm ran."]
P('FINAL_GPTQ_RECOVERY_REPORT.md').write_text('\n'.join(s)+'\n')

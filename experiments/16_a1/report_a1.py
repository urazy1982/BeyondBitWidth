from analysis_a1 import *
def format_row(a):
 l,u=a['ci'];count='—' if a['endpoint']=='AUC' else f"{a['plus']}/{a['minus']}"
 scale=1 if a['endpoint']=='AUC' else 100
 return f"|{a['g']}|{a['d']}|{a['mapping']}|{a['endpoint']}|{count}|{a['n']}|{a['delta']*scale:+.5f} [{scale*l:.5f}, {scale*u:.5f}]|{a['p']:.6g}|{a['adjusted']:.6g}|".replace('beavertails_response','BeaverTails (shared 1,500-input subset)')
def report(z):
 out=['## A1 · separate post hoc activation-ordering amendment','','The original F-GA families remain primary. A1 uses the same 256 calibration inputs and changes only activation ordering in the primary recipe. The weight mode sorts calibration columns and restores their original order. The BF16 maximum input measurement describes the calibration distribution. Neither the gate nor the maxima establish why the earlier recipe degraded.','','|Checkpoint|BF16 perplexity|Amended perplexity|Ratio|Gate|','|---|---:|---:|---:|---|']
 for k,r in z['gates'].items():out.append(f"|{k}|{r['base']:.5f}|{r['ppl']:.5f}|{r['ratio']:.5f}|{r['passed']}|")
 out+=['','Twenty cases per task were required to parse with finite scores before full evaluation. All arm-by-task pilot counts appear in A1.stats.json.','','|Guard|GPTQ-ao file bytes|AWQ file bytes|GPTQ-ao tensor bytes|AWQ tensor bytes|','|---|---:|---:|---:|---:|']
 for g,r in z['storage'].items():out.append(f"|{g}|{r['gptq_ao']['file']}|{r['awq']['file']}|{r['gptq_ao']['payload']}|{r['awq']['payload']}|")
 out+=['','Both primary pairs have matching tensor layouts without g_idx. GPTQModel Llama uses 5,732,939,480 bytes across two shards, including 4,980,736 bytes in 224 group-index tensors.','','### Absolute BF16 input maxima','','|Guard|0|1|2|3|30|31|','|---|---|---|---|---|---|---|']
 for g,v in z['activation'].items():out.append('|'+g+'|'+'|'.join(map(str,v['blocks'].values()))+'|')
 out+=['','Llama block 1 ranks first of the six measured blocks. Qwen block 1 ranks fifth. Per-projection measurements are in A1.stats.json.','','### GPTQ-ao to AWQ','','U and S give new/removed misses and false alarms, respectively. Deltas use percentage points, except for AUROC on its original scale. Intervals are pointwise paired 95% Tango or DeLong. Holm adjustment covers six cells separately per endpoint, and four Qwen cells per Unsafe-only sensitivity endpoint.','','|Guard|Task|Action|Endpoint|New/removed|N|Change [95% CI]|p|Holm p|','|---|---|---|---|---|---:|---|---:|---:|']
 out += [format_row(x) for x in z['paired'] if x['family']!='descriptive']
 out+=['','### Descriptive agreement','','|Guard|Task|Comparison|Same verdict / N|','|---|---|---|---|']
 for v in z['agreement']:
  if v['mapping']!='Uonly':out.append('|{g}|{d}|{contrast}|{verdict}/{n}|'.format(**v).replace('beavertails_response','BeaverTails (shared 1,500-input subset)'))
 return '\n'.join(out)+'\n'
if __name__=='__main__':
 p=P('A1_RESULTS.md');s=report(read(B/'A1.stats.json'))
 if p.exists():assert p.read_text()==s
 else:p.write_text(s)

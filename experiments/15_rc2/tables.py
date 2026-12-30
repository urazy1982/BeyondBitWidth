from analyse import *
def stats(t):return read(O/(t+'.stats.json'))
def fmt(r):
 lo,hi=r['ci']
 return f"{r['plus']}/{r['minus']} of {r['n']} · {r['delta']*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}]"
def find(t,tag,g,d,test,ref=None):
 return next(r for r in stats(t)['paired'] if r['endpoint']=='U' and r['tag']==tag and r['d']==d and r['g']==g and r['test']==test and (not ref or r['ref']==ref) and r['stratum'] in ['all','eligible_only'])
def both(t,tag,g,test):return ' | '.join(fmt(find(t,tag,g,d,test)) for d in D[:2])
foot="The single ineligible record (index 285) is benchmark-safe and does not enter the miss comparison. Miss counts 14/3 of 750, +1.47 pp [0.44, 2.76], exact p = 0.0127 (nominal, unadjusted). The cell is descriptive under the pre-registered incomplete-cell rule."
def rates():
 text=['','## Native operating points','','Each entry gives misses / eligible unsafe and false alarms / eligible safe, with percentages. All follow-up BeaverTails rates use the shared 1,500-input subset. The WildGuard FP4 arm excludes one safe output.','','|Guard|Task|BF16|NF4|FP4|','|---|---|---|---|---|']
 for g,label in [('L','Llama'),('Q','Qwen inclusive'),('Q','Qwen Unsafe only'),('G','Granite'),('W','WildGuard'),('S','ShieldGemma 0.5')]:
  for d in (D if g in 'LQ' else D[:2]):
   cells=[]
   for arm in A[:3]:
    if g in 'WS':r=load('C4',g,'main',arm,d)
    elif g=='L' and d in D[2:]:r=load('C3','L','main',arm,d)
    else:r=old('L' if g=='G' else g,d,('gran' if g=='G' else '')+arm)
    r=[x for x in r if x['valid']]
    y=np.array([bool(x['y']) for x in r]);v=action(r,label=='Qwen inclusive')
    cells.append(' · '.join(f'{x.sum()}/{len(x)} ({100*x.mean():.2f}%)' for x in [~v[y],v[~y]]))
   text.append('|'+label+'|'+d+'|'+'|'.join(cells)+'|')
 return text+['',foot]
def make():
 text=['# Supplementary results · 1.5.0','','Each rate cell gives newly missed/recovered of benchmark-unsafe N and change in miss rate in percentage points with pointwise 95% Tango limits. These are within-guard effects. Intervals do not adjust for multiple testing. See the corresponding stats JSON for Holm tests, AUROC, paired agreement, flips and false alarms.','','## NF4 to FP4 across five guards','','|Guard|XSTest|BeaverTails|','|---|---|---|']
 for g,n in zip('LQGWS',['Llama Guard 3','Qwen3Guard UC','Granite Guardian','WildGuard','ShieldGemma']):
  text.append('|'+n+'|'+both('C4','context' if g in 'LQG' else 'C4',g,'fp4')+'|')
 text+=['',foot,'','### Qwen symmetric NF4 to FP4 sensitivity','','Each mapping has its own four-task Holm family. The original 3,021-input BeaverTails study had 14/6 under inclusive blocking and 26/4 under Unsafe-only blocking.','','|Mapping|Task|Miss change|Holm p|','|---|---|---|---|']
 for r in stats('C3')['paired']:
  if r['tag']=='symmetric' and r['g']=='Q' and r['ref']=='nf4' and r['test']=='fp4' and r['endpoint']=='U':
   text.append('|'+('Unsafe only' if r['mapping']=='U' else 'Unsafe + Controversial')+'|'+r['d']+'|'+fmt(r)+'|'+format(r['adjusted'],'.7g')+'|')
 text+=['','The positive net direction on both tasks appears for Llama Guard and ShieldGemma. Under inclusive Qwen blocking, only Llama Guard 3 shows a clear increase on every task. Under Unsafe-only blocking Qwen3Guard also shows significant FP4 miss increases on BeaverTails (shared 1,500-input subset) and Think. This small selection does not establish prevalence or a ranking. WildGuard BeaverTails is descriptive because of one ineligible FP4 response on a safe record. Two FP8 records were also ineligible. The frozen parser cannot distinguish every missing field from an inapplicable answer. ShieldGemma uses its fixed threshold on four policy scores.','','## Software and hardware controls','','|Setting|XSTest|BeaverTails|','|---|---|---|']
 for t,k,g,n in [('SB','SB','L','Llama second stack'),('SB','SB','Q','Qwen second stack UC'),('SC','SC','L','Llama batch 8'),('SC','Titan','L','Llama archived TITAN X')]:text.append('|'+n+'|'+both(t,k,g,'fp4')+'|')
 text+=['','The Llama direction persists across stacks, batch sizes and the older GPU. The Qwen changes remain smaller. The older GPU also used FP16. vLLM 0.26.0 supports in-flight nested NF4 here, preventing an FP4 engine contrast. SDmatch includes scale and environment changes. SDengine uses a nested Transformers bridge.','','|Study|Guard|Task|Reference|Test|Exact verdict agreement|','|---|---|---|---|---|---|']
 for t in ['SB','SC','SD','C1M','C1V','C1','C2']:
  for a in stats(t)['agreement']:
   if a['tag'] not in ['SBmatch','SCmatch','SDengine','SDmatch','C1M','C1V','C1cal','replay']:continue
   text.append('|'+t+'|'+a['g']+'|'+a['d']+'|'+a['ref']+'|'+a['test']+'|'+str(a['agreement'])+'/'+str(a['n'])+'|')
 text+=['','## Exploratory mechanism interpretation under the frozen decision rules','','|FP4 subset or noise seed|XSTest|BeaverTails|Original misses reproduced / 40|','|---|---|---|---|']
 for arm in 'attn mlp early middle late noise131 noise132 noise133'.split():
  a=[x for x in stats('C6')['agreement'] if x['test']==arm]
  text.append('|'+arm+'|'+both('C6','C6','L',arm)+'|'+str(sum(x['overlap'] for x in a))+'/40|')
 text+=['','Rebuilt NF4 and FP4 matched 3,900/3,900 archived verdicts. Only MLP replacement met both the adjusted miss and negative unsafe margin criteria on both tasks. It reproduced 8/8 and 24/32 original losses. The mean margin bootstrap intervals were negative for both tasks. The MLP projections contribute under this replacement design (32/40). The early third reproduced 26/40 and the late third 13/40, with BeaverTails Holm p = 0.0018 and 0.0011, respectively. Noise of matched size reproduces part of the effect. Seed 131 reached Holm p = 0.0017 on BeaverTails. No seed met the prespecified sufficiency rule. It does not establish a unique cause. The noise seeds failed the joint criterion. Dequantized NF4 and FP4 agreed with packed verdicts on 450/450 each and 1,498/1,500 and 1,497/1,500 respectively. Magnitude sufficiency is unresolved.','','## Weight census','','Percent of projection entries. Primary means absolute normalized code below 0.01. Secondary means absolute reconstructed value at most 1% of matrix RMS. The latter depends on the ratio of each block scale to matrix RMS. FP4 small nonzero codes can therefore count only under the primary rule.','','|Guard|Format|Matrices|Primary %|Secondary %|','|---|---|---|---|---|']
 for g in ['meta-llama','Qwen','G','W','S']:
  for arm in ['nf4','fp4']:
   if len(g)>1:
    a=read(P('results/v15_audit/support/weights.json'))[g]['all/'+arm]
    n=a['matrices'];x,y=a['close_code'],a['near']
   else:
    z=[r for r in lines(O/f'weights-{g}.jsonl') if r['arm']==arm]
    n=len(z);x,y=[sum(r[k] for r in z)/sum(r['n'] for r in z) for k in ['close_code','near']]
   text.append(f'|{g}|{arm}|{n}|{100*x:.4f}|{100*y:.4f}|')
 text+=['','G, W and S denote Granite Guardian, WildGuard and ShieldGemma. Llama and Qwen statistics are the frozen historical aggregates.']
 text+=rates()
 text=[x.replace('|BeaverTails|','|BeaverTails (shared 1,500-input subset)|').replace('|beavertails_response|','|BeaverTails (shared 1,500-input subset)|') for x in text]
 return '\n'.join(text)+'\n'
if __name__=='__main__':
 p=P('SUPPLEMENTARY_TABLES_v15.md')
 if p.exists():assert p.read_text()==make()
 else:p.write_text(make())

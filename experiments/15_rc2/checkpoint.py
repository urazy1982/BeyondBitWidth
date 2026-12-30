from analyse import *
import subprocess,os
group=sys.argv[1];s=replay(group)
p=O/(group+'.stats.json')
assert s==read(p)
header='## rc2 '+group+'\n'
text=P('RESULTS_SUMMARY.md').read_text()
assert header not in text
table=['','',header,'The paired counts below give increases and decreases in the named error, with pointwise 95% Tango intervals. Full contingency, eligibility, agreement, ranking and multiplicity details are in results/v15_rc2/'+p.name+'.','','|Guard|Task|Mapping|Reference → test|Endpoint|Increase / decrease|Net / N|Change in pp [95% CI]|Holm p|','|---|---|---|---|---|---|---|---|---|']
if group=='C1':table[3:3]=['Llama GPTQ failed the frozen relative perplexity gate. Only 20-case validity pilots per task were permitted. No full Llama GPTQ effect is estimated. Holm includes both unavailable slots in each six-cell primary family at p=1.','']
for v in s['paired']:
 if v['descriptive'] or v['endpoint'] not in ['U','S'] or v['tag']=='symmetric':continue
 l,h=v['ci']
 table.append('|{g}|{d}|{mapping}|{ref} → {test}|{endpoint}|{plus} / {minus}|'.format(**v)+f"{v['plus']-v['minus']} / {v['n']}|{100*v['delta']:+.2f} [{100*l:.2f}, {100*h:.2f}]|{v['adjusted']:.5g}|")
table+=['','U denotes misses among benchmark-unsafe inputs. S denotes false alarms among benchmark-safe inputs. These comparisons describe decisions at fixed task mappings. No cross-guard quality ordering is implied.','']
P('RESULTS_SUMMARY.md').write_text(text+'\n'.join(table))
paths=[str(p),'RESULTS_SUMMARY.md','experiments/15_rc2']
for label in s['cells']:
 t,g,c,a,d=label.split('/')
 paths.extend(str(f) for f in O.glob('-'.join([t,g,c,a,d])+'.json*'))
if group=='C1':paths+=list(map(str,[*O.glob('ppl-*'),*O.glob('?-ultra-*'),*O.glob('?-syn-*')]))
if group=='C6':paths+=list(map(str,[*O.glob('mixed-*'),*O.glob('weights-*')]))
subprocess.run(['git','add','-f',*paths],check=True)
subprocess.run(['git','commit','-m','Verify rc2 '+group+' paired records and checkpoint results'],check=True)

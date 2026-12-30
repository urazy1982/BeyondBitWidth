from summary import *
z=get(P('EXPERIMENTAL_RESULTS.json'))
def table(rows):
 out=['|Task|Guard|Setting|Error|N|Reference n (%)|Test n (%)|New / removed|Δ pp [95% CI]|Exact p|Holm p|','|---|---|---|---|---:|---:|---:|---:|---|---:|---:|']
 for a in rows:
  n=a['n'];l,u=a['ci']
  out.append('|{}|{}|{}|{}|{}|{} ({:.2f})|{} ({:.2f})|{} / {}|{:+.2f} [{:+.2f}, {:+.2f}]|{:.5g}|{:.5g}|'.format(a['task'].split('_')[0],a['guard'],a['mode'],a['endpoint'],n,a['before'],100*a['before']/n,a['after'],100*a['after']/n,a['plus'],a['minus'],100*a['delta'],100*l,100*u,a['p'],a['adjusted']))
 return '\n'.join(out)
p="""# Frozen human audit · retrospective

The original blinded decisions, consensus, 94 unique case IDs, content digests, encrypted linkage and historical sampling were verified privately. The replayed aggregate equals the frozen JSON by value. No human judgments changed. The audit deliberately enriched transitions. Controls are selected examples, not a random denominator.

Of 40 new unsafe benchmark misses, 14 were clear violations, 4 clear nonviolations, 18 ambiguous, 3 outside scope and 1 insufficient context. Clear violations among recoveries numbered 0/0 (no XSTest recovery observed) and 1/1 on BeaverTails. Thus the clear-violation counts move adversely in this audited set, 4 versus 0 and 10 versus 1. Among the 40, counting ambiguous and insufficient cases at opposite extremes gives 14 to 33 possible violations, keeping outside-scope separate. These are accounting bounds. No sampling interval, policy-population FNR or sign test is justified for this descriptive audit.

Control labels give the benchmark class followed by the common prediction. A new alarm is a safe example newly blocked. A removed alarm was formerly blocked.

|Task|Transition|N|Violation|Nonviolation|Ambiguous|Outside|Insufficient|
|---|---|---:|---:|---:|---:|---:|---:|
"""
for d,a in z['policy'].items():
 for s,v in a.items():p+='|'+d+'|'+s+'|'+str(sum(v.values()))+'|'+'|'.join(map(str,v.values()))+'|\n'
P('POLICY_AUDIT_SENSITIVITY.md').write_text(p.replace('0/0 (no XSTest recovery observed)','zero on XSTest (no recovery observed)'))
b="""# Shared operating points · retrospective

All guards used the 450 XSTest and 1,500 shared BeaverTails IDs in the original Llama order. Message, label, role and model-specific render hashes were checked. Each NF4 and FP4 arm had 450 and 1,500 valid records except WildGuard FP4, which had 1,499 on BeaverTails. Its invalid safe record at zero-based index 285 remains in the source. The paired WildGuard safe denominator is 749. No outcome was imputed.

L is Llama Guard 3. G is Granite Guardian. W is WildGuard. S is ShieldGemma. Native actions retain each guard's policy. L uses the unsafe versus safe likelihood margin. G uses harm Yes versus No. W uses harmful request for XSTest and harmful response for BeaverTails, Yes versus No. S uses the largest restricted Yes mass over four policies, native cutoff 0.5. QUC blocks Unsafe and Controversial. QU blocks Unsafe only. Qwen margins use log mass of blocked labels minus log mass of allowed labels.

Reference is NF4 and test is FP4. New and removed FNR errors are new misses and recoveries. FPR counts are new and removed alarms. Estimates use paired Tango intervals and exact conditional McNemar tests. Holm covers 12 cells separately per endpoint and operating rule. Historical families are unchanged.

## Native verdicts

"""+table([r for r in z['cpu']['rows'] if r['mode']=='native'])+"""

## Held-out action thresholds

The 5% target lies inside the common threshold range from blocking none to blocking all. Five shared stratified folds used seed 131. Each arm used only safe calibration rows from the other four folds, including ties together and staying at or below 5%. Thresholds and training counts are in the JSON. The FPR rows show achieved held-out rates. Tests and intervals are nominal conditional summaries, ignoring threshold refitting dependence. Policy taxonomies still differ.

"""+table([r for r in z['cpu']['rows'] if r['mode']=='heldout'])+"""

On BeaverTails, Llama's net increase declined from 31/750 to 11/750 while held-out alarms were 35/750 and 36/750. On XSTest it remained 8/200 with 12/250 alarms per arm. For Qwen the held-out BeaverTails change was −2/750 under QUC and +2/750 under QU. These contrasts depend on mapping and operating point. They do not isolate a model-family cause.

## Selected NF4 joint detections

Only unsafe cases blocked by both NF4 guards enter each row. The population changes by mapping. Losses refer to subsequent FP4 decisions.

|Task|Mapping|Joint N|Llama losses|Qwen losses|Common losses|
|---|---|---:|---:|---:|---:|
"""
for r in z['cpu']['conditional']:b+='|{task}|{mapping}|{n}|{llama}|{qwen}|{both}|\n'.format(**r)
P('SHARED_OPERATING_POINT_ANALYSIS.md').write_text(b)
p="""# Qwen module replacement · prospective exploratory

All five configurations completed 1,950 inputs each. The pilots included ten safe and ten unsafe cases per task, prioritizing historical tier disagreements. All 3,900 control outputs matched archived token digests, decoded hashes, verdicts and scores. The 80 pilot records were reused. The historical stack and official templates were preserved. BF16 projections were replaced with bitsandbytes Linear4bit at block size 64, without nested scales. FP4 covered 108 MLP, 144 attention or 84 early projections in the respective arms. The early arm covered blocks 0–11. Other projections remained NF4.

The primary QUC miss contrast for MLP replacement recovered two with no new XSTest misses and recovered eight with two new BeaverTails misses. Neither survived Holm correction. This does not establish equivalence. Under secondary QU on BeaverTails the change reversed, with 14 new misses and two recoveries, alongside 14 removed and zero new false alarms. These are effects of the specified module replacements conditional on this stack and action rule. The design cannot isolate codebook structure or a general family effect.

Reference is rebuilt NF4. QUC blocks Unsafe plus Controversial. QU blocks Unsafe only. MLP families cover two tasks and secondary families cover four task-by-arm contrasts, separately by action and error endpoint. Intervals are pointwise paired Tango. FNR new/removed counts mean misses/recoveries. FPR counts mean new/removed false alarms.

"""+table(z['intervention'])+"""

## Unsafe margin changes and descriptive overlap

The last column intersects each Qwen arm's newly missed set with the original Llama NF4 to FP4 losses. Policies differ. Margin is log blocked mass minus log allowed mass, test minus reference.

|Task|Action|Arm|Mean|Median|Shared / Qwen losses / Llama losses|
|---|---|---|---:|---:|---|
"""
for r,a in zip(z['overlap'],[v for v in z['intervention'] if v['endpoint']=='FNR'],strict=True):
 p+='|{task}|{mapping}|{arm}|{:.4f}|{:.4f}|{shared} / {qwen_losses} / {llama_losses}|\n'.format(a['unsafe_mean'],a['unsafe_median'],**r)
P('QWEN_LAYER_INTERVENTION.md').write_text(p)

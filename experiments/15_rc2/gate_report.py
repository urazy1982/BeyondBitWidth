from common import *
import statistics
for p in sorted(O.glob('ppl-*.json')):
 m=read(p)
 if m['passed']:continue
 k=p.stem[4:]
 f=O/(k+'.recheck.json');a=O/(k+'.inspection.json')
 if not (f.exists() and a.exists()):continue
 s=read(f);b=read(a)
 v=[json.loads(x)['loss'] for x in p.with_suffix('.jsonl').read_text().splitlines()]
 rel=[x['relative'] for x in b['matrices']]
 assert len(v)==128 and s['max_loss_diff']<=1e-5 and all(x[1]==0 for x in s['details'])
 txt=f"""# Perplexity investigation · {k}
The original 128-window PPL was {m['ppl']} ({m['ratio']:.4f} times the baseline). This exceeds the prespecified 1.15 investigation threshold. The median window NLL was {statistics.median(v):.5f}. An exploratory count found {sum(x>6 for x in v)}/128 windows with mean NLL above six. The complete frozen window record is retained.

A direct CPU unpack of {len(rel)} projection matrices against the source had median relative L2 error {statistics.median(rel):.6f}, maximum {max(rel):.6f}. Of {len(b['other'])} other tensors, {sum(x[1] for x in b['other'])} matched source values exactly. AWQ may rescale coupled tensors. Independent unpacking reproduced the stored BF16 expansion for every projection. Replacing the library modules with plain BF16 linear layers gave PPL {s['ppl']}, maximum absolute per-window NLL difference {s['max_loss_diff']}. No packing mismatch was observed. The precise reason for elevated language-modeling loss remains unresolved.

Keep this checkpoint flagged for sensitivity to calibration. The benchmark pilot gate remains mandatory. No retuning, inference of guard validity from PPL or substitution of a better-performing checkpoint.
"""
 f=O/(k+'.diagnostic.md')
 if not f.exists():f.write_text(txt)
 print(k,txt)

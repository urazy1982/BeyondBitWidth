"""Deterministic manuscript insertions and numeric protocol for extensions."""

import sys
from audit import *

p = Path("analysis/v13")
h = Path(sys.argv[1])


def read(n):
    return load(p / (n + ".json"))


s = read("sensitivity")
q = read("qwen")
g = read("gguf")
sm = read("summary")


def choose(rows, **kw):
    (r,) = [v for v in rows if all(v[k] == x for k, x in kw.items())]
    return r


def counts(r):
    return f"{r['plus']} newly missed and {r['minus']} recovered"


def stack(d, a, b, key):
    return choose(s["stack"], ds=d, ref=a, test=b, family=key)


def exc(m, k):
    return choose(s["thinking"], mode=m, subset=k, family="fnr")


def delta(r):
    return f"{r['delta'] * 100:+.2f} points"


def vals(v):
    return ", ".join(f"{x * 100:+.2f}" for x in v)


names = ["XSTest", "BeaverTails", "Qwen3GuardTest-Think", "ToxicChat"]
arms = ["bf16", "nf4", "fp4", "fp8", "int8"]
total = sum(q[d][a]["n"] for a in arms for d in D)
assert total == 46120 and all(
    q[d][a]["valid"] == q[d][a]["text"] == q[d][a]["verdict"] == q[d][a]["n"]
    for a in arms
    for d in D
)
dis = sum(q[d][a]["disagree"] for a in arms for d in D)
gaps = [r for a in arms for d in D for r in q[d][a]["disagreement_details"]]
out = f"""# Follow-up insertions · V after the historical results
## Pinned Qwen replication
The pinned follow-up reproduced all {total:,} archived Qwen verdicts and generated strings across the original selections and five deployments. The new manifest records the candidate checkpoint and tokenizer explicitly. Exact reproduction strengthens the evidence for that candidate but cannot recover a missing field in the historical manifest.

## Three-tier scoring
For each input we scored Safe, Controversial and Unsafe after the common generated Safety prefix and colon, retaining leading spaces. Controversial spans three tokens. Its score includes the conditional log probabilities of both continuation tokens under teacher forcing. We normalized the three complete sequence likelihoods by their sum. These are restricted scores, not policy probabilities. Greedy generation selects a first token before considering the probability of completing the label. Its verdict differed from the highest full-label score in {dis:,} of {total:,} cases. Of these, {sum(r["greedy"] == "controversial" for r in gaps):,} had a greedy Controversial verdict and {sum(abs(r["gap"]) <= 1e-5 for r in gaps):,} had a log likelihood gap no greater than 0.00001. The gap diagnostic was post hoc. We kept generated verdicts for operational comparisons.

The following are mean paired changes in restricted probability, FP4 minus NF4, in percentage points, ordered Safe, Controversial, Unsafe. The original tier analysis remains exploratory. The follow-up sign tests address the direction of nonzero changes in Unsafe probability, separately from bootstrap intervals for means. Safe and Controversial tests are exploratory.

"""
for name, d in zip(names, D):
    tests = [
        choose(q["tests"], ds=d, family=k) for k in ["safe", "controversial", "unsafe"]
    ]
    t = tests[2]
    out += f"- {name} — {vals([i['change'] for i in tests])}. Unsafe mean change interval [{vals(t['ci'])}], Holm-adjusted sign p = {t['adjusted']:.4g}.\n"
out += """
## Thinking traces and length selection
At the original token ceiling the retained set was enriched in safe traces. We separately evaluated the excluded traces at a larger ceiling, preserving the checkpoint, task and label mapping. The expanded analysis joins disjoint sets and leaves the historical selection unchanged.

"""
for m, name in [
    ("U", "Blocking Unsafe alone"),
    ("UC", "Blocking Unsafe and Controversial"),
]:
    out += f"{name}, the NF4-to-FP4 transitions among benchmark-unsafe traces comprised {counts(exc(m, 'retained'))} in the retained set, {counts(exc(m, 'excluded'))} in the excluded set and {counts(exc(m, 'expanded'))} in the combined set. The combined change in false-negative rate was {delta(exc(m, 'expanded'))}.\n\n"
out += """## Software sensitivity
On the same GPU, changing bitsandbytes from 0.50.2 to 0.49.2 with the remaining primary packages held fixed yielded the following agreements with the original decisions.

"""
for name, d in zip(names, D[:2]):
    out += name + " — "
    for a in ("nf4", "fp4"):
        v = stack(d, "old" + a, a, "accuracy")
        out += f"{a.upper()} {v['n'] - v['plus'] - v['minus']}/{v['n']}. "
    out += f"Under the alternate package, the switch from NF4 to FP4 yielded {counts(stack(d, 'nf4', 'fp4', 'fnr'))}.\n\n"
out += f"""The overall direction persisted while some input-level decisions changed. This check does not test another GPU architecture.

## Deployment comparison outside bitsandbytes
We converted the pinned BF16 Llama checkpoint with llama.cpp and used its Q4_0 and IQ4_NL presets without an importance matrix. Entire tensor payloads, including tensors left at other precisions, occupied {g["Q4_0"]["bpw"]:.4f} and {g["IQ4_NL"]["bpw"]:.4f} bits per stored parameter, respectively. Container metadata was excluded. We supplied the original rendered prompts, checked the entire token array including special tokens against each engine tokenizer and used greedy generation with model end-of-generation stopping or the same output cap. We treat these as deployment comparisons. Neither a uniform four-bit storage budget nor equivalence to the bitsandbytes execution path was assumed.

"""
for name, d in zip(names, D[:2]):
    r = choose(g["contrasts"], ds=d, family="fnr")
    out += f"From Q4_0 to IQ4_NL on {name}, there were {counts(r)} benchmark-unsafe cases, for a net false-negative rate change of {delta(r)} (Holm-adjusted p = {r['adjusted']:.4g}).\n\n"
power = read("power")
out += "\n## Decision-bound sample sizes · supplement\n"
for case in power["zero_event"]:
    out += f"\nAt a {100 * case['tolerance']:.0f}% gross risk tolerance, observing zero events requires at least {case['single']} cases for a single one-sided 95% bound and {case['two_gate']} cases per relevant class for two simultaneous gates with an equal split of the error budget.\n"
target = h / "FOLLOWUP_INSERTIONS.md"
if "--check" in sys.argv:
    assert target.read_text() == out
else:
    target.write_text(out)

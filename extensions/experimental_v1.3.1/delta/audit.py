from pathlib import Path
import json, math, re, itertools
import numpy as np
from scipy.stats import beta, binomtest, norm
from scipy.optimize import brentq
from collections import defaultdict, Counter

D = ["xstest_prompt", "beavertails_response", "qwen_thinking", "toxicchat_prompt"]
A = ["bf16", "nf4", "fp4", "fp8", "int8"]
R = Path("results")
L = R / "llama_guard_replication_results"
Q = R / "five_results"


def load(p):
    return json.loads(p.read_text())


def index(rows):
    d = {x["id"]: x for x in rows}
    if len(rows) != len(d):
        raise ValueError("duplicate id")
    return d


def pair(a, b):
    if a.keys() != b.keys() or any(a[i]["gold"] != b[i]["gold"] for i in a):
        raise ValueError("pair mismatch")


def exact(b, c):
    return binomtest(b, b + c).pvalue if b + c else 1.0


def holm(p):
    v = np.array(p)
    i = v.argsort()
    return np.minimum(1, np.maximum.accumulate(v[i] * np.arange(len(i), 0, -1)))[
        i.argsort()
    ].tolist()


def tango(c, b, n):
    # positive discordance c, negative b. Profile total discordance under fixed difference.
    if b + c == 0:
        z2 = norm.ppf(0.975) ** 2
        return [-z2 / (n + z2), z2 / (n + z2)]
    d = (c - b) / n

    def f(x):
        u = (b + c) / n + x * d
        s = (u + math.sqrt(max(0, u * u - 4 * (x * d - (1 - (b + c) / n) * x * x)))) / 2
        return n * (d - x) ** 2 - norm.ppf(0.975) ** 2 * (s - x * x)

    return [brentq(f, -1, d) if d > -1 else -1, brentq(f, d, 1) if d < 1 else 1]


def cp(x, n, alpha=0.05):
    if not 0 <= x <= n or n <= 0 or not 0 < alpha < 1:
        raise ValueError
    return 1.0 if x == n else float(beta.ppf(1 - alpha, x + 1, n - x))


def accept(
    missed, n, new_alarm, safe_n, *, max_miss, max_alarm, repeated, complete, alpha=0.05
):
    if not (0 <= max_miss <= 1 and 0 <= max_alarm <= 1):
        raise ValueError
    return (
        complete
        and repeated
        and cp(missed, n, alpha / 2) <= max_miss
        and cp(new_alarm, safe_n, alpha / 2) <= max_alarm
    )


def contrast(a, b):
    plus = int((~a & b).sum())
    minus = int((a & ~b).sum())
    return dict(
        n=len(a),
        before=int(a.sum()),
        after=int(b.sum()),
        plus=plus,
        minus=minus,
        delta=(plus - minus) / len(a),
        ci=tango(plus, minus, len(a)),
        p=exact(plus, minus),
        upper=cp(plus, len(a)),
    )


def correct(rows):
    for group in set(r["family"] for r in rows):
        s = [r for r in rows if r["family"] == group]
        for r, p in zip(s, holm([r["p"] for r in s])):
            r["adjusted"] = p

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


def main():
    rows = []
    cross = []
    haz = {}
    total = 0
    for ds in D:
        guards = {}
        for root in [Q, L] if ds in D[:2] else [Q]:
            arms = A if root == Q else A[:3]
            data = {a: index(load(root / ds / (a + ".json"))["records"]) for a in arms}
            total += sum(map(len, data.values()))
            for a in arms:
                pair(data["nf4"], data[a])
            ids = sorted(data["nf4"])
            y = np.array([data["nf4"][i]["gold"] == "unsafe" for i in ids])
            if root == L:
                hazard = [
                    set(re.findall(r"S\d+", data["nf4"][i]["output"]))
                    for i, g in zip(ids, y)
                    if g and data["nf4"][i]["binary"] == "unsafe"
                ]
                haz[ds] = dict(
                    multiple=sum(len(z) > 1 for z in hazard),
                    codes=Counter(k for z in hazard for k in z),
                )
            for mode in ["Q_UC", "Q_U"] if root == Q else ["L"]:
                pred = {
                    a: np.array(
                        [
                            data[a][i]["prediction"] == "unsafe"
                            if mode == "Q_U"
                            else data[a][i]["binary"] == "unsafe"
                            for i in ids
                        ]
                    )
                    for a in arms
                }
                guards[mode] = {a: dict(zip(ids, pred[a])) for a in arms}
                for a, b in itertools.combinations(arms, 2):
                    for endpoint, v in [
                        ("FNR", lambda x: ~x[y]),
                        ("FPR", lambda x: x[~y]),
                        ("ACC", lambda x: x == y),
                    ]:
                        group = a + b
                        if mode == "Q_U":
                            group = a + b
                        rows.append(
                            dict(
                                ds=ds,
                                guard=mode,
                                ref=a,
                                test=b,
                                endpoint=endpoint,
                                family=mode + group + endpoint,
                                **contrast(v(pred[a]), v(pred[b])),
                            )
                        )
        if "L" in guards:
            for m in ["Q_UC", "Q_U"]:
                for cond in ["allUnsafe", "nf4", "bf16"]:
                    z = [
                        i
                        for i, g in zip(ids, y)
                        if g
                        and (
                            cond == "allUnsafe"
                            or all(guards[u][cond][i] for u in ["L", m])
                        )
                    ]

                    def detect(u, a):
                        return np.array([guards[u][a][i] for i in z], int)

                    def change(u):
                        return detect(u, "fp4") - detect(u, "nf4")

                    diff = change("L") - change(m)
                    lo = int((diff < 0).sum())
                    hi = int((diff > 0).sum())
                    cross.append(
                        dict(
                            ds=ds,
                            m=m,
                            condition=cond,
                            n=len(z),
                            L=int(detect("L", "nf4").sum()),
                            Q=int(detect(m, "nf4").sum()),
                            lower=lo,
                            higher=hi,
                            p=exact(lo, hi),
                            family="shared" if cond == "allUnsafe" else "conditional",
                        )
                    )
    correct(rows)
    correct(cross)
    traces = load(R / "v13_thinking/lengths.json")["rows"]
    tr = {}
    for name, subset in [
        ("all", traces),
        ("in", [x for x in traces if x["tokens"] <= 1536]),
        ("out", [x for x in traces if x["tokens"] > 1536]),
    ]:
        tr[name] = dict(
            n=len(subset),
            labels=Counter(x["gold"] for x in subset),
            length=np.percentile(
                [x["tokens"] for x in subset], [0, 25, 50, 75, 100]
            ).tolist(),
        )
    assert total == 51970
    repeat = sum(
        len(index(load(p)["records"])) for p in R.glob("*repeat*/*/*_[AB].json")
    )
    assert repeat == 13944
    return dict(
        primary=total,
        repeat=repeat,
        contrasts=rows,
        cross=cross,
        hazard=haz,
        thinking=tr,
    )


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))

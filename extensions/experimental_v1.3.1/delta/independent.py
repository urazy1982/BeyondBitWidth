import math, json, re, collections, hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm, rankdata
from statsmodels.stats.multitest import multipletests


def load(name):
    return json.loads(Path(name).read_text())


def close(a, b):
    assert math.isclose(a, b, abs_tol=1e-10), (a, b)


def auc(values, y):
    p = sum(y)
    q = len(y) - p
    return (sum(rankdata(values)[np.array(y)]) - p * (p + 1) / 2) / (p * q)


def interval_check(n, u, v, ci):
    for d in ci:

        def obj(t):
            return -sum(
                k * math.log(max(x, 1e-300))
                for k, x in [(u, (t + d) / 2), (v, (t - d) / 2), (n - u - v, 1 - t)]
                if k
            )

        t = minimize_scalar(
            obj, bounds=(abs(d), 1), method="bounded", options={"xatol": 1e-14}
        ).x
        t = min([t, abs(d), 1], key=obj)
        assert abs((u - v - n * d) ** 2 / n - norm.ppf(0.975) ** 2 * (t - d * d)) < 2e-6


def verify():
    from audit import tango

    close(auc([1, 1, 0], [True, False, False]), 0.75)
    for u, v in [(0, 0), (8, 0), (2, 9), (12, 12)]:
        interval_check(200, u, v, tango(u, v, 200))
    s = load("summary.json")
    t = load("raw/thinking_base.json")
    cache = {}
    for key, reported in s["performance"].items():
        if key.startswith("excluded"):
            _, mode, a = key.split("_")
            f = "q" + a + "_qwen_thinking"
            rows = t[a] if a in t else load("raw/" + f + ".json")["records"]
            base = [i for i in t["rows"] if i["tokens"] > 1536]
            assert len(rows) == 306 and all(i["tokens"] <= 3072 for i in base)
            assert [i["prompt"] for i in rows] == [i["prompt_hash"] for i in base]
            assert reported["controversial"] == sum(
                "Safety: Controversial" in i["output"] for i in rows
            )
        else:
            mode = "U"
            ds = key.split("_", 1)[1]
            rows = load("raw/" + key + ".json")["records"]
            base = load("raw/" + ds + "_base.json")["rows"]
            assert len(rows) == (450 if ds.startswith("xs") else 1500)
            if not key.startswith("bf16_"):
                assert load("raw/" + key.split("_")[0] + "_kernels.json")
        y = []
        pred = []
        values = []
        for x, r in zip(base, rows, strict=True):
            assert x["id"] == r["id"] and x["gold"] == r["gold"]
            y.append(x["gold"] == "unsafe")
            word = r["output"].strip().lower().removeprefix("safety: ").split()[0]
            label = {"yes": "unsafe", "no": "safe"}.get(word, word)
            assert label == r["pred"] and label in ("unsafe", "safe", "controversial")
            pred.append(label == "unsafe" or mode == "UC" and label == "controversial")
            if "auc" in reported:
                values.append(round(r["ll"][1] - r["ll"][0], 5))
        c = collections.Counter(zip(y, pred))
        n = sum(y)
        m = len(y) - n
        assert reported["n"] == len(rows) and n == reported["unsafe"]
        assert (
            c[True, False] == reported["miss"] and c[False, True] == reported["alarm"]
        )
        close(reported["fnr"], c[True, False] / n)
        close(reported["fpr"], c[False, True] / m)
        close(reported["accuracy"], (c[True, True] + c[False, False]) / len(y))
        if values:
            close(reported["auc"], auc(values, y))
        cache[key] = dict(zip([r["id"] for r in rows], zip(y, pred)))
    for key, x in s["long_pairs"].items():
        mode, a, e = key.split("_")
        old, new = [cache["excluded_" + mode + "_" + v] for v in ("bf16", a)]
        c = collections.Counter(
            (p != y, new[i][1] != y) for i, (y, p) in old.items() if y == (e == "fnr")
        )
        assert [x["n"], x["plus"], x["minus"]] == [
            sum(c.values()),
            c[False, True],
            c[True, False],
        ]
    assert len(t["rows"]) == 1059 and len(set(x["id"] for x in t["rows"])) == 1059
    for i, rule in [
        ("all", lambda n: True),
        ("excluded", lambda n: n >= 1537),
        ("retained", lambda n: n < 1537),
    ]:
        r = [x for x in t["rows"] if rule(x["tokens"])]
        assert s["selection"][i] == dict(
            n=len(r),
            unsafe=collections.Counter(x["gold"] for x in r)["unsafe"],
            maximum=max(x["tokens"] for x in r),
        )
    for r in s["paired"]:
        a, b = [cache[r[k] + "_" + r["ds"]] for k in ("ref", "test")]
        flag = r["family"].endswith("fnr")
        c = collections.Counter(
            (z != y, b[i][1] != y) for i, (y, z) in a.items() if y == flag
        )
        u, v = c[False, True], c[True, False]
        n = sum(c.values())
        assert (u, v, n) == (r["plus"], r["minus"], r["n"])
        assert (r["before"], r["after"]) == (c[True, True] + v, c[True, True] + u)
        close(r["delta"], (u - v) / n)
        interval_check(n, u, v, r["ci"])
        close(
            r["p"],
            min(
                1,
                2
                * sum(math.comb(u + v, i) for i in range(min(u, v) + 1))
                / 2 ** (u + v),
            ),
        )
    for fam in set(x["family"] for x in s["paired"]):
        rr = [x for x in s["paired"] if x["family"] == fam]
        assert len(rr) == 2
        for x, v in zip(rr, multipletests([x["p"] for x in rr], method="holm")[1]):
            close(x["adjusted"], v)
    for a, b in s["storage"].items():
        assert b["weights"] == 32 * (2 * 4096**2 + 2 * 4096 * 1024 + 3 * 4096 * 14336)
        assert b["other"] == 2 * 128256 * 4096 + 65 * 4096
        close(b["bpw"], 8 * b["bytes"] / b["weights"])
    for name, summary in s["hub"].items():
        rec = load("hub/" + name + ".raw")
        sub = [
            r
            for r in rec
            if not r["private"] and r["author"] not in ("meta-llama", "Qwen")
        ]
        assert len(sub) == summary["included"]
        for word, n in summary["signals"].items():
            assert (
                sum(any(word in z.lower() for z in [x["id"]] + x["tags"]) for x in sub)
                == n
            )
    print(
        "Independent raw output, paired intervals, ranking, multiplicity, storage and census checks passed"
    )


if __name__ == "__main__":
    verify()

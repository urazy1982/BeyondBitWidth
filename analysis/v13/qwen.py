from scores import *
import sys

out = {}
tests = []
ranking = []
for ds in D:
    probs = {}
    tiers = {}
    info = {}
    for a in A:
        rows, v = read(ds, a, True)
        if not probs:
            prompts = [x["prompt"] for x in rows]
        assert prompts == [x["prompt"] for x in rows]
        y = np.array([x["gold"] == "unsafe" for x in rows])
        tiers[a] = np.array(
            [["safe", "controversial", "unsafe"].index(x["pred"]) for x in rows]
        )
        probs[a] = softmax([x["ll"] for x in rows], axis=1)
        v["mass"] = probs[a].mean(0).tolist()
        v["attempted"] = len(rows)
        v["valid"] = len(rows) - v["invalid"]
        v["different_text"] = len(rows) - v["text"]
        v["different_verdict"] = len(rows) - v["verdict"]
        ll = np.array([x["ll"] for x in rows])
        gap = ll.max(1) - ll[np.arange(len(y)), tiers[a]]
        v["disagreement_details"] = [
            dict(
                id=x["id"],
                greedy=x["pred"],
                restricted=["safe", "controversial", "unsafe"][int(ll[j].argmax())],
                gap=float(gap[j]),
            )
            for j, x in enumerate(rows)
            if ll[j].argmax() != tiers[a][j]
        ]
        for name, s in [("U", probs[a][:, 2]), ("UC", 1 - probs[a][:, 0])]:
            v[name] = dict(auc=delong(y, s), ap=average_precision_score(y, s))
        info[a] = v
    delta = probs["fp4"] - probs["nf4"]
    ix = bootstrap(y)
    for i, name in enumerate(["safe", "controversial", "unsafe"]):
        u = delta[:, i]
        tests.append(
            dict(
                ds=ds,
                family=name,
                p=exact(int((u > 0).sum()), int((u < 0).sum())),
                change=u.mean(),
                ci=ci(u[ix].mean(1)),
            )
        )
    for name, score in [("U", lambda x: x[:, 2]), ("UC", lambda x: 1 - x[:, 0])]:
        comp = delong(y, score(probs["fp4"]), score(probs["nf4"]))
        ranking.append(dict(ds=ds, mode=name, family="Qwen_paired_auc", **comp))
    diff = tiers["fp4"] - tiers["nf4"]
    info["down"] = int((diff < 0).sum())
    info["up"] = int((diff > 0).sum())
    out[ds] = info
correct(tests)
correct(ranking)
out["paired_auc"] = ranking
out["tests"] = tests
print(json.dumps(out, indent=1))

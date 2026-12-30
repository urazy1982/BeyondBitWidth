from audit import *
from scipy.stats import mannwhitneyu

rows = []
for root in [Q, L]:
    for ds in D if root == Q else D[:2]:
        x = index(load(root / ds / "nf4.json")["records"])
        b = index(load(root / ds / "fp4.json")["records"])
        lengths = (
            {
                i: r["tokens"]
                for i, r in index(load(root / ds / "selection.json")).items()
            }
            if root == Q
            else {
                i: r[0]
                for i, r in load(R / "v13_llama_scores/lengths.json")[ds].items()
            }
        )
        z = [[], []]
        for i in x:
            z[int(x[i]["binary"] != b[i]["binary"])].append(lengths[i])
        rows.append(
            dict(
                ds=ds,
                model=root.name,
                family="length",
                median_stable=np.median(z[0]),
                median_flip=np.median(z[1]),
                p=mannwhitneyu(*z).pvalue,
                maximum=max(lengths.values()),
            )
        )
correct(rows)
print(json.dumps(rows, indent=1))

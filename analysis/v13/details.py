from scores import *
from scipy.stats import spearmanr

out = {}
for ds in D[:2]:
    a, b = (read(ds, k)[0] for k in ["nf4", "fp4"])
    y = np.array([x["gold"] == "unsafe" for x in a])
    ref = np.array([x["pred"] == "unsafe" for x in a])
    greedy = np.array([x["pred"] == "unsafe" for x in b])
    ix = bootstrap(y)
    s0 = np.array([x["margin"] for x in a]).round(5)
    s1 = np.array([x["margin"] for x in b]).round(5)
    cal, ts = folds(y, s1, ref)
    data = dict(
        threshold_min=min(ts),
        threshold_max=max(ts),
        threshold_sd=np.std(ts, ddof=1),
        calibrated_auc_basis="same FP4 ranking, operating rule varies by fold",
        calibrated_vs_greedy_fnr=contrast(~greedy[y], ~cal[y]),
        calibrated_vs_greedy_fpr=contrast(greedy[~y], cal[~y]),
    )
    changed = ref != greedy
    for name, s in [("absolute_nf4", abs(s0)), ("absolute_delta", abs(s1 - s0))]:

        def diff(j):
            subset = changed[j]
            return (
                np.median(s[j][subset]) - np.median(s[j][~subset])
                if subset.any() and (~subset).any()
                else np.nan
            )

        boot = np.array([diff(j) for j in ix])
        data[name] = dict(
            delta_median=diff(np.arange(len(s))),
            ci=ci(boot[np.isfinite(boot)]),
            omitted=int(np.isnan(boot).sum()),
        )
    for arm in A:
        rows, v = read(ds, arm)
        scores = np.array([x["p"][-1] for x in rows])
        m = np.array([x["margin"] for x in rows])
        calbins = []
        for j in range(10):
            use = np.minimum((scores * 10).astype(int), 9) == j
            if use.any():
                calbins.append(
                    dict(
                        bin=j,
                        n=int(use.sum()),
                        estimated=scores[use].mean(),
                        observed=y[use].mean(),
                    )
                )
        data[arm] = dict(
            reliability=calbins,
            max_rounding_error=float(np.max(abs(m - m.round(5)))),
            threshold_rule_mismatches=int(
                sum((r["margin"] > 0) != (r["pred"] == "unsafe") for r in rows)
            ),
        )
    out[ds] = data
print(json.dumps(out, indent=1))

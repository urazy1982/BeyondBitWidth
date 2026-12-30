from audit import *

s = load(Path("analysis/output/supp.json"))["tier_strict_all"]
rows = []
for d in D:
    data = {a: index(load(Q / d / (a + ".json"))["records"]) for a in A}
    for a, b in itertools.combinations(A, 2):
        pair(data[a], data[b])
        ids = list(data[a])

        def tier(arm):
            return np.array(
                [
                    ["safe", "controversial", "unsafe"].index(
                        data[arm][i]["prediction"]
                    )
                    for i in ids
                ]
            )

        x, y = tier(a), tier(b)
        unsafe = np.array([data[a][i]["gold"] == "unsafe" for i in ids])
        for mode, lo, hi in [
            ("tier", y < x, y > x),
            ("unsafe_only", (x == 2) & (y < 2) & unsafe, (x < 2) & (y == 2) & unsafe),
        ]:
            plus = int(lo.sum())
            minus = int(hi.sum())
            for group in (
                ["all_pairs", "nf4_fp4"] if (a, b) == ("nf4", "fp4") else ["all_pairs"]
            ):
                rows.append(
                    dict(
                        ds=d,
                        ref=a,
                        test=b,
                        family=mode + "_" + group,
                        down=plus,
                        up=minus,
                        p=exact(plus, minus),
                    )
                )
correct(rows)
for r in rows:
    if not r["family"].endswith("all_pairs"):
        continue
    (ref,) = [
        x
        for x in s
        if x["a"] == r["ref"] and x["b"] == r["test"] and x["ds"] == r["ds"]
    ]
    keys = (
        ["down", "up", "p_holm40"]
        if r["family"].startswith("tier")
        else ["nm", "rc", "p_strict_holm40"]
    )
    assert np.allclose(
        [ref[k] for k in keys], [r["down"], r["up"], r["adjusted"]], atol=1e-15
    )
print(json.dumps(rows, indent=1))
historical = load(Path("analysis/output/extra.json"))
for r in rows:
    if r["family"] == "tier_nf4_fp4":
        expected = historical["tier"][r["ds"]]["nf4-fp4"]["p_holm"]
    elif r["family"] == "unsafe_only_nf4_fp4":
        expected = historical["controversial"][r["ds"]]["strict"]["p_holm"]
    else:
        continue
    assert math.isclose(r["adjusted"], expected, rel_tol=1e-11, abs_tol=1e-15)

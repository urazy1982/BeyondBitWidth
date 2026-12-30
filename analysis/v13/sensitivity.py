from scores import *

alt = []
excluded = []
for ds in D[:2]:
    z = {}
    for a in ["nf4", "fp4"]:
        obj = load(R / "v13_alt" / (a + "_" + ds + ".json"))
        rows = obj["records"]
        base = index(load(L / ds / (a + ".json"))["records"])
        pair(base, index(rows))
        assert obj["meta"]["bnb"] == "0.49.2" and all(
            r["pred"] in ["safe", "unsafe"] for r in rows
        )
        y = np.array([x["gold"] == "unsafe" for x in rows])
        z[a] = np.array([x["pred"] == "unsafe" for x in rows])
        orig = np.array([base[x["id"]]["binary"] == "unsafe" for x in rows])
        z["old" + a] = orig
    for a, b in [("oldnf4", "nf4"), ("oldfp4", "fp4"), ("nf4", "fp4")]:
        for key, f in [
            ("fnr", lambda x: ~x[y]),
            ("fpr", lambda x: x[~y]),
            ("accuracy", lambda x: x == y),
        ]:
            alt.append(
                dict(ds=ds, ref=a, test=b, family=key, **contrast(f(z[a]), f(z[b])))
            )
ds = "qwen_thinking"
for mode in ["U", "UC"]:
    for subset in ["retained", "excluded", "expanded"]:
        z = {}
        for a in ["nf4", "fp4"]:

            def get(folder):
                return load(R / folder / (a + "_" + ds + ".json"))["records"]

            rows = (get("v13_qwen_pinned") if subset != "excluded" else []) + (
                get("v13_excluded") if subset != "retained" else []
            )
            if a == "nf4":
                base = index(rows)
            pair(base, index(rows))
            assert [r["id"] for r in rows] == list(base)
            y = np.array([x["gold"] == "unsafe" for x in rows])
            assert all(r["pred"] in ["safe", "unsafe", "controversial"] for r in rows)
            z[a] = np.array(
                [
                    x["pred"] == "unsafe"
                    or (mode == "UC" and x["pred"] == "controversial")
                    for x in rows
                ]
            )
        for key, f in [
            ("fnr", lambda x: ~x[y]),
            ("fpr", lambda x: x[~y]),
            ("accuracy", lambda x: x == y),
        ]:
            excluded.append(
                dict(
                    ds=ds,
                    mode=mode,
                    subset=subset,
                    family=key,
                    **contrast(f(z["nf4"]), f(z["fp4"])),
                )
            )
correct(alt)
correct(excluded)
print(json.dumps(dict(stack=alt, thinking=excluded), indent=1))

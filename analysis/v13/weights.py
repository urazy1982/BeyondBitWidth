from audit import *
import csv

out = {}
for path in sorted((R / "v13_actual_weights").glob("*.csv")):
    meta = load(path.with_suffix(".json"))
    rows = list(csv.DictReader(path.open()))
    groups = defaultdict(list)
    lookup = {}
    layers = 32 if "llama" in path.name else 36
    for r in rows:
        _, _, i, kind, proj, _ = r["name"].split(".")
        key = (r["name"], r["arm"])
        assert key not in lookup
        lookup[key] = r
        for g in ("all", kind, proj, "depth" + str(int(i) * 3 // layers), "layer" + i):
            groups[g + "/" + r["arm"]].append(r)
    stats = {}
    codes = list(csv.DictReader((R / "v13_codes" / path.name).open()))
    assert [(r["name"], r["arm"], r["n"]) for r in rows] == [
        (r["name"], r["arm"], r["n"]) for r in codes
    ]
    for r, t in zip(rows, codes):
        r["close_code"] = t["close_code"]
    for g, rs in groups.items():

        def v(k):
            return np.array([float(r[k]) for r in rs])

        n = v("n")
        sq = n * v("rms") ** 2
        stats[g] = dict(
            matrices=len(rs),
            n=int(n.sum()),
            relative=float(np.sqrt(np.average(v("relative") ** 2, weights=sq))),
            mae=np.average(v("mae"), weights=n),
            maximum=max(v("maximum")),
            range_relative=np.percentile(v("relative"), [0, 25, 50, 75, 100]).tolist(),
            **{
                k: v(k).sum() / n.sum()
                for k in ["zero_code", "zero", "near", "close_code"]
            },
        )
    assert len(lookup) == layers * 14
    for key in ["relative", "near", "zero_code", "zero"]:
        dif = np.array(
            [
                float(lookup[m, "fp4"][key]) - float(lookup[m, "nf4"][key])
                for m, a in lookup
                if a == "nf4"
            ]
        )
        stats[key + "_larger"] = int((dif > 0).sum())
    out[path.stem] = stats
assert len(out) == 2
print(json.dumps(out, indent=1))

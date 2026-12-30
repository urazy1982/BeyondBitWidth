from scores import *

out = {"contrasts": []}
for ds in D[:2]:
    z = {}
    for a in ["Q4_0", "IQ4_NL"]:
        v = load(R / "v13_gguf" / (a + "_" + ds + ".json"))
        rows = v["records"]
        base = load(L / ds / "llama_selection.json")
        pair(index(rows), index(base))
        assert [x["id"] for x in rows] == [x["id"] for x in base]
        if a == "Q4_0":
            prompts = [(x["prompt"], x["tokens"]) for x in rows]
        assert prompts == [(x["prompt"], x["tokens"]) for x in rows]
        z[a] = np.array([x["pred"] == "unsafe" for x in rows])
        y = np.array([x["gold"] == "unsafe" for x in rows])
        assert all(x["pred"] in ["safe", "unsafe"] for x in rows)
        out[a] = {k: v["meta"][k] for k in ["bpw", "file", "bytes", "params", "types"]}
    for key, f in [
        ("fnr", lambda x: ~x[y]),
        ("fpr", lambda x: x[~y]),
        ("accuracy", lambda x: x == y),
    ]:
        out["contrasts"].append(
            dict(ds=ds, family=key, **contrast(f(z["Q4_0"]), f(z["IQ4_NL"])))
        )
correct(out["contrasts"])
print(json.dumps(out, indent=1))

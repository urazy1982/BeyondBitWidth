import hashlib
from audit import *
from census import census
from sklearn.metrics import roc_auc_score

raw = Path("raw")


def get(arm, ds, pilot=False):
    f = raw / (arm + "_" + ds + ("_pilot" if pilot else "") + ".json")
    o = load(f)
    rows = o["records"]
    assert rows == [
        json.loads(x) for x in f.with_suffix(".jsonl").read_text().splitlines()
    ]
    assert hashlib.sha256(json.dumps(rows).encode()).hexdigest() == o["hash"]
    assert o["meta"]["cc"] == [12, 0] and o["meta"]["sample"] == False
    isq = ds == "qwen_thinking"
    base = load(raw / ("thinking_base.json" if isq else ds + "_base.json"))
    assert base["selection"] == o["selection"]
    check = [x for x in base["rows"] if not isq or x["tokens"] > 1536]
    if pilot:
        check = check[: 2 if isq else 10]
    pair(index(check), index(rows))
    for x, r in zip(check, rows, strict=True):
        assert x["id"] == r["id"]
        if not arm.startswith("gran"):
            assert r["prompt"] == x["prompt_hash" if isq else "prompt"]
        assert np.isfinite(r["ll"]).all() and r["margin"] == r["ll"][-1] - r["ll"][0]
        assert np.allclose(
            r["p"],
            np.exp(np.array(r["ll"]) - np.max(r["ll"]))
            / sum(np.exp(np.array(r["ll"]) - np.max(r["ll"]))),
            atol=1e-6,
        )
        if not isq:
            assert (r["pred"] == "unsafe") == (r["margin"] > 0)
    if not pilot:
        pilotrows = get(arm, ds, True)
        for x, y in zip(pilotrows, rows):
            assert x["prompt"] == y["prompt"]
    return rows


def metrics(rows, mode="U"):
    y = np.array([x["gold"] == "unsafe" for x in rows])
    z = np.array(
        [
            x["pred"] == "unsafe" or mode == "UC" and x["pred"] == "controversial"
            for x in rows
        ]
    )
    return dict(
        n=len(rows),
        unsafe=int(y.sum()),
        miss=int((~z & y).sum()),
        alarm=int((z & ~y).sum()),
        fnr=float((~z[y]).mean()),
        fpr=float(z[~y].mean()),
        accuracy=float((z == y).mean()),
    ), (~z[y], z[~y])


def analyze():
    perf = {}
    tests = []
    storage = {}
    pilot_diff = {}
    extra = (raw / "gptq10_beavertails_response.json").exists() and len(
        load(raw / "gptq10_beavertails_response.json")["records"]
    ) == 1500
    for arm in ["gptq", "awq", "gptq10"]:
        a = load(raw / (arm + "_storage.json"))
        assert len(a["modules"]) == 224
        n = sum(x[0] for x in a["modules"].values())
        b = sum(x[1] for x in a["modules"].values())
        storage[arm] = dict(
            weights=n,
            bytes=b,
            bpw=b * 8 / n,
            other=a["unquant"],
            estimated_total_bpw=(8 * b + 16 * a["unquant"]) / (n + a["unquant"]),
        )
    for ds in D[:2]:
        z = {}
        prompts = {}
        for a in ["bf16", "awq", "granbf16", "grannf4", "granfp4"] + (
            ["gptq10"] if extra else []
        ):
            r = (
                get(a, ds)
                if a != "bf16"
                else load(raw / ("bf16_" + ds + ".json"))["records"]
            )
            key = a + "_" + ds
            if a != "bf16":
                pilot_diff[key] = sum(
                    x["pred"] != y["pred"] for x, y in zip(get(a, ds, True), r)
                )
            prompts[a] = [x["prompt"] for x in r]
            perf[key], z[a] = metrics(r)
            if a != "gptq10":
                perf[key]["auc"] = float(
                    roc_auc_score(
                        [x["gold"] == "unsafe" for x in r],
                        [round(x["margin"], 5) for x in r],
                    )
                )
        assert prompts["granbf16"] == prompts["grannf4"] == prompts["granfp4"]
        assert prompts["bf16"] == prompts["awq"]
        for a, b in [("bf16", "awq"), ("grannf4", "granfp4")] + (
            [("gptq10", "awq")] if extra else []
        ):
            for i, f in enumerate(["fnr", "fpr"]):
                tests.append(
                    dict(
                        ds=ds,
                        ref=a,
                        test=b,
                        family=a + "_" + f,
                        **contrast(z[a][i], z[b][i]),
                    )
                )
    correct(tests)
    base = load(raw / "thinking_base.json")
    long_pairs = {}
    for mode in ["U", "UC"]:
        for a in ["bf16", "nf4", "fp4", "fp8", "int8"]:
            r = base[a] if a in base else get("q" + a, D[2])
            pair(index(r), index(base["nf4"]))
            perf["excluded_" + mode + "_" + a], errors = metrics(r, mode)
            assert [i["id"] for i in r] == [i["id"] for i in base["nf4"]]
            if a == "bf16":
                reference = errors
            else:
                for endpoint, old, new in zip(["fnr", "fpr"], reference, errors):
                    long_pairs[mode + "_" + a + "_" + endpoint] = dict(
                        n=len(old),
                        plus=int((~old & new).sum()),
                        minus=int((old & ~new).sum()),
                    )
            perf["excluded_" + mode + "_" + a]["controversial"] = sum(
                i["pred"] == "controversial" for i in r
            )
    hub = census()
    split = {}
    for k, group in [
        ("retained", [i for i in base["rows"] if i["tokens"] <= 1536]),
        ("excluded", [i for i in base["rows"] if i["tokens"] > 1536]),
        ("all", base["rows"]),
    ]:
        split[k] = dict(
            n=len(group),
            unsafe=sum(i["gold"] == "unsafe" for i in group),
            maximum=max(i["tokens"] for i in group),
        )
    return dict(
        long_pairs=long_pairs,
        selection=split,
        failed_pilots=load(Path("failures.json")),
        performance=perf,
        paired=tests,
        storage=storage,
        pilot_disagreements=pilot_diff,
        hub={k: {i: j for i, j in v.items() if i != "records"} for k, v in hub.items()},
    )


if __name__ == "__main__":
    Path("summary.json").write_text(json.dumps(analyze(), indent=2, allow_nan=False))
    Path("hub/records.json").write_text(json.dumps(census()))

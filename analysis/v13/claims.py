import csv, json, sys, hashlib, re, io
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
from audit import load, D

root = Path("analysis/v13")
paths = [
    "audit",
    "length",
    "scores",
    "raw",
    "weights",
    "extended",
    "qwen",
    "sensitivity",
    "gguf",
    "summary",
    "details",
    "tiers",
    "power",
]
locations = [
    "IV–VIII, abstract, Tables 6/8/11, S4",
    "IV-C, V-G, Table 9",
    "V follow-up and VI-B",
    "S score sensitivity",
    "II-C and VI-B",
    "V extension",
    "V replication and tiers",
    "VII stack and selection",
    "VII deployment comparison",
    "Abstract and reproducibility appendix",
    "S calibration and margin diagnostics",
    "Table 8 and S6",
    "VI-D, Algorithm 1, S9",
]
reg = []
buf = io.StringIO()
writer = csv.writer(buf)
writer.writerow(
    [
        "table",
        "row_column",
        "old",
        "new",
        "unit",
        "rounding",
        "script",
        "95% interval",
        "verification",
    ]
)


def fmt(x, n=2):
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP))


def walk(x, path, ds="combined"):
    if isinstance(x, (list, dict)):
        if isinstance(x, dict):
            ds = x.get("ds", ds)
        for k, v in x.items() if isinstance(x, dict) else enumerate(x):
            walk(v, path + [k], k if k in D else ds)
    elif type(x) in (int, float):
        reg.append(
            dict(
                experiment=name,
                dataset=ds,
                script=script,
                output=str(f),
                record=path,
                value=x,
                rounding="integer"
                if type(x) == int
                else "full precision, display half up per table",
                location=loc,
            )
        )


for name, loc in zip(paths, locations):
    f = root / (name + ".json")
    if not f.exists():
        raise FileNotFoundError(f)
    script = str(root / (("scores" if name in ["extended", "raw"] else name) + ".py"))
    obj = load(f)
    walk(obj, [])

    def put(table, key, val, unit, n="exact", ci="", old="new"):
        writer.writerow([table, key, old, val, unit, n, script, ci, "recomputed"])

    def rates(table, key, r):
        for label, count in [("reference", r["before"]), ("candidate", r["after"])]:
            put(table, key + " " + label, fmt(100 * count / r["n"]), "%", 2)
        put(
            table,
            key + " change",
            fmt(100 * r["delta"]),
            "pp",
            2,
            " to ".join(fmt(100 * i) for i in r["ci"]),
        )
        for k in ["n", "before", "after", "plus", "minus"]:
            put(table, key + " " + k, r[k], "count")
        for k in ["p", "adjusted"]:
            if k in r:
                put(table, key + " " + k, format(r[k], ".6g"), "probability", "6 sig")

    if name == "audit":
        for r in obj["contrasts"]:
            rates(
                "6 / S3–S6",
                " ".join(r[k] for k in ["guard", "ds", "ref", "test", "endpoint"]),
                r,
            )
        for r in obj["cross"]:
            for k in ["n", "L", "Q", "lower", "higher", "p", "adjusted"]:
                put(
                    "V-E",
                    r["ds"] + " " + r["m"] + " " + r["condition"] + " " + k,
                    r[k],
                    "probability" if k in ["p", "adjusted"] else "count",
                )
        for g, r in obj["thinking"].items():
            for k, v in r["labels"].items():
                put("IV-C", g + " " + k, v, "count")
    if name == "length":
        for r in obj[-2:]:
            put(
                "9",
                r["ds"] + " changed / stable",
                str(r["median_flip"]) + " / " + str(r["median_stable"]),
                "tokens",
                1,
                old="306 / 306" if r["ds"] == D[0] else "458 / 469",
            )
    if name in ["scores", "extended"]:
        for d, r in obj.items():
            for a, v in r.items():
                if not isinstance(v, dict) or "operating" not in v:
                    continue
                for k in ["fnr", "fpr", "accuracy"]:
                    rates(name, d + " " + a + " " + k, v["operating"][k])
                if "auc" in v:
                    put(
                        name,
                        d + " " + a + " AUROC",
                        fmt(v["auc"]["value"], 5),
                        "area",
                        5,
                        v["auc"]["ci"],
                    )
                    for k in ["pr_auc", "ap", "brier"]:
                        put(
                            name,
                            d + " " + a + " " + k,
                            fmt(v[k], 5),
                            "score",
                            5,
                            v[{"pr_auc": "pr_ci"}.get(k, k + "_ci")],
                        )
            for k in ["flip", "stable", "comparison", "thresholds"]:
                if k in r:
                    put(name, d + " " + k, json.dumps(r[k]), "see definitions")
    if name == "weights":
        for m, r in obj.items():
            for k, v in r.items():
                if k.startswith("all/"):
                    for u in ["relative", "near", "zero", "zero_code", "close_code"]:
                        put(name, m + " " + k + " " + u, fmt(v[u] * 100, 4), "%", 4)
    if name in ["sensitivity", "gguf"]:
        for k, rows in obj.items():
            if isinstance(rows, list):
                for i, r in enumerate(rows):
                    if "delta" in r:
                        rates(
                            name,
                            k
                            + " "
                            + str(i)
                            + " "
                            + str({a: b for a, b in r.items() if isinstance(b, str)}),
                            r,
                        )
    if name == "qwen":
        for item in obj["paired_auc"]:
            put(
                "Qwen AUROC",
                item["ds"] + " " + item["mode"] + " FP4 minus NF4",
                fmt(item["value"], 6),
                "area",
                6,
                item["ci"],
            )
            put(
                "Qwen AUROC",
                item["ds"] + " " + item["mode"] + " adjusted p",
                format(item["adjusted"], ".6g"),
                "probability",
                "6 sig",
            )
        for d in D:
            for a in ["bf16", "nf4", "fp4", "fp8", "int8"]:
                for k, v in obj[d][a].items():
                    put(
                        "Q replication",
                        d + " " + a + " " + k,
                        json.dumps(v),
                        "see definitions",
                    )
        for v in obj["tests"]:
            put(
                "Q tiers",
                v["ds"] + " " + v["family"],
                v["change"],
                "mass",
                "exact",
                v["ci"],
            )
    if name == "details":
        for ds, d in obj.items():
            for key, r in d.items():
                if key.startswith("calibrated_vs"):
                    rates("FP4 operating point", ds + " " + key, r)
                elif key.startswith("threshold_"):
                    put(
                        "Threshold stability",
                        ds + " " + key,
                        fmt(r, 4),
                        "log margin",
                        4,
                    )
                elif key.startswith("absolute_"):
                    put(
                        "Changed minus stable",
                        ds + " " + key,
                        fmt(r["delta_median"], 4),
                        "log margin",
                        4,
                        r["ci"],
                    )
    if name == "gguf":
        for mode in ["Q4_0", "IQ4_NL"]:
            put("GGUF payload", mode, fmt(obj[mode]["bpw"], 4), "bits per parameter", 4)
    if name == "summary":
        for k in ["Llama_E1", "Qwen_E3", "replay", "replay_disagreements"]:
            put("Reproduction counts", k, obj[k], "records")
for target, data in [
    (
        Path("analysis/claim_registry.json"),
        json.dumps(reg, ensure_ascii=False, indent=1),
    ),
    (root / "TABLE_UPDATES.csv", buf.getvalue()),
]:
    if "--check" in sys.argv:
        if data.encode() != target.read_bytes():
            raise ValueError("registry/table mismatch " + str(target))
    else:
        target.write_bytes(data.encode())
print(len(reg), "numeric source fields")

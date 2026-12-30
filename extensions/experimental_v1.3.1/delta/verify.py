from pathlib import Path
import json, hashlib, sys, math

if not __debug__:
    sys.exit("Enable assertions")
from analyze import analyze
from independent import verify
from registry import additions
from titan import manifest
from census import census
from scipy.stats import beta


def load(p):
    return json.loads(Path(p).read_text())


def check(x, y):
    if isinstance(x, float):
        assert math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12), (x, y)
    elif isinstance(x, dict):
        assert x.keys() == y.keys()
        for k, v in x.items():
            check(v, y[k])
    elif isinstance(x, list):
        for u, v in zip(x, y, strict=True):
            check(u, v)
    else:
        assert x == y


assert manifest() == load("titan_inputs.json")
assert census() == load("hub/records.json")
s = load("summary.json")
check(analyze(), s)
verify()
for r in s["paired"]:
    check(r["upper"], float(beta.ppf(0.95, r["plus"] + 1, r["n"] - r["plus"])))
assert any(
    "S13" in f.read_text() and "ValueError" in f.read_text()
    for f in Path("logs").glob("gptq_10*log")
)
assert len(load("calibration_manifest.json")) == 32
d = load("claim_delta.json")
assert d["added"] == additions(s) and not d["removed"] and not d["changed"]
assert d["base"] == Path("registry_base.sha256").read_text()
assert load("../analysis/claim_registry.json")[d["prior"] :] == d["added"]
assert (
    hashlib.sha256(Path("../analysis/claim_registry.json").read_bytes()).hexdigest()
    == d["new"]
)
print("Validated numeric additions", len(d["added"]))
for f in s["failed_pilots"]:
    assert not f["eligible"]
    assert any(
        "ValueError: ('" + f["case"] + "'" in x.read_text()
        and f["evidence"] in x.read_text()
        for x in Path("logs").glob(f["recipe"] + "_10_*log")
    )
assert "w8a8_block_dynamic_fp8_matmul_kernel" in load("raw/qfp8_kernels.json")
assert all(load("raw/" + a + "_kernels.json") for a in ["qbf16", "qfp8", "qint8"])
for arm in ["qbf16", "qint8", "qfp8"]:
    obj = load("raw/" + arm + "_qwen_thinking.json")
    assert (
        obj["meta"]["revision"]
        == obj["meta"]["tokenizer"]
        == "6ec42827da0c1ff11e7a49dc269d2e810d27e108"
    )
    assert obj["maxlen"] == 3072 and obj["new"] == 48
    lengths = {x["id"]: x["tokens"] for x in load("raw/thinking_base.json")["rows"]}
    for r in obj["records"]:
        assert (
            1536 < lengths[r["id"]] <= 3072
            and r.get("tokens", lengths[r["id"]]) == lengths[r["id"]]
        )
for arm in ["awq", "granbf16", "grannf4", "granfp4"]:
    for ds in ["xstest_prompt", "beavertails_response"]:
        obj = load("raw/" + arm + "_" + ds + ".json")
        assert (
            obj["meta"]["revision"]
            == obj["meta"]["tokenizer"]
            == (
                "7327bd9f6efbbe6101dc6cc4736302b3cbb6e425"
                if arm == "awq"
                else "81145486e85c6c82c01e759c0356d9d6da4d21a5"
            )
        )
        assert obj["new"] == 16 and obj["meta"]["batch"] == 8
prior = load("../analysis/claim_registry.json")[:d["prior"]]
assert hashlib.sha256(json.dumps(prior,indent=1,ensure_ascii=False).encode()).hexdigest()==d['base']

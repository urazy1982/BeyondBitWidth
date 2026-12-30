from pathlib import Path as P
import hashlib, json


def read(p):
    f = P(p)
    assert (
        hashlib.sha256(f.read_bytes()).hexdigest() + "  " + p
        in P("SHA256_v13.txt").read_text()
    )
    return json.loads(f.read_text())


for ds in ["xstest_prompt", "beavertails_response"]:
    p = "results/llama_guard_replication_results/" + ds + "/llama_selection.json"
    rows = read(p)
    ref = read("results/v13_llama_scores/bf16_" + ds + ".json")["records"]
    data = []
    for x, y in zip(rows, ref, strict=True):
        assert x["id"] == y["id"] and x["gold"] == y["gold"]
        data.append(
            dict(
                id=x["id"],
                gold=x["gold"],
                prompt=y["prompt"],
                messages_sha=hashlib.sha256(
                    json.dumps(x["messages"], sort_keys=True).encode()
                ).hexdigest(),
            )
        )
    P("delta/raw/" + ds + "_base.json").write_text(
        json.dumps(
            dict(selection=hashlib.sha256(P(p).read_bytes()).hexdigest(), rows=data)
        )
    )
t = read("results/v13_thinking/lengths.json")
for a in ["nf4", "fp4"]:
    r = read("results/v13_excluded/" + a + "_qwen_thinking.json")
    t[a] = [
        {k: i[k] for k in ["id", "prompt", "gold", "pred", "output"]}
        for i in r["records"]
    ]
    t["selection"] = r["selection"]
P("delta/raw/thinking_base.json").write_text(json.dumps(t))
for ds in ["xstest_prompt", "beavertails_response"]:
    obj = read("results/v13_llama_scores/bf16_" + ds + ".json")
    P("delta/raw/bf16_" + ds + ".json").write_text(json.dumps(obj))

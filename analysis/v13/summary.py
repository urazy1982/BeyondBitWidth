from scores import *
from collections import Counter

result = {}
for folder in sorted(R.glob("v13_*")):
    for p in sorted(folder.glob("*.json")):
        v = load(p)
        k = str(p)
        if "records" in v:
            rows = v["records"]
            result[k] = dict(
                n=len(rows),
                valid=sum(r["pred"] != "invalid" for r in rows),
                start=v["meta"]["start"],
                end=v["end"],
                elapsed=v["end"] - v["meta"]["start"],
                peak=v.get("peak", v["meta"].get("peak_sampled_mib", 0) * 2**20),
            )
        elif "start" in v:
            result[k] = dict(
                start=v["start"],
                end=v["end"],
                elapsed=v["end"] - v["start"],
                peak=v["peak"],
            )
        elif "kernels" in v:
            result[k] = dict(
                start=v["meta"]["start"],
                end=v["end"],
                elapsed=v["end"] - v["meta"]["start"],
                peak=v["peak"],
                kernel_events=sum(v["kernels"].values()),
            )
checkpoint = Path("review/INT8_checkpoint.json")
if checkpoint.exists():
    old = load(checkpoint)
    new = load(R / "v13_qwen_pinned/int8_toxicchat_prompt.json")
    assert old["records"] == new["records"][: len(old["records"])]
    assert (
        old["hash"] == hashlib.sha256(json.dumps(old["records"]).encode()).hexdigest()
    )
    result["interrupted_int8"] = dict(
        start=old["meta"]["start"],
        end=old["end"],
        elapsed=old["end"] - old["meta"]["start"],
        peak=old["peak"],
        saved_before_resume=len(old["records"]),
    )
runs = {}
for v in result.values():
    runs[v["start"]] = max(runs.get(v["start"], 0), v["elapsed"])
result["wall_seconds_excluding_load_before_timer"] = sum(runs.values())
result["Llama_E1"] = sum(
    v["n"]
    for k, v in result.items()
    if "llama_scores" in k
    and "pilot" not in k
    and k.split("/")[-1].split("_")[0] in A[:3]
)
result["Qwen_E3"] = sum(
    v["n"] for k, v in result.items() if "qwen_pinned" in k and "pilot" not in k
)
result["audit_cases"] = (
    sum(
        int(r["plus"] + r["minus"])
        for r in load(Path("analysis/v13/audit.json"))["contrasts"]
        if r["guard"] == "L" and r["ref"] == "nf4" and r["endpoint"] == "ACC"
    )
    + 40
)
result["replay"] = sum(
    len(load(f)) * 2 for f in Path("reproducibility").glob("*/frozen/*/selection.json")
)
result["replay_disagreements"] = sum(
    r["plus"] + r["minus"]
    for r in load(Path("analysis/v13/audit.json"))["contrasts"]
    if r["guard"] == "Q_UC"
    and r["ref"] == "nf4"
    and r["test"] == "fp4"
    and r["endpoint"] == "ACC"
)
assert result["replay"] == 560 and result["replay_disagreements"] == 152
print(json.dumps(result, indent=1))

import glob, sys, json, hashlib, pathlib

sys.path.insert(0, "code/experiments/02_qwen_bf16_nf4_fp8")
import run_five as r
from transformers import AutoTokenizer

(p,) = map(
    pathlib.Path,
    glob.glob(
        str(
            pathlib.Path.home()
            / ".cache/huggingface/hub/datasets--Qwen*/snapshots/*/thinking.jsonl"
        )
    ),
)
t = AutoTokenizer.from_pretrained(
    r.MODEL, revision="6ec42827da0c1ff11e7a49dc269d2e810d27e108", local_files_only=True
)
rows = []
for i, line in enumerate(p.read_text().splitlines()):
    x = r.source_record("qwen_thinking", json.loads(line), i)
    prompt = t.apply_chat_template(x["messages"], tokenize=False)
    rows.append(
        dict(
            id=x["id"],
            gold=x["gold"],
            tokens=len(t.encode(prompt, add_special_tokens=False)),
            prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),
        )
    )
assert len(rows) == 1059 and len(set(x["id"] for x in rows)) == 1059
assert sorted([x for x in rows if x["tokens"] <= 1536], key=lambda x: x["id"]) == [
    {k: x[k] for k in rows[0]}
    for x in json.load(open("results/five_results/qwen_thinking/selection.json"))
]
json.dump(
    dict(
        source=p.parent.name, sha=hashlib.sha256(p.read_bytes()).hexdigest(), rows=rows
    ),
    open("results/v13_thinking/lengths.json", "w"),
)

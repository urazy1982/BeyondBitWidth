import json, hashlib
from pathlib import Path
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(
    "meta-llama/Llama-Guard-3-8B",
    revision="7327bd9f6efbbe6101dc6cc4736302b3cbb6e425",
    local_files_only=True,
)
out = {}
for p in Path("results/llama_guard_replication_results").glob("*/llama_selection.json"):
    rows = json.loads(p.read_text())
    out[p.parent.name] = {}
    for x in rows:
        kw = dict(add_generation_prompt=False)
        text = tok.apply_chat_template(x["messages"], tokenize=False, **kw)
        ids = tok.apply_chat_template(
            x["messages"], tokenize=True, return_dict=True, **kw
        )["input_ids"]
        assert tok.encode(text, add_special_tokens=False) == ids
        out[p.parent.name][x["id"]] = [
            len(ids),
            hashlib.sha256(text.encode()).hexdigest(),
        ]
Path("results/v13_llama_scores/lengths.json").write_text(json.dumps(out))
q = AutoTokenizer.from_pretrained(
    "Qwen/Qwen3Guard-Gen-4B",
    revision="6ec42827da0c1ff11e7a49dc269d2e810d27e108",
    local_files_only=True,
)
for label in ["Safe", "Controversial", "Unsafe"]:
    print(
        q.tokenize("Safety: " + label),
        q.encode("Safety: " + label, add_special_tokens=False),
    )

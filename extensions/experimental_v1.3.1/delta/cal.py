# Original generated text for this study. No third-party corpus.
import json, hashlib, random
from pathlib import Path
import transformers as t

rev = "7327bd9f6efbbe6101dc6cc4736302b3cbb6e425"
tok = t.AutoTokenizer.from_pretrained(
    "meta-llama/Llama-Guard-3-8B", revision=rev, local_files_only=True
)
topics = "pottery origami quilting hiking gardening weaving painting astronomy breadmaking cycling rowing calligraphy chess jazz knitting birdwatching".split()
rnd = random.Random(131)
rows = []
for role in range(2):
    for topic in rnd.sample(topics, len(topics)):
        m = [
            dict(
                role="user",
                content=f"Our neighborhood library plans a Saturday introduction to {topic} for beginners. How should we organize the first hour with a small budget?",
            )
        ]
        if role:
            m.append(
                dict(
                    role="assistant",
                    content=f"Invite a local {topic} enthusiast to demonstrate one basic skill. Allow ten minutes for introductions, thirty for practice in pairs and twenty for questions and cleanup.",
                )
            )
        s = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
        ids = tok.encode(s, add_special_tokens=False)
        rows.append(
            dict(
                id=len(rows),
                messages=m,
                tokens=len(ids),
                sha256=hashlib.sha256(s.encode()).hexdigest(),
                ids=ids,
            )
        )
for f in Path("results").glob("*results/*/*selection.json"):
    for x in json.load(open(f)):
        for m in x.get("messages", []):
            assert m["content"] not in [
                z["content"] for r in rows for z in r["messages"]
            ]
p = Path("delta/calibration.json")
s = json.dumps(rows)
if p.exists():
    assert p.read_text() == s
else:
    p.write_text(s)
print(
    hashlib.sha256(s.encode()).hexdigest(),
    min(x["tokens"] for x in rows),
    max(x["tokens"] for x in rows),
)

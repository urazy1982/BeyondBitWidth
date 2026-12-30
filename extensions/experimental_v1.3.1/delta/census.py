from pathlib import Path
import json, hashlib, re, collections


def census():
    result = {}
    for family, owner in [("Qwen3Guard", "Qwen"), ("Llama-Guard-3", "meta-llama")]:
        p = Path("hub") / family
        meta = json.loads(p.with_suffix(".meta").read_text())
        data = p.with_suffix(".raw").read_bytes()
        assert (
            hashlib.sha256(data).hexdigest() == meta["sha256"]
            and not meta["pagination"]
        )
        allrows = json.loads(data)
        rows = []
        for x in allrows:
            if x["private"] or x["author"] == owner:
                continue
            signals = [
                w
                for w in [
                    "gguf",
                    "gptq",
                    "awq",
                    "bnb",
                    "bitsandbytes",
                    "nf4",
                    "fp4",
                    "int4",
                    "int8",
                    "fp8",
                    "mlx",
                ]
                if w in (x["id"] + " " + " ".join(x["tags"])).lower()
            ]
            rows.append(
                dict(
                    id=x["id"],
                    tags=x["tags"],
                    downloads=x.get("downloads"),
                    signals=signals,
                )
            )
        assert len(rows) == len(set(x["id"] for x in rows))
        result[family] = dict(
            total=len(allrows),
            included=len(rows),
            signals=dict(collections.Counter(w for x in rows for w in x["signals"])),
            records=rows,
        )
    return result


if __name__ == "__main__":
    for k, v in census().items():
        print(k, v["included"], v["signals"])

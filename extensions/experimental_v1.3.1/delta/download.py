from pathlib import Path
import json, subprocess, hashlib

m = json.load(open("delta/hub/granite-guardian-3.1-2b.json"))
d = Path("../granite131")
d.mkdir(exist_ok=True)
for row in m["siblings"]:
    f = row["rfilename"]
    if not f.endswith((".json", ".txt", ".safetensors")):
        continue
    url = f"https://huggingface.co/{m['id']}/resolve/{m['sha']}/{f}"
    print(f, flush=True)
    subprocess.run(
        ["curl", "-fsSL", "--retry", "2", "--max-time", "900", "-o", d / f, url],
        check=True,
    )
    print(hashlib.file_digest(open(d / f, "rb"), "sha256").hexdigest(), flush=True)

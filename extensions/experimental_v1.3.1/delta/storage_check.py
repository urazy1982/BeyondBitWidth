"""Private pre-export check using only headers and hashes. Paths relative to research clone."""

import json, hashlib, sys, struct
from collections import Counter
from pathlib import Path

for arm in sys.argv[1:]:
    stats = json.loads(Path("delta/raw/" + arm + "_storage.json").read_text())
    alphas = Counter()
    for n, (count, size, digest) in stats["modules"].items():
        p = Path("../packed131", arm, n + ".safetensors")
        assert (
            p.stat().st_size == size
            and hashlib.file_digest(p.open("rb"), "sha256").hexdigest() == digest
        )
        with p.open("rb") as f:
            h = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        alphas[h["__metadata__"]["alpha"]] += 1
        assert h["q"]["shape"][0] * h["q"]["shape"][1] * 2 == count
        assert (
            h["q"]["dtype"] == "U8"
            and h["s"]["dtype"] == "F16"
            and h["z"]["dtype"] == "U8"
        )
        assert h["s"]["shape"][1] * 128 == 2 * h["q"]["shape"][1]
        assert h["s"]["shape"] == h["z"]["shape"]
        assert h["a"]["shape"] == ([1] if arm != "awq" else [2 * h["q"]["shape"][1]])
    assert len(stats["modules"]) == 224
    print(arm, alphas)

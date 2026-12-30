from pathlib import Path as P
import json, hashlib

root = P("results/five_results")
files = P("ANALYSIS_PLAN_v1.3.md").read_text()
n = 0
for f in sorted(root.glob("*/selection.json")):
    m = json.loads((f.parent / "manifest.json").read_text())
    rows = json.loads(f.read_text())
    assert hashlib.sha256(f.read_bytes()).hexdigest() + "  " + str(f) in files
    assert (
        hashlib.sha256(
            json.dumps(
                rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode()
        ).hexdigest()
        == m["selection_sha256"]
    )
    assert len(rows) == len(set(r["id"] for r in rows)) == m["n"]
    print(f.parent.name, len(rows), m["selection_sha256"])
    n += len(rows)
assert n == 9224

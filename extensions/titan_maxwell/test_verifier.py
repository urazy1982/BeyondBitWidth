"""Exercise the full CPU verifier against disposable copies of the evidence."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

def check(label, expected=True):
    result = subprocess.run([sys.executable, "-B", "verify.py", "full"],
                            cwd=root, capture_output=True, text=True)
    if expected:
        passed = result.returncode == 0 and "full verified" in result.stdout
    else:
        passed = result.returncode != 0 and "AssertionError" in result.stderr
    if not passed:
        raise RuntimeError(label + "\n" + result.stderr)
    print("PASS", label)

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    for name in ("source", "full", "pilot"):
        shutil.copytree(name, root / name)
    for name in ("verify.py", "stats.py", "inputs.json", "full.json.stats"):
        shutil.copy(name, root)
    path = root / "full.json.stats"
    original = path.read_bytes()
    data = json.loads(original)
    task = data["beavertails_response"]
    for key in ("changed", "new_unsafe"):
        task["fp4"][key].reverse()
    path.write_text(json.dumps(data))
    check("permuted identifiers accepted")
    for field, change in (
        ("changed", lambda x: x.pop()),
        ("new_unsafe", lambda x: x.append(x[0])),
        ("changed", lambda x: x.__setitem__(0, "altered")),
        ("new_safe", lambda x: x.append("extra")),
        ("p", list.reverse), ("holm", list.reverse), ("ci_fnr", list.reverse),
    ):
        data = json.loads(original)["beavertails_response"]
        section = "fp4" if field in data["fp4"] else "titan"
        change(data[section][field])
        report = json.loads(original)
        report["beavertails_response"] = data
        path.write_text(json.dumps(report))
        check("rejected mutation " + field, False)
    path.write_bytes(original)
    record = next((root / "full/nf4").glob("*.jsonl"))
    raw = record.read_bytes()
    record.unlink()
    check("rejected missing record", False)
    record.write_bytes(raw)
    extra = record.with_name("duplicate.jsonl")
    extra.write_bytes(raw)
    check("rejected duplicate record", False)
    extra.unlink()
    row = json.loads(raw)
    row["output"] += "!"
    record.write_text(json.dumps(row))
    check("rejected altered output", False)

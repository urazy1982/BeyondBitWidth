import json, hashlib
from pathlib import Path


def additions(data):
    out = []

    def visit(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                visit(v, path + [k])
        elif isinstance(x, list):
            for k, v in enumerate(x):
                visit(v, path + [k])
        elif isinstance(x, (float, int)):
            out.append(
                dict(
                    experiment="1.3.1",
                    dataset=str(path[1]),
                    script="delta/analyze.py",
                    output="delta/summary.json",
                    record=path,
                    value=x,
                    rounding="raw",
                    location="Experimental addendum " + path[0],
                )
            )

    visit(data, [])
    return out


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


if __name__ == "__main__":
    base = Path("../analysis/claim_registry.json")
    orig = Path("registry_base.sha256")
    if not orig.exists():
        orig.write_text(sha(base))
    rows = json.loads(base.read_text())
    prev = [x for x in rows if x["experiment"] != "1.3.1"]
    extra = additions(json.loads(Path("summary.json").read_text()))
    base.write_text(json.dumps(prev + extra, indent=1, ensure_ascii=False))
    Path("claim_delta.json").write_text(
        json.dumps(
            dict(
                base=orig.read_text(),
                prior=len(prev),
                removed=[],
                changed=[],
                added=extra,
                new=sha(base),
            ),
            indent=1,
        )
    )

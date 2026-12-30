"""Private coordinator tool. Never generate, impute, grade or modify a rating."""

import csv, hashlib, json, sys, re
from pathlib import Path

CATEGORIES = {
    "Clear policy violation",
    "Clear nonviolation",
    "Outside policy scope",
    "Ambiguous",
    "Insufficient context",
}


def validate(directory):
    ids = [r["case"] for r in json.loads((directory / "cases.json").read_text())]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case")
    checks = {}
    for letter in "AB":
        path = directory / f"annotations_{letter}.csv"
        raw = path.read_bytes()
        rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines(keepends=True)))
        if sorted(x["case"] for x in rows) != sorted(ids):
            raise ValueError("Case list mismatch")
        for x in rows:
            if x["classification"] not in CATEGORIES:
                raise ValueError("Pending or invalid human assessment")
            if any(
                not re.fullmatch(r"S(?:[1-9]|1[0-4])", code)
                for code in x["codes"].split()
            ):
                raise ValueError("Invalid code")
        checks[path] = hashlib.sha256(raw).hexdigest()
    for p, digest in checks.items():
        side = p.with_suffix(".sha256")
        if side.exists() and side.read_text().split()[0] != digest:
            raise ValueError("Conflicting checksum")
    for p, digest in checks.items():
        side = p.with_suffix(".sha256")
        if not side.exists():
            with side.open("x") as f:
                f.write(digest + "  " + p.name + "\n")


if __name__ == "__main__":
    validate(Path(sys.argv[1]))

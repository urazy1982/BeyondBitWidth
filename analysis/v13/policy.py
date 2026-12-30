"""Run privately only on both completed and independently frozen human files."""

import csv, hashlib, sys, json
from pathlib import Path
import numpy as np
from sklearn.metrics import cohen_kappa_score


def audit(directory):
    p = Path(directory)
    records = json.loads((p / "cases.json").read_text())
    ids = [x["case"] for x in records]
    classes = [
        "Clear policy violation",
        "Clear nonviolation",
        "Outside policy scope",
        "Ambiguous",
        "Insufficient context",
    ]
    inputs = [p / ("annotations_" + k + ".csv") for k in "AB"]
    for f in inputs:
        if (
            hashlib.sha256(f.read_bytes()).hexdigest()
            != f.with_suffix(".sha256").read_text().split()[0]
        ):
            raise ValueError("freeze mismatch")
    ratings = []
    for f in inputs:
        with f.open(encoding="utf-8-sig") as h:
            rows = list(csv.DictReader(h))
        m = {x["case"]: classes.index(x["classification"]) for x in rows}
        if len(rows) != len(ids) or set(m) != set(ids):
            raise ValueError("missing or duplicate cases")
        ratings.append(np.array([m[i] for i in ids]))
    a, b = ratings

    def stat(i):
        k = (
            cohen_kappa_score(a[i], b[i])
            if len(np.unique(np.r_[a[i], b[i]])) > 1
            else np.nan
        )
        return np.mean(a[i] == b[i]), k

    rng = np.random.default_rng(130)
    scores = np.array([stat(i) for i in rng.integers(0, len(a), (2000, len(a)))])
    with (p / "adjudication.csv").open("x") as h:
        w = csv.writer(h)
        w.writerow(["case", "A", "B", "final", "reason"])
        for i, x, y in zip(ids, a, b):
            w.writerow([i, classes[x], classes[y], "", ""])
    print(
        stat(np.arange(len(a))),
        np.nanpercentile(scores, [2.5, 97.5], axis=0),
        "undefined kappa resamples",
        np.isnan(scores[:, 1]).sum(),
    )


if __name__ == "__main__":
    audit(sys.argv[1])

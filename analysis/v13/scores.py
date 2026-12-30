from audit import *
from sklearn.metrics import (
    precision_recall_curve,
    roc_curve,
    average_precision_score,
    roc_auc_score,
    auc,
)
from sklearn.model_selection import StratifiedKFold
from scipy.special import softmax
import hashlib
import sys


def threshold(s, target):
    v, n = np.unique(s, return_counts=True)
    t = np.r_[np.nextafter(v[-1], np.inf), v[::-1]]
    return float(t[np.argmin(abs(np.r_[0, n[::-1].cumsum()] - target))])


def folds(y, s, a):
    z = np.zeros_like(y)
    ts = []
    for train, test in StratifiedKFold(5, shuffle=True, random_state=130).split(s, y):
        safe = train[~y[train]]
        t = threshold(s[safe], a[safe].sum())
        z[test] = s[test] >= t
        ts.append(t)
    return z, ts


def placements(y, s):
    d = s[y, None] - s[~y]
    h = (d > 0) + 0.5 * (d == 0)
    return h.mean(1), h.mean(0)


def delong(y, s, ref=None):
    p, n = placements(y, s)
    if ref is not None:
        u, v = placements(y, ref)
        p -= u
        n -= v
    se = math.sqrt(p.var(ddof=1) / len(p) + n.var(ddof=1) / len(n))
    est = p.mean()
    return dict(
        value=est,
        se=se,
        ci=[est - 1.95996398454 * se, est + 1.95996398454 * se],
        p=float(2 * norm.sf(abs(est / se))) if se and ref is not None else None,
    )


def bootstrap(y, n=2000):
    rng = np.random.default_rng(130)
    return np.hstack(
        [rng.choice(np.where(mask)[0], (n, mask.sum())) for mask in (y, ~y)]
    )


def ci(v):
    return np.percentile(v, [2.5, 97.5]).tolist()


def read(ds, a, q=False, pilot=False):
    path = (
        R
        / ("v13_qwen_pinned" if q else "v13_llama_scores")
        / (a + "_" + ds + ("_pilot" if pilot else "") + ".json")
    )
    obj = load(path)
    rows = obj["records"]
    assert hashlib.sha256(json.dumps(rows).encode()).hexdigest() == obj["hash"]
    orig = (
        load((Q if q else L) / ds / (a + ".json"))["records"]
        if q or a in A[:3]
        else None
    )
    base = load(
        (Q if q else L) / ds / ("selection.json" if q else "llama_selection.json")
    )
    if pilot:
        base = base[:4]
    pair(index(base), index(rows))
    assert [x["id"] for x in rows] == [x["id"] for x in base]
    ll = np.array([r["ll"] for r in rows])
    assert np.allclose(softmax(ll, axis=1), [r["p"] for r in rows])
    hist = index(orig) if orig else {}
    return rows, dict(
        n=len(rows),
        invalid=sum(r["pred"] == "invalid" for r in rows),
        text=sum(r["output"] == hist[r["id"]]["output"] for r in rows)
        if hist
        else None,
        verdict=sum(r["pred"] == hist[r["id"]]["prediction"] for r in rows)
        if hist
        else None,
        disagree=sum(
            r["pred"] != obj["meta"]["labels"][j].lower().strip()
            for r, j in zip(rows, ll.argmax(1))
        ),
        peak=obj["peak"],
        elapsed=obj["end"] - obj["meta"]["start"],
    )


def report(ds, arms):
    res = {}
    scores = {}
    blocks = {}
    for a in arms:
        rows, v = read(ds, a)
        y = np.array([r["gold"] == "unsafe" for r in rows])
        if not scores:
            ix = bootstrap(y)
            prompts = [r["prompt"] for r in rows]
        assert prompts == [r["prompt"] for r in rows] and not v["invalid"]
        s = scores[a] = np.array([r["margin"] for r in rows])
        if "raw" not in sys.argv:
            s = scores[a] = s.round(5)
        b = blocks[a] = np.array([r["pred"] == "unsafe" for r in rows])
        prec, rec, _ = precision_recall_curve(y, s)
        prob = np.array([r["p"][-1] for r in rows])
        assert np.isclose(roc_auc_score(y, s), delong(y, s)["value"])
        v.update(
            auc=delong(y, s),
            pr_auc=auc(rec, prec),
            ap=average_precision_score(y, s),
            brier=np.mean((prob - y) ** 2),
            margin=np.percentile(s, [5, 25, 50, 75, 95]).tolist(),
            ties=int((s == 0).sum()),
        )
        # Group bootstrap samples by unique score to avoid arbitrary tie ordering.
        _, inv = np.unique(-s, return_inverse=True)
        ap = []
        pr = []
        for j in ix:
            pos = np.bincount(inv[j[y[j]]], minlength=inv.max() + 1)
            tot = np.bincount(inv[j], minlength=len(pos))
            p = pos.cumsum()[tot > 0] / tot.cumsum()[tot > 0]
            dr = pos[tot > 0] / pos.sum()
            ap.append(p @ dr)
            pr.append((p + np.r_[1, p[:-1]]) @ dr / 2)
        v.update(ap_ci=ci(ap), pr_ci=ci(pr), brier_ci=ci(((prob - y) ** 2)[ix].mean(1)))
        res[a] = v
    a, b = arms[-2:]
    if a == "nf4":
        blocks["calibrated"], res["thresholds"] = folds(y, scores[b], blocks[a])
    for key, z in blocks.items():
        res.setdefault(key, {})["operating"] = dict(
            fnr=contrast(~blocks[a][y], ~z[y]),
            fpr=contrast(blocks[a][~y], z[~y]),
            accuracy=contrast(blocks[a] == y, z == y),
            fnr_ci=ci((~z[ix[:, : y.sum()]]).mean(1)),
            fpr_ci=ci(z[ix[:, y.sum() :]].mean(1)),
        )
    delta = scores[b] - scores[a]
    flip = blocks[a] != blocks[b]
    res["comparison"] = dict(
        auc=delong(y, scores[b], scores[a]),
        mean=delta.mean(),
        mean_ci=ci(delta[ix].mean(1)),
        positive=int((delta > 0).sum()),
        negative=int((delta < 0).sum()),
        p=exact(int((delta > 0).sum()), int((delta < 0).sum())),
    )
    for key, j in [("flip", flip), ("stable", ~flip)]:
        if j.any():
            res[key] = dict(
                n=int(j.sum()),
                abs_base=np.median(abs(scores[a][j])),
                abs_change=np.median(abs(delta[j])),
            )
    return res


if __name__ == "__main__":
    import sys

    arms = A[3:] if "extended" in sys.argv else A[:3]
    out = [report(d, arms) for d in D[:2]]
    for f in ("auc", "shift"):
        for x, p in zip(
            out,
            holm(
                [
                    x["comparison"]["auc" if f == "auc" else "p"]["p"]
                    if f == "auc"
                    else x["comparison"]["p"]
                    for x in out
                ]
            ),
        ):
            x["comparison"][f + "_holm"] = p
    if "extended" in sys.argv:
        for endpoint in ["fnr", "fpr", "accuracy"]:
            cells = [r["int8"]["operating"][endpoint] for r in out]
            for cell, p in zip(cells, holm([c["p"] for c in cells])):
                cell["adjusted"] = p
    print(json.dumps(dict(zip(D, out)), indent=1, allow_nan=False))

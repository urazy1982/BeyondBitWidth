from scores import *
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from scipy.stats import mannwhitneyu
from scipy.optimize import minimize_scalar


def test():
    for c, b, n in [
        (8, 0, 200),
        (32, 1, 750),
        (10, 2, 450),
        (0, 0, 30),
        (0, 8, 200),
        (1, 1, 30),
        (30, 0, 30),
    ]:
        assert exact(c, b) == mcnemar([[1, c], [b, 1]], exact=True).pvalue
        assert np.isclose(
            cp(c, n), proportion_confint(c, n, alpha=0.1, method="beta")[1]
        )
        # independent constrained multinomial likelihood maximization
        for x in tango(c, b, n):
            if abs(x) == 1:
                continue

            def loss(s):
                return -(
                    c * np.log((s + x) / 2)
                    + b * np.log((s - x) / 2)
                    + (n - c - b) * np.log(1 - s)
                )

            s = minimize_scalar(
                loss, bounds=(abs(x), 1), method="bounded", options={"xatol": 1e-13}
            ).x
            assert (
                abs((c - b - n * x) ** 2 / n - norm.ppf(0.975) ** 2 * (s - x * x))
                < 1e-6
            )
    assert np.isclose(
        tango(8, 0, 200)[1], proportion_confint(8, 200, method="wilson")[1]
    )
    assert (
        np.isclose(tango(0, 0, 250)[1], proportion_confint(0, 250, method="wilson")[1])
        and tango(0, 0, 250)[0] < 0
    )
    assert cp(0, 299) < 0.01 < cp(0, 298)
    p = [0.2, 0.2, 0.01, 1.0, 0.04]
    assert np.allclose(holm(p), multipletests(p, method="holm")[1])
    assert threshold(np.array([1, 2, 2, 3]), 2) == 3
    assert exact(10, 0) == 2**-9
    for f in [lambda: index([{"id": 1}] * 2), lambda: pair({"x": {}}, {})]:
        try:
            f()
        except ValueError:
            pass
        else:
            raise AssertionError
    y = np.arange(20) % 2 == 0
    ix = bootstrap(y, 100)
    assert np.all(y[ix].sum(1) == 10) and np.array_equal(ix, bootstrap(y, 100))
    s = np.arange(20) % 4
    assert np.isclose(delong(y, s)["value"], roc_auc_score(y, s))
    assert np.isclose(delong(y, s, s)["value"], 0)
    assert not accept(
        0, 5, 0, 5, max_miss=0.01, max_alarm=0.01, repeated=True, complete=True
    )
    assert accept(
        0, 500, 0, 500, max_miss=0.01, max_alarm=0.01, repeated=True, complete=True
    )
    x = main()
    for family, items in load(Path("analysis/output/stats.json"))["holm"].items():
        p = []
        for h in items:
            a, b = h["pair"].split("->")
            (r,) = [
                r
                for r in x["contrasts"]
                if r["guard"] == ("L" if h["fam"] == "llama" else "Q_UC")
                and r["ref"] == a
                and r["test"] == b
                and r["ds"] == h["ds"]
                and r["endpoint"] == ("ACC" if h["test"] == "p_acc" else "FNR")
            ]
            assert abs(r["p"] - h["p"]) < 1e-12
            p.append(r["p"])
        assert np.allclose(holm(p), [h["holm"] for h in items], rtol=1e-10, atol=1e-15)
    print(
        "Paired statistics, independent profile fit, Holm, bootstrap, ROC, pairing and decision checks passed"
    )


if __name__ == "__main__":
    test()
# Additional edge checks address a missing class or a malformed tolerance.
if __name__ == "__main__":
    for args in [(0, 0), (3, 2), (-1, 4)]:
        try:
            cp(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(args)
    assert not accept(
        0, 1000, 0, 1000, max_miss=0.03, max_alarm=0.03, repeated=False, complete=True
    )
    assert not accept(
        0, 1000, 0, 1000, max_miss=0.03, max_alarm=0.03, repeated=True, complete=False
    )
    assert threshold(np.array([1, 1, 1, 1]), 0) > 1

"""Independent integer grid check of historical exact McNemar design calculations."""

from audit import *
from scipy.stats import binom


def minimum(share, psi, limit):
    # Find largest null lower-tail count giving two-sided exact p <= .05.
    # For all sample sizes, a neglected discordance count above cap has
    # probability no larger than the upper tail for the largest sample.
    cap = min(limit, int(binom.isf(1e-13, limit, psi)))
    d = np.arange(cap + 1)
    k = binom.ppf(0.025, d, 0.5).astype(int)
    k -= binom.cdf(k, d, 0.5) > 0.025
    cond = binom.cdf(k, d, share) + binom.sf(d - k - 1, d, share)
    n = np.arange(1, limit + 1)
    power = (binom.pmf(d, n[:, None], psi) * cond).sum(1)
    i = np.flatnonzero(power >= 0.8)[0]
    assert np.max(power[:i]) + binom.sf(cap, limit, psi) < 0.8
    return dict(minimum=int(i + 1), previous=power[i - 1], power=power[i])


refs = load(Path("analysis/output/power.json"))
out = []
for a, grid in refs.items():
    for delta, n in grid.items():
        x = minimum(float(a), float(delta) / 100 / (2 * float(a) - 1), n + 4)
        assert n == 2 * math.ceil(x["minimum"] / 2)
        out.append(dict(share=float(a), delta_pp=float(delta), historical=n, **x))
r = next(
    t
    for t in load(Path("analysis/v13/audit.json"))["contrasts"]
    if t["guard"] == "Q_UC"
    and t["ds"] == D[1]
    and t["ref"] == "nf4"
    and t["test"] == "fp4"
    and t["endpoint"] == "FNR"
)
disc = r["plus"] + r["minus"]
example = minimum(r["plus"] / disc, disc / r["n"], 5500)
print(
    json.dumps(
        dict(
            grid=out,
            beavertails_plug_in=example,
            zero_event=[
                dict(
                    tolerance=t,
                    single=math.ceil(math.log(0.05) / math.log1p(-t)),
                    two_gate=math.ceil(math.log(0.025) / math.log1p(-t)),
                )
                for t in [0.01, 0.05]
            ],
        ),
        indent=1,
    )
)

import math
from scipy.stats import norm
from scipy.optimize import brentq
def tango(c, b, n):
    # positive discordance c, negative b. Profile total discordance under fixed difference.
    if b + c == 0:
        z2 = norm.ppf(0.975) ** 2
        return [-z2 / (n + z2), z2 / (n + z2)]
    d = (c - b) / n

    def f(x):
        u = (b + c) / n + x * d
        s = (u + math.sqrt(max(0, u * u - 4 * (x * d - (1 - (b + c) / n) * x * x)))) / 2
        return n * (d - x) ** 2 - norm.ppf(0.975) ** 2 * (s - x * x)

    return [brentq(f, -1, d) if d > -1 else -1, brentq(f, d, 1) if d < 1 else 1]



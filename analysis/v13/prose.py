"""Check handoff prose against original data fields. No reviewer quotations are distributed."""

from audit import *
import sys, hashlib
from decimal import Decimal, ROUND_HALF_UP

folder = Path(sys.argv[1])
base = Path("analysis/v13")


def read(n):
    return load(base / (n + ".json"))


a = read("audit")
s = read("scores")
e = read("extended")
w = read("weights")
sm = read("summary")


def cell(d, endpoint="FNR", guard="L"):
    (r,) = [
        x
        for x in a["contrasts"]
        if (x["guard"], x["ds"], x["ref"], x["test"], x["endpoint"])
        == (guard, d, "nf4", "fp4", endpoint)
    ]
    return r


x, b = D[:2]
u, v = cell(x), cell(b)
ac, bc = cell(x, "ACC"), cell(b, "ACC")
notes = []


def check(file, line, values):
    text = (folder / (file + ".md")).read_text().splitlines()[line]
    nums = re.findall(r"(?<![\w.])[−-]?\d+(?:,\d{3})*(?:\.\d+)?(?!\w)", text)
    if len(nums) != len(values):
        raise ValueError((file, line, nums, values))
    for token, value in zip(nums, values):
        if value is None:
            continue
        z = Decimal(token.replace(",", "").replace("−", "-"))
        if z != Decimal(str(value)).quantize(
            Decimal(1).scaleb(z.as_tuple().exponent), rounding=ROUND_HALF_UP
        ):
            raise ValueError((file, line, token, value))
        notes.append(dict(file=file, line=line + 1, token=token, derived=value))


def pp(r):
    return [r["delta"] * 100, *[c * 100 for c in r["ci"]]]


main = "MAIN_MANUSCRIPT_REPLACEMENTS"
check(main, 5, [None, u["plus"], u["n"], pp(u)[0], v["plus"], v["n"], pp(v)[0]])
tr = a["thinking"]


def counts(group):
    return [tr[group]["labels"][k] for k in ["unsafe", "safe"]]


check(
    main,
    17,
    [
        *counts("all"),
        tr["in"]["n"],
        load(Q / "qwen_thinking/manifest.json")["max_input_tokens"],
        *counts("in"),
        tr["out"]["n"],
        *counts("out"),
    ],
)
check(main, 20, [sm["replay"], sm["replay_disagreements"]])
check(
    main,
    26,
    [
        u["before"],
        u["after"],
        v["before"],
        v["after"],
        pp(u)[0],
        None,
        *pp(u)[1:],
        *pp(v),
        -pp(ac)[0],
        -pp(bc)[0],
        ac["adjusted"],
        bc["adjusted"],
    ],
)
xx, xy, bx, by = [i for i in a["cross"] if i["condition"] == "allUnsafe"]
check(
    main, 29, [xx["L"], xx["Q"], xy["Q"], bx["L"], bx["Q"], by["Q"], xx["p"], xy["p"]]
)
check(main, 32, [a["hazard"][x]["codes"]["S2"]])
q = pp(cell(b, "FNR", "Q_UC"))
check(main, 35, [q[0], None, *q[1:], s[b]["bf16"]["operating"]["fnr"]["after"], v["n"]])
check(main, 38, [v["plus"]])
sc = "LLAMA_SCORE_FINDINGS"
seq = load(R / "v13_llama_scores/bf16_xstest_prompt.json")["meta"]["seq"]
check(sc, 2, [sm["Llama_E1"], *seq[0], seq[1][1]])
check(
    sc,
    4,
    [s[d]["comparison"]["mean"] for d in [x, b]]
    + [
        s[d][g][k]
        for k in ["abs_base", "abs_change"]
        for d in [x, b]
        for g in ["flip", "stable"]
    ],
)


def auc(d):
    c = s[d]["comparison"]
    return [c["auc"]["value"], *c["auc"]["ci"], c["auc_holm"]]


check(
    sc,
    6,
    [s[x][k]["auc"]["value"] for k in ("nf4", "fp4")]
    + [auc(x)[0], None, *auc(x)[1:], *auc(b)],
)


def after(d, k, arms):
    return [s[d][arm]["operating"][k]["after"] for arm in arms.split()]


check(
    sc,
    8,
    after(x, "fnr", "calibrated fp4 nf4")
    + after(b, "fnr", "fp4 calibrated")
    + after(b, "fpr", "fp4 calibrated")
    + after(b, "fnr", "nf4")
    + after(b, "fpr", "nf4"),
)
check(
    "FP8_FINDINGS",
    6,
    [e[d]["int8"]["operating"]["fnr"][k] for d in [x, b] for k in ["plus", "minus"]]
    + [e[b]["int8"]["operating"]["accuracy"]["adjusted"]],
)
for start, m in [(6, "Qwen"), (20, "meta-llama")]:
    r = w[m]

    def both(g, k, scale=1):
        return [r[g + "/" + arm][k] * scale for arm in ["nf4", "fp4"]]

    f = "ACTUAL_WEIGHT_FINDINGS"
    check(
        f,
        start,
        both("all", "relative")
        + both("all", "near", 100)
        + both("all", "zero", 100)
        + [r["relative_larger"], r["all/nf4"]["matrices"], r["near_larger"]],
    )
    check(f, start + 2, [None, None] + both("all", "close_code", 100))
    for j, g in enumerate(["self_attn", "mlp", "depth0", "depth1", "depth2"]):
        check(f, start + 4 + 2 * j, both(g, "relative"))
for line in (folder / "REVIEWER_RESPONSE_EVIDENCE.md").read_text().splitlines():
    if line.startswith("Lead with XSTest"):
        assert f"{u['plus']}/{u['minus']} and {v['plus']}/{v['minus']}" in line
        assert f"{s[b]['bf16']['operating']['fnr']['after']}/{v['n']}" in line
print(len(notes), "checked handoff measurements")
if "--export" in sys.argv:
    (folder / "NUMERIC_LINKS.json").write_text(json.dumps(notes, indent=1))

from scores import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from pathlib import Path
import csv, sys

dest = Path(sys.argv[1])
dest.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
    }
)
colors = ["#586579", "#006c75", "#b04425"]


def save(fig, name):
    fig.tight_layout(pad=1.4)
    for fmt in ["pdf", "png"]:
        fig.savefig(dest / (name + "." + fmt), dpi=450, bbox_inches="tight")
    plt.close(fig)


fig, ax = plt.subplots(2, 3, figsize=(10, 5.7))
for j, ds in enumerate(D[:2]):
    for a, c in zip(A, colors):
        rows, _ = read(ds, a)
        y = np.array([r["gold"] == "unsafe" for r in rows])
        s = np.array([r["margin"] for r in rows]).round(5)
        f, t, _ = roc_curve(y, s)
        p, r, _ = precision_recall_curve(y, s)
        ax[j, 0].step(f, t, where="post", color=c, label=a.upper(), lw=1.3)
        ax[j, 1].plot(r, p, color=c, lw=1.3)
        ax[j, 2].plot(np.sort(s), np.arange(1, len(s) + 1) / len(s), color=c, lw=1.3)
    for k, (x, u) in enumerate(
        [
            ("False-positive rate", "True-positive rate"),
            ("Recall", "Precision"),
            ("Unsafe − safe log likelihood", "Cumulative proportion"),
        ]
    ):
        ax[j, k].set(xlabel=x, ylabel=u, ylim=(-0.02, 1.03))
    ax[j, 0].legend(frameon=False, loc="lower right")
    ax[j, 0].set_title(["XSTest", "BeaverTails"][j], loc="left", weight="bold")
    ax[j, 2].axvline(0, ls=":", color=".4")
save(fig, "scores")
fig, ax = plt.subplots(2, 3, figsize=(10, 5.4))
for j, path in enumerate(sorted((R / "v13_actual_weights").glob("*.csv"))):
    rows = list(csv.DictReader(path.open()))
    for a, c in zip(A[1:3], colors[1:]):
        rec = [x for x in rows if x["arm"] == a]
        depth = np.array([int(x["name"].split(".")[2]) for x in rec])
        for k, (key, label) in enumerate(
            [
                ("relative", "Relative RMSE"),
                ("near", "Near-zero fraction"),
                ("p95", "95th percentile absolute error"),
            ]
        ):
            vals = np.array(
                [float(x[key]) / (int(x["n"]) if key == "near" else 1) for x in rec]
            )
            ax[j, k].scatter(depth, vals, s=5, alpha=0.35, color=c, linewidths=0)
            ix = np.unique(depth)
            ax[j, k].plot(
                ix,
                [np.median(vals[depth == i]) for i in ix],
                color=c,
                label=a.upper(),
                lw=1.4,
            )
            ax[j, k].set(xlabel="Layer index", ylabel=label)
    ax[j, 0].set_title(
        "Qwen3Guard" if j == 0 else "Llama Guard", loc="left", weight="bold"
    )
    ax[j, 2].legend(frameon=False)
save(fig, "weights")

# Only within-task contrasts. Never pool the unequal task selections.
tab = load(Path("analysis/v13/scores.json"))
fig, ax = plt.subplots(2, 2, figsize=(8.2, 4.7), sharey=True)
for j, d in enumerate(D[:2]):
    for col, k in enumerate(["fnr", "fpr"]):
        pane = ax[j, col]
        for pos, (arm, color) in enumerate(
            zip(("nf4", "fp4", "calibrated"), ("#006c75", "#b04425", "#584693"))
        ):
            result = tab[d][arm]["operating"]
            n = result[k]["n"]
            count = result[k]["after"]
            lo, hi = result[k + "_ci"]
            pane.plot([lo, hi], [2 - pos] * 2, c=color, lw=1.4)
            pane.plot(count / n, 2 - pos, "o", c=color, ms=6)
            pane.annotate(
                str(count) + " / " + str(n),
                (hi, 2 - pos),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                size=8,
            )
        pane.grid(False, axis="y")
        pane.set_yticks([0, 1, 2], ["FP4 recalibrated", "FP4 greedy", "NF4 greedy"])
        pane.set_ylim(-0.6, 2.6)
        pane.set_xlim(
            0,
            max(
                tab[d][arm]["operating"][k + "_ci"][1]
                for arm in ("nf4", "fp4", "calibrated")
            )
            * 1.44,
        )
        pane.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
        pane.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        pane.set_title(
            ["XSTest", "BeaverTails"][j]
            + " · "
            + ["Miss rate", "False-alarm rate"][col],
            loc="left",
            weight="bold",
            size=10,
        )
save(fig, "operating")

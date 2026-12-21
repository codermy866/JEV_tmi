import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
    }
)
fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2), layout="constrained")
colors = ["#00756e", "#415d99", "#bd5926"]
for ax in axes.flat:
    ax.grid(axis="y", alpha=0.24)
    ax.set_axisbelow(True)
ax = axes[0, 0]
d = pd.read_csv("attention.csv").query("center=='pooled'").set_index("model")
for color, mode, label in zip(
    colors,
    ["balanced", "random", "repeat"],
    ["Site-balanced", "Random frames", "Repeat first"],
):
    a = d.loc[[f"{mode}_k{k}" for k in [1, 2, 3, 4, 5, 6, 8, 10]]]
    ax.plot(a.frames, a.mae, "o-", label=label, color=color, ms=4)
ax.set(
    title="A   Error relative to full ABMIL",
    xlabel="OCT frames read",
    ylabel="Mean absolute probability error",
)
ax.legend(frameon=False)
ax = axes[0, 1]
methods = [
    "balanced_dual0.05",
    "fixed33",
    "shuffled_budget",
    "balanced_probability",
    "balanced_decision",
]
labels = [
    "Dual stop",
    "Fixed 33",
    "Reassigned budgets",
    "Probability only",
    "Decision only",
]
m = pd.read_csv("matched.csv").query("center=='pooled'").set_index("name").loc[methods]
ax.barh(labels, 100 * (1 - m.agreement), color=[colors[0]] + [colors[1]] * 4)
ax.invert_yaxis()
ax.set(
    title="B   Decision disagreement",
    xlabel="Different from full ABMIL (%)",
    xlim=(0, 2.7),
)
for j, v in enumerate(100 * (1 - m.agreement)):
    ax.text(v + 0.04, j, f"{v:.2f}", va="center")
ax = axes[1, 0]
sites = ["enshi", "jingzhou", "shiyan", "wuhan", "xiangyang"]
s = (
    pd.read_csv("matched.csv")
    .query("name=='balanced_dual0.05'")
    .set_index("center")
    .loc[sites]
)
ax.barh([i.title() for i in sites], s.frames, color=colors[0])
ax.invert_yaxis()
for i, v in enumerate(s.frames):
    ax.text(v + 0.5, i, f"{v:.1f}", va="center")
ax.set(
    title="C   Dual stopping by held-out center",
    xlabel="Mean OCT frames read (120 available)",
    xlim=(0, 42),
)
ax = axes[1, 1]
ints = pd.read_csv("matched_intervals.csv").set_index("ref")
for j, (ref, label) in enumerate(
    [
        ("balanced_k10", "Full 120"),
        ("fixed33", "Fixed 33"),
        ("shuffled_budget", "Reassigned"),
        ("balanced_decision", "Decision only"),
        ("balanced_probability", "Probability only"),
    ]
):
    x = (
        m.loc[methods[0], "macro_auc"]
        - pd.read_csv("matched.csv")
        .query("center=='pooled'")
        .set_index("name")
        .loc[ref, "macro_auc"]
    )
    ax.plot(
        ints.loc[ref, ["macro_auc_lo", "macro_auc_hi"]], [j, j], color=colors[1], lw=2
    )
    ax.scatter(x, j, color=colors[0], s=35, zorder=3)
    ax.text(-0.004, j, label, ha="right", va="center")
ax.axvline(0, color="grey", ls="--")
ax.set(
    yticks=[],
    title="D   Paired macro-AUROC difference",
    xlabel="Dual stop minus comparator (95% interval)",
    xlim=(-0.0068, 0.003),
    ylim=(4.6, -0.6),
)
fig.savefig("results.pdf", bbox_inches="tight")
fig.savefig("results.png", dpi=130, bbox_inches="tight")

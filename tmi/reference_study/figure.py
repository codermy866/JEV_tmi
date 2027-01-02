"""Render an aggregate-only figure from the checked public tables."""

from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

D = Path("results/reference_v1")
COL = {"FullVar": "#12615F", "Center": "#CE4B22", "clinical": "#63718D"}
MARK = {"FullVar": "o", "Center": "D", "clinical": "x"}
NAMES = {"FullVar": "FullVar", "Center": "去患者均值", "clinical": "仅临床"}
CS = [
    "enshi",
    "jingzhou",
    "shiyan",
    "wuhan",
    "xiangyang",
    "huaxi",
    "liaoning",
    "zhengda",
]
CN = ["恩施", "荆州", "十堰", "武汉", "襄阳", "华西", "辽宁", "郑大"]


def run():
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
            "font.size": 11,
            "text.color": "#142E42",
            "axes.titlecolor": "#142E42",
            "xtick.color": "#455B72",
            "ytick.color": "#455B72",
            "axes.unicode_minus": False,
        }
    )
    fig = plt.figure(figsize=(12.5, 8.7), facecolor="white")
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[3.1, 1.05],
        left=0.11,
        right=0.966,
        bottom=0.13,
        top=0.815,
        wspace=0.32,
        hspace=0.60,
    )
    fig.text(
        0.045, 0.945, "患者内去均值对分类与输入稳定性的影响", fontsize=21, weight="bold"
    )
    fig.text(
        0.046,
        0.900,
        "五院留一验证  984 人     /     历史外院迁移  972 人     /     三个种子等权",
        fontsize=11,
    )
    legend = [
        Line2D(
            [],
            [],
            color=COL[m],
            marker=MARK[m],
            linestyle="none",
            label=NAMES[m],
            markersize=8,
        )
        for m in COL
    ]
    fig.legend(
        handles=legend,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.935),
        ncol=3,
        frameon=False,
        columnspacing=1.1,
        handletextpad=0.4,
    )

    def look(ax):
        for edge in ax.spines.values():
            edge.set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="x", color="#DFE5EB", lw=0.7)
        ax.set_axisbelow(True)

    df = pd.concat(
        [pd.read_csv(D / f"{p}_centers.csv") for p in ("source", "external")]
    )
    for j, (k, txt, xs) in enumerate(
        [
            ("auc", "A    AUROC    越高越好", (0.49, 0.93)),
            ("nll", "B    负对数损失    越低越好", (0.29, 1.56)),
        ]
    ):
        a = fig.add_subplot(grid[0, j])
        look(a)
        a.set_title(txt, loc="left", fontsize=14, pad=10, weight="bold")
        a.axhspan(-0.5, 2.5, color="#EFF4FA", zorder=-1)
        q = df.pivot(index="center", columns="method", values=k).loc[CS]
        y = np.arange(7, -1, -1)
        a.hlines(y, q.FullVar, q.Center, color="#A7B9C4", lw=1.8)
        for m in COL:
            a.scatter(q[m], y, marker=MARK[m], s=56, color=COL[m], zorder=4)
        a.set_yticks(y, CN)
        a.set_xlim(*xs)
        a.set_ylim(-0.5, 7.5)
    r = pd.read_csv(D / "rendering_intervals.csv")
    r = r[(r.kind == "tiff") & (r.subset == "strict")]
    fig.text(
        0.046,
        0.35,
        "同一扫描输入替换    /    襄阳 342 人，12,400 对图像，横线为逐项 95% 区间",
        fontsize=12,
        weight="bold",
    )
    for j, (metric, txt) in enumerate(
        [
            ("mae_logit", "C    OCT 分数的平均绝对变化"),
            ("normalized", "D    除以替换前 OCT 分数的标准差"),
        ]
    ):
        a = fig.add_subplot(grid[1, j])
        look(a)
        a.set_title(txt, loc="left", fontsize=13, pad=7, weight="bold")
        for y, m in enumerate(("Center", "FullVar")):
            row = r[(r.method == m) & (r.metric == metric)].iloc[0]
            a.plot([row.low, row.high], [y, y], color=COL[m], linewidth=3)
            a.scatter(row.value, y, marker=MARK[m], s=58, color=COL[m], zorder=4)
            a.text(
                row.high + 0.00045,
                y,
                f"{row.value:.5f}",
                va="center",
                fontsize=10,
                color=COL[m],
            )
        a.set_yticks([0, 1], ["去患者均值", "FullVar"])
        a.set_xticks([0.004, 0.008, 0.012, 0.016, 0.020])
        a.set_xlim(0.003, 0.0205)
        a.set_ylim(-0.52, 1.52)
    fig.text(
        0.045,
        0.038,
        "浅蓝底为已用于历史研究的外院。配对替换只涉及有对应的帧，其余输入与模型权重保持固定。",
        color="#455B72",
        fontsize=10,
    )
    mem = BytesIO()
    fig.savefig(mem, format="png", dpi=165, metadata={"Software": "Matplotlib"})
    dst = D / "overview.png"
    if dst.exists():
        assert dst.read_bytes() == mem.getvalue()
    else:
        dst.write_bytes(mem.getvalue())


if __name__ == "__main__":
    run()
